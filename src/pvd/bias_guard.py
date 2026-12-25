"""
Anti-Confirmation-Bias Guard for Peripheral Variable Discovery.

Enforces the hard design constraint:
  "It must search for variables that weaken the hypothesis just as aggressively as
   variables that strengthen it. Otherwise, autonomous discovery becomes autonomous
   confirmation bias."

Mechanisms:
  1. Dual-polarity pre-screening separates candidates into supporting vs adversarial
     tracks (testing negative residual alignment, confounding attenuation, and
     regime-interruption potential).
  2. Parity-enforced budget allocation reserves >= min_adversarial_ratio (default 50%)
     of candidate evaluation slots for adversarial probes.
  3. Protected retention ensures validated weakening/falsifying/interrupting variables
     cannot be crowded out by correlated supporting variables.
  4. Full BiasAuditReport audits search parity, evaluation parity, and confirmation bias risk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import numpy as np

from .math_core import EPS, ridge_residuals, standardize
from .schemas import BiasAuditReport, Polarity, PVDConfig, ValidationResult


ADVERSARIAL_POLARITIES = {
    Polarity.WEAKENING,
    Polarity.FALSIFYING,
    Polarity.INTERRUPTING,
    Polarity.CONFOUNDING,
}


@dataclass
class PreScreenMetrics:
    variable_id: str
    supporting_signal: float
    adversarial_signal: float
    assigned_track: Literal["supporting", "adversarial"]
    rationale: str


def prescreen_candidate(
    variable_id: str,
    X: np.ndarray,
    y_continuous: np.ndarray,
    y_resid: np.ndarray,
    z: np.ndarray,
    expected_effect_sign: str = "positive",
) -> PreScreenMetrics:
    """
    Fast dual-polarity pre-screen of candidate variable z against baseline residuals
    and X -> Y structure:
      - Supporting signal: aligns with unexplained positive residual (or amplifies X -> Y)
      - Adversarial signal: opposes residual (explains why Y did NOT occur), confounds X & Y,
        or breaks X -> Y correlation in extreme z regimes.
    """
    zs, _, _ = standardize(z)
    ys, _, _ = standardize(y_continuous)
    rs, _, _ = standardize(y_resid)
    sign_exp = 1.0 if expected_effect_sign == "positive" else -1.0

    # Residual correlation
    if np.std(zs) < EPS or np.std(rs) < EPS:
        corr_r = 0.0
    else:
        corr_r = float(np.corrcoef(zs, rs)[0, 1])
        if np.isnan(corr_r):
            corr_r = 0.0

    signed_r = corr_r * sign_exp
    supp_linear = max(0.0, signed_r)
    adv_linear = max(0.0, -signed_r)

    # Confounder proxy: z correlated with BOTH X_proj and Y
    _, collin_r2, _ = ridge_residuals(X, zs, alpha=1e-2)
    corr_zy = float(np.corrcoef(zs, ys)[0, 1]) if np.std(ys) > EPS and np.std(zs) > EPS else 0.0
    if np.isnan(corr_zy):
        corr_zy = 0.0
    confound_proxy = float(np.sqrt(max(0.0, collin_r2)) * abs(corr_zy))

    # Fast regime-interruption proxy: does corr(X_proj, Y) drop when |z| is extreme?
    _, _, beta_x = ridge_residuals(X, ys, alpha=1e-2)
    Xs, _, _ = standardize(X)
    x_proj = Xs @ beta_x
    interrupt_proxy = 0.0
    amp_proxy = 0.0
    if np.std(x_proj) > EPS:
        x_proj_s, _, _ = standardize(x_proj)
        inter_term = x_proj_s * zs
        if np.std(inter_term) > EPS:
            c_int = float(np.corrcoef(inter_term, ys)[0, 1])
            if not np.isnan(c_int):
                amp_proxy = max(0.0, c_int * sign_exp)
                interrupt_proxy = max(0.0, -c_int * sign_exp)

        # Quantile regime break check
        q75 = float(np.quantile(zs, 0.75))
        hi, lo = zs >= q75, zs < q75
        if int(np.sum(hi)) >= 8 and int(np.sum(lo)) >= 10:
            if np.std(x_proj_s[hi]) > EPS and np.std(ys[hi]) > EPS and np.std(x_proj_s[lo]) > EPS and np.std(ys[lo]) > EPS:
                c_hi = float(np.corrcoef(x_proj_s[hi], ys[hi])[0, 1])
                c_lo = float(np.corrcoef(x_proj_s[lo], ys[lo])[0, 1])
                if not np.isnan(c_hi) and not np.isnan(c_lo) and abs(c_lo) > 0.2:
                    drop = max(0.0, (abs(c_lo) - c_hi * np.sign(c_lo)) / max(abs(c_lo), EPS))
                    interrupt_proxy = max(interrupt_proxy, min(1.0, drop) * 0.75)

    supporting_signal = float(max(supp_linear, 0.9 * amp_proxy))
    adversarial_signal = float(max(adv_linear, 0.85 * confound_proxy, 0.9 * interrupt_proxy))

    if adversarial_signal >= supporting_signal:
        track: Literal["supporting", "adversarial"] = "adversarial"
        reasons = []
        if adv_linear >= 0.10:
            reasons.append(f"opposes baseline residual (r={corr_r:+.2f})")
        if confound_proxy >= 0.15:
            reasons.append(f"confounder proxy={confound_proxy:.2f}")
        if interrupt_proxy >= 0.15:
            reasons.append(f"regime-interruption proxy={interrupt_proxy:.2f}")
        rationale = "Adversarial probe: " + (", ".join(reasons) if reasons else "counter-hypothesis scan")
    else:
        track = "supporting"
        reasons = []
        if supp_linear >= 0.10:
            reasons.append(f"aligns with residual (r={corr_r:+.2f})")
        if amp_proxy >= 0.15:
            reasons.append(f"amplification proxy={amp_proxy:.2f}")
        rationale = "Supporting probe: " + (", ".join(reasons) if reasons else "omitted positive driver scan")

    return PreScreenMetrics(
        variable_id=variable_id,
        supporting_signal=round(supporting_signal, 4),
        adversarial_signal=round(adversarial_signal, 4),
        assigned_track=track,
        rationale=rationale,
    )


def select_balanced_candidates(
    metrics_list: List[PreScreenMetrics],
    max_candidates: int,
    min_adversarial_ratio: float = 0.50,
) -> Tuple[List[PreScreenMetrics], int, int]:
    """
    Select up to `max_candidates` enforcing adversarial parity:
      - Reserves at least ceil(max_candidates * min_adversarial_ratio) slots for the
        adversarial track (ranking candidates by adversarial_signal).
      - Allocates remaining slots to the supporting track (ranking by supporting_signal).
      - If one pool is smaller than its quota, fills remaining slots from the other pool
        (while recording exact counts for BiasAuditReport).
    Returns (selected_list, supporting_searched_count, adversarial_searched_count).
    """
    if not metrics_list:
        return [], 0, 0

    adv_quota = max(1, int(np.ceil(max_candidates * min_adversarial_ratio)))
    supp_quota = max(0, max_candidates - adv_quota)

    adv_ranked = sorted(
        [m for m in metrics_list if m.assigned_track == "adversarial"],
        key=lambda m: m.adversarial_signal,
        reverse=True,
    )
    supp_ranked = sorted(
        [m for m in metrics_list if m.assigned_track == "supporting"],
        key=lambda m: m.supporting_signal,
        reverse=True,
    )

    # If adversarial natural pool is smaller than quota, also pull highest adversarial_signal
    # items from supporting pool ONLY if they have non-trivial adversarial signal (>= 0.08)
    selected_ids = set()
    chosen: List[PreScreenMetrics] = []

    for m in adv_ranked[:adv_quota]:
        chosen.append(m)
        selected_ids.add(m.variable_id)

    if len(chosen) < adv_quota:
        extra_adv = sorted(
            [m for m in supp_ranked if m.variable_id not in selected_ids and m.adversarial_signal >= 0.08],
            key=lambda m: m.adversarial_signal,
            reverse=True,
        )
        for m in extra_adv[: adv_quota - len(chosen)]:
            cloned = PreScreenMetrics(
                variable_id=m.variable_id,
                supporting_signal=m.supporting_signal,
                adversarial_signal=m.adversarial_signal,
                assigned_track="adversarial",
                rationale=f"Adversarial counter-probe (adv_signal={m.adversarial_signal:.2f})",
            )
            chosen.append(cloned)
            selected_ids.add(m.variable_id)

    for m in supp_ranked:
        if len(chosen) >= max_candidates:
            break
        if m.variable_id not in selected_ids and sum(1 for c in chosen if c.assigned_track == "supporting") < supp_quota:
            chosen.append(m)
            selected_ids.add(m.variable_id)

    # Fill any leftover slots if one side didn't have enough candidates
    if len(chosen) < max_candidates:
        remainder = sorted(
            [m for m in metrics_list if m.variable_id not in selected_ids],
            key=lambda m: max(m.adversarial_signal, m.supporting_signal),
            reverse=True,
        )
        for m in remainder[: max_candidates - len(chosen)]:
            chosen.append(m)
            selected_ids.add(m.variable_id)

    # Every candidate in metrics_list was screened on BOTH tracks
    supp_searched = len(metrics_list)
    adv_searched = len(metrics_list)
    return chosen, supp_searched, adv_searched


def retain_balanced_accepted(
    accepted: List[ValidationResult],
    max_accepted: int,
    min_adversarial_ratio: float = 0.50,
) -> List[ValidationResult]:
    """
    Cap accepted discoveries at `max_accepted` while guaranteeing that validated
    adversarial/weakening/falsifying discoveries cannot be crowded out by supporting ones.
    Deduplicates synthesized temporal variants by underlying parent variable so multiple
    lags of the same series cannot crowd out distinct discoveries across other scales.
    """
    # Keep highest-scoring variant per underlying parent variable
    best_by_parent: Dict[str, ValidationResult] = {}
    for r in sorted(accepted, key=lambda item: item.score.S_z, reverse=True):
        parent_key = r.variable_id.split("__")[0]
        if parent_key not in best_by_parent:
            best_by_parent[parent_key] = r
    deduped = list(best_by_parent.values())

    if len(deduped) <= max_accepted:
        return sorted(deduped, key=lambda r: r.score.S_z, reverse=True)

    adv = sorted(
        [r for r in deduped if r.polarity in ADVERSARIAL_POLARITIES or r.probe_track == "adversarial"],
        key=lambda r: r.score.S_z,
        reverse=True,
    )
    supp = sorted(
        [r for r in deduped if r not in adv],
        key=lambda r: r.score.S_z,
        reverse=True,
    )

    adv_slots = min(len(adv), max(1, int(np.ceil(max_accepted * min_adversarial_ratio))))
    selected: List[ValidationResult] = adv[:adv_slots]
    rem = max_accepted - len(selected)
    selected.extend(supp[:rem])

    if len(selected) < max_accepted:
        leftover = [r for r in adv[adv_slots:] + supp[rem:]]
        leftover.sort(key=lambda r: r.score.S_z, reverse=True)
        selected.extend(leftover[: max_accepted - len(selected)])

    return sorted(selected, key=lambda r: r.score.S_z, reverse=True)


def build_bias_audit(
    supporting_searched: int,
    adversarial_searched: int,
    all_results: List[ValidationResult],
    config: PVDConfig,
    final_accepted: List[ValidationResult] | None = None,
) -> BiasAuditReport:
    """Produce a formal confirmation-bias audit for the PVD cycle."""
    supp_eval = sum(1 for r in all_results if r.probe_track == "supporting")
    adv_eval = sum(1 for r in all_results if r.probe_track == "adversarial")
    acc_pool = final_accepted if final_accepted is not None else [r for r in all_results if r.accepted]
    supp_acc = sum(1 for r in acc_pool if r.polarity not in ADVERSARIAL_POLARITIES)
    adv_acc = sum(1 for r in acc_pool if r.polarity in ADVERSARIAL_POLARITIES)

    total_searched = supporting_searched + adversarial_searched
    search_ratio = (adversarial_searched / total_searched) if total_searched > 0 else 0.0
    total_eval = supp_eval + adv_eval
    eval_ratio = (adv_eval / total_eval) if total_eval > 0 else 0.0

    notes: List[str] = []
    if total_eval == 0:
        risk: Literal["LOW", "MODERATE", "HIGH"] = "HIGH"
        invariant = False
        notes.append("No peripheral candidates were evaluated in this cycle.")
    else:
        if eval_ratio >= config.min_adversarial_ratio - 0.05:
            risk = "LOW"
            invariant = True
            notes.append(
                f"Adversarial parity satisfied: {adv_eval}/{total_eval} ({eval_ratio:.0%}) "
                f"evaluated on adversarial track."
            )
        elif eval_ratio >= 0.35:
            risk = "MODERATE"
            invariant = False
            notes.append(
                f"Adversarial evaluation share ({eval_ratio:.0%}) below target "
                f"{config.min_adversarial_ratio:.0%}; candidate pool may lack counter-variables."
            )
        else:
            risk = "HIGH"
            invariant = False
            notes.append(
                f"Confirmation bias warning: adversarial evaluation share is only {eval_ratio:.0%}. "
                f"Ingest independent counter-indicators or risk factors."
            )

    if supp_acc > 0 and adv_acc == 0:
        notes.append(
            "All accepted variables strengthened the hypothesis; verify candidate pool includes "
            "plausible falsifiers, constraints, and countervailing factors."
        )
    elif adv_acc > 0:
        notes.append(
            f"Discovered {adv_acc} weakening/confounding/interrupting/falsifying variable(s), "
            f"actively testing hypothesis completeness."
        )

    return BiasAuditReport(
        supporting_searched=supporting_searched,
        adversarial_searched=adversarial_searched,
        supporting_evaluated=supp_eval,
        adversarial_evaluated=adv_eval,
        supporting_accepted=supp_acc,
        adversarial_accepted=adv_acc,
        weakening_or_falsifying_accepted=adv_acc,
        search_parity_ratio=round(search_ratio, 4),
        evaluation_parity_ratio=round(eval_ratio, 4),
        min_required_ratio=config.min_adversarial_ratio,
        confirmation_bias_risk=risk,
        invariant_satisfied=invariant,
        notes=notes,
    )
