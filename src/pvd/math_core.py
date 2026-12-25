"""
Mathematical and causal identification core for Peripheral Variable Discovery.

Implements:
  - Regularized logistic probability model P(Y | X) and P(Y | X, z)
  - Conditional outcome shift ΔP(Y) = P(Y | X, z) - P(Y | X) with bootstrap CI
  - Blocked / walk-forward time-series cross-validation (ΔBrier, ΔLogLoss)
  - Frisch-Waugh-Lovell (FWL) residualized partial correlation & Wald p-values
  - Normalized conditional mutual information NCMI(Y; z | X)
  - Bidirectional Granger-style lag precedence testing (z_{t-τ} -> Y_t vs Y_{t-τ} -> z_t)
  - Confounder attenuation, interaction/amplification, and regime-interrupter tests
  - Orthogonal collinearity R²(z ~ X)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy import optimize, special, stats

from .schemas import CausalDiagnostics, CausalRole, OutcomeShift


EPS = 1e-9


def standardize(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column-wise standardization with safe zero-variance handling."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        if std < EPS:
            return np.zeros_like(arr), np.array([mean]), np.array([1.0])
        return (arr - mean) / std, np.array([mean]), np.array([std])
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    safe_std = np.where(std < EPS, 1.0, std)
    return (arr - mean) / safe_std, mean, safe_std


def binarize_target(
    y: np.ndarray,
    direction: str = "above",
    threshold: Optional[float] = None,
    quantile: float = 0.70,
) -> Tuple[np.ndarray, float]:
    """
    Convert continuous or binary target Y into binary event indicator E in {0, 1}.
    If Y is already strictly binary {0, 1}, preserves it directly.
    """
    y = np.asarray(y, dtype=np.float64)
    unique_vals = np.unique(y[~np.isnan(y)])
    if len(unique_vals) <= 2 and set(np.round(unique_vals, 6)).issubset({0.0, 1.0}):
        return (y >= 0.5).astype(np.float64), 0.5

    resolved = float(threshold) if threshold is not None else float(np.quantile(y, quantile))
    if direction == "below":
        events = (y <= resolved).astype(np.float64)
    else:
        events = (y >= resolved).astype(np.float64)

    # Guard against degenerate all-0 or all-1 events when a custom threshold is extreme
    if events.mean() < 0.03 or events.mean() > 0.97:
        resolved = float(np.median(y))
        events = (y <= resolved).astype(np.float64) if direction == "below" else (y >= resolved).astype(np.float64)
    return events, resolved


@dataclass
class RegularizedLogisticModel:
    """L2-regularized logistic regression fit via L-BFGS-B with analytical gradient."""

    l2_reg: float = 1.0
    intercept: float = 0.0
    coef: np.ndarray = None  # type: ignore[assignment]
    mean: np.ndarray = None  # type: ignore[assignment]
    std: np.ndarray = None  # type: ignore[assignment]

    def fit(self, X: np.ndarray, y_bin: np.ndarray) -> "RegularizedLogisticModel":
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if X.shape[0] != len(y_bin) and X.shape[1] == len(y_bin):
            X = X.T
        y_bin = np.asarray(y_bin, dtype=np.float64)
        n, p = X.shape

        Xs, self.mean, self.std = standardize(X)
        y_bar = float(np.clip(np.mean(y_bin), 1e-4, 1.0 - 1e-4))
        init_b = np.log(y_bar / (1.0 - y_bar))
        w0 = np.zeros(p + 1, dtype=np.float64)
        w0[0] = init_b

        lam = float(self.l2_reg) / max(n, 1)

        def loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
            b = w[0]
            beta = w[1:]
            logits = b + Xs @ beta
            # Numerically stable log-loss
            loss = float(np.mean(np.logaddexp(0.0, logits) - y_bin * logits))
            loss += 0.5 * lam * float(np.dot(beta, beta))
            probs = special.expit(logits)
            diff = (probs - y_bin) / n
            grad = np.empty_like(w)
            grad[0] = float(np.sum(diff))
            grad[1:] = Xs.T @ diff + lam * beta
            return loss, grad

        res = optimize.minimize(
            loss_and_grad,
            w0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 300, "ftol": 1e-9},
        )
        self.intercept = float(res.x[0])
        self.coef = res.x[1:].copy()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        Xs = (X - self.mean) / self.std
        logits = self.intercept + Xs @ self.coef
        return np.clip(special.expit(logits), 1e-6, 1.0 - 1e-6)


def brier_score(y_bin: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((y_bin - probs) ** 2))


def log_loss(y_bin: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y_bin * np.log(p) + (1.0 - y_bin) * np.log(1.0 - p)))


def predictive_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    h = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    return float(np.mean(h))


def ridge_residuals(X: np.ndarray, target: np.ndarray, alpha: float = 1e-2) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    Project target onto the orthogonal complement of X via ridge regression.
    Returns (residuals, R^2, standardized coefficients).
    """
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    t = np.asarray(target, dtype=np.float64)
    n, p = X.shape
    Xs, _, _ = standardize(X)
    ts, _, _ = standardize(t)

    XtX = Xs.T @ Xs + alpha * np.eye(p)
    beta = np.linalg.solve(XtX, Xs.T @ ts)
    pred = Xs @ beta
    resid = ts - pred
    ss_tot = float(np.sum(ts ** 2))
    ss_res = float(np.sum(resid ** 2))
    r2 = float(np.clip(1.0 - ss_res / max(ss_tot, EPS), 0.0, 1.0))
    return resid, r2, beta


def fwl_partial_correlation(X: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[float, float]:
    """
    Frisch-Waugh-Lovell partial correlation r(y, z | X) and two-sided t-test p-value.
    Removes linear confounding attributable to X before testing z's association with y.
    """
    n = len(y)
    p = X.shape[1] if X.ndim == 2 else 1
    ry, _, _ = ridge_residuals(X, y, alpha=1e-2)
    rz, _, _ = ridge_residuals(X, z, alpha=1e-2)

    if np.std(ry) < EPS or np.std(rz) < EPS:
        return 0.0, 1.0

    r = float(np.corrcoef(ry, rz)[0, 1])
    if np.isnan(r):
        return 0.0, 1.0
    r = float(np.clip(r, -0.999999, 0.999999))
    df = max(n - p - 2, 1)
    t_stat = r * np.sqrt(df / max(1.0 - r * r, EPS))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df))
    return r, p_val


def normalized_cond_mutual_info(X: np.ndarray, y: np.ndarray, z: np.ndarray, n_bins: int = 5) -> float:
    """
    Normalized mutual information between FWL-residualized y and z (captures nonlinear
    and non-monotonic dependencies missed by linear partial correlation).
    Returns value in [0, 1].
    """
    ry, _, _ = ridge_residuals(X, y, alpha=1e-2)
    rz, _, _ = ridge_residuals(X, z, alpha=1e-2)
    n = len(ry)
    if n < 15 or np.std(ry) < EPS or np.std(rz) < EPS:
        return 0.0

    bins = min(n_bins, max(3, int(np.sqrt(n / 5))))
    # Quantile-based binning for robustness against heavy tails
    try:
        edges_y = np.unique(np.quantile(ry, np.linspace(0.0, 1.0, bins + 1)))
        edges_z = np.unique(np.quantile(rz, np.linspace(0.0, 1.0, bins + 1)))
        if len(edges_y) < 3 or len(edges_z) < 3:
            return 0.0
        hist, _, _ = np.histogram2d(ry, rz, bins=[edges_y, edges_z])
    except Exception:
        return 0.0

    pxy = hist / max(float(np.sum(hist)), 1.0)
    px = np.sum(pxy, axis=1, keepdims=True)
    py = np.sum(pxy, axis=0, keepdims=True)
    mask = pxy > 0
    mi = float(np.sum(pxy[mask] * np.log(pxy[mask] / (px @ py)[mask])))
    hx = float(-np.sum(px[px > 0] * np.log(px[px > 0])))
    hy = float(-np.sum(py[py > 0] * np.log(py[py > 0])))
    denom = np.sqrt(max(hx * hy, EPS))
    # Miller-Madow finite-sample bias correction
    k_xy = int(np.sum(mask))
    k_x = int(np.sum(px > 0))
    k_y = int(np.sum(py > 0))
    bias = max(0.0, (k_xy - k_x - k_y + 1) / (2.0 * n))
    mi_corr = max(0.0, mi - bias)
    return float(np.clip(mi_corr / denom, 0.0, 1.0))


def _granger_f_test(
    cause: np.ndarray,
    effect: np.ndarray,
    max_lag: int,
    controls: Optional[np.ndarray] = None,
) -> Tuple[float, float, int]:
    """
    Test whether lagged values of `cause` significantly improve prediction of `effect`
    beyond `effect`'s own lags (and optional contemporaneous `controls`).
    Returns (best_F, best_p_value, optimal_lag).
    """
    cause_s, _, _ = standardize(cause)
    effect_s, _, _ = standardize(effect)
    n = len(effect_s)
    best_f = 0.0
    best_p = 1.0
    best_lag = 1

    max_usable_lag = min(max_lag, max(1, n // 8))
    for lag in range(1, max_usable_lag + 1):
        m = n - lag
        if m <= 2 * lag + 4:
            continue
        y_dep = effect_s[lag:]
        # Restricted model: own lags of effect (+ optional controls)
        y_lags = np.column_stack([effect_s[lag - k : n - k] for k in range(1, lag + 1)])
        if controls is not None:
            ctrl_s, _, _ = standardize(controls[lag:])
            X_r = np.column_stack([np.ones(m), y_lags, ctrl_s])
        else:
            X_r = np.column_stack([np.ones(m), y_lags])

        c_lags = np.column_stack([cause_s[lag - k : n - k] for k in range(1, lag + 1)])
        X_u = np.column_stack([X_r, c_lags])

        df_denom = m - X_u.shape[1]
        if df_denom <= 3:
            continue

        # Ridge-stabilized OLS for numerical safety
        reg_r = 1e-4 * np.eye(X_r.shape[1])
        reg_r[0, 0] = 0.0
        reg_u = 1e-4 * np.eye(X_u.shape[1])
        reg_u[0, 0] = 0.0

        beta_r = np.linalg.solve(X_r.T @ X_r + reg_r, X_r.T @ y_dep)
        beta_u = np.linalg.solve(X_u.T @ X_u + reg_u, X_u.T @ y_dep)
        rss_r = float(np.sum((y_dep - X_r @ beta_r) ** 2))
        rss_u = float(np.sum((y_dep - X_u @ beta_u) ** 2))

        if rss_u < EPS or rss_r <= rss_u:
            continue
        f_stat = ((rss_r - rss_u) / lag) / (rss_u / df_denom)
        p_val = float(stats.f.sf(f_stat, lag, df_denom))
        if f_stat > best_f:
            best_f = float(f_stat)
            best_p = p_val
            best_lag = lag

    return best_f, best_p, best_lag


def assess_interaction_and_interruption(
    X: np.ndarray, y: np.ndarray, z: np.ndarray
) -> Tuple[float, float, float]:
    """
    Test two structural mechanisms beyond additive linear effects:
      1. Amplification / moderation: interaction term (X_proj * z) predicting y.
      2. Interruption / regime break: does the X -> y slope collapse when z enters
         its upper or lower extreme quartile?
    Returns (interaction_strength, interaction_p_value, interrupter_score).
    """
    n = len(y)
    if n < 24:
        return 0.0, 1.0, 0.0

    ys, _, _ = standardize(y)
    zs, _, _ = standardize(z)
    _, _, beta_x = ridge_residuals(X, y, alpha=1e-2)
    Xs, _, _ = standardize(X)
    x_proj = Xs @ beta_x
    if np.std(x_proj) < EPS or np.std(zs) < EPS:
        return 0.0, 1.0, 0.0
    x_proj_s, _, _ = standardize(x_proj)

    # 1. Moderation / interaction test: y ~ x_proj + z + (x_proj * z)
    inter = x_proj_s * zs
    inter_s, _, _ = standardize(inter)
    design = np.column_stack([np.ones(n), x_proj_s, zs, inter_s])
    reg = 1e-3 * np.eye(4)
    reg[0, 0] = 0.0
    cov_inv = np.linalg.inv(design.T @ design + reg)
    b = cov_inv @ (design.T @ ys)
    resid = ys - design @ b
    df = max(n - 4, 1)
    sigma2 = float(np.sum(resid ** 2)) / df
    se_inter = float(np.sqrt(max(sigma2 * cov_inv[3, 3], EPS)))
    t_inter = float(b[3] / se_inter)
    p_inter = float(2.0 * stats.t.sf(abs(t_inter), df=df))
    inter_strength = float(np.clip(b[3], -1.5, 1.5))

    # 2. Interrupter / threshold-break test: compare corr(x_proj, y) inside vs outside extreme z quartiles
    base_corr = float(np.corrcoef(x_proj_s, ys)[0, 1])
    if np.isnan(base_corr) or abs(base_corr) < 0.15:
        return inter_strength, p_inter, 0.0

    interrupter_score = 0.0
    q_hi = float(np.quantile(zs, 0.72))
    q_lo = float(np.quantile(zs, 0.28))

    for mask_extreme, mask_normal in [(zs >= q_hi, zs < q_hi), (zs <= q_lo, zs > q_lo)]:
        n_ext = int(np.sum(mask_extreme))
        n_norm = int(np.sum(mask_normal))
        if n_ext >= 10 and n_norm >= 14:
            if np.std(x_proj_s[mask_extreme]) < EPS or np.std(ys[mask_extreme]) < EPS:
                continue
            if np.std(x_proj_s[mask_normal]) < EPS or np.std(ys[mask_normal]) < EPS:
                continue
            c_ext = float(np.corrcoef(x_proj_s[mask_extreme], ys[mask_extreme])[0, 1])
            c_norm = float(np.corrcoef(x_proj_s[mask_normal], ys[mask_normal])[0, 1])
            if np.isnan(c_ext) or np.isnan(c_norm):
                continue
            # Interruption means the established positive (or negative) X -> Y link breaks or reverses
            if np.sign(c_norm) == np.sign(base_corr) and abs(c_norm) >= 0.25:
                # Fisher r-to-z significance test for correlation drop between normal & extreme regimes
                z_norm = float(np.arctanh(np.clip(c_norm, -0.999, 0.999)))
                z_ext = float(np.arctanh(np.clip(c_ext, -0.999, 0.999)))
                se_diff = float(np.sqrt(1.0 / (n_norm - 3) + 1.0 / (n_ext - 3)))
                z_stat = abs(z_norm - z_ext) / max(se_diff, EPS)
                p_diff = float(2.0 * stats.norm.sf(z_stat))
                if p_diff >= 0.05:
                    continue
                drop = (abs(c_norm) - c_ext * np.sign(c_norm)) / max(abs(c_norm), EPS)
                if drop >= 0.50 and drop > interrupter_score:
                    interrupter_score = float(np.clip(drop, 0.0, 1.0))

    return inter_strength, p_inter, interrupter_score


def compute_x_effect_attenuation(X: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """
    Measure fractional collapse of X's standardized effect on Y when controlling for z.
    High positive attenuation (e.g. > 0.30) indicates z is a confounder or mediator
    that explains away the naive X -> Y relationship.
    """
    Xs, _, _ = standardize(X)
    ys, _, _ = standardize(y)
    zs, _, _ = standardize(z)
    p = Xs.shape[1]

    reg_x = 1e-2 * np.eye(p)
    beta_base = np.linalg.solve(Xs.T @ Xs + reg_x, Xs.T @ ys)
    norm_base = float(np.linalg.norm(beta_base))
    if norm_base < 0.05:
        return 0.0

    Xz = np.column_stack([Xs, zs])
    reg_xz = 1e-2 * np.eye(p + 1)
    beta_aug = np.linalg.solve(Xz.T @ Xz + reg_xz, Xz.T @ ys)
    beta_x_given_z = beta_aug[:p]
    norm_aug = float(np.linalg.norm(beta_x_given_z))

    # Also measure directional collapse along beta_base
    proj_ratio = float(np.dot(beta_x_given_z, beta_base) / max(norm_base ** 2, EPS))
    attenuation = 1.0 - max(0.0, min(proj_ratio, norm_aug / max(norm_base, EPS)))
    return float(np.clip(attenuation, -1.0, 1.0))


def compute_outcome_shift(
    X: np.ndarray,
    y_bin: np.ndarray,
    z: np.ndarray,
    l2_reg: float = 1.0,
    cv_splits: int = 4,
    bootstrap_samples: int = 80,
    random_seed: int = 42,
) -> OutcomeShift:
    """
    Compute ΔP(Y) = P(Y | X, z) - P(Y | X), bootstrap uncertainty, and
    walk-forward / blocked out-of-sample ΔBrier and ΔLogLoss.
    """
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    y_bin = np.asarray(y_bin, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    n = len(y_bin)
    Xz = np.column_stack([X, z])

    m_base = RegularizedLogisticModel(l2_reg=l2_reg).fit(X, y_bin)
    m_aug = RegularizedLogisticModel(l2_reg=l2_reg).fit(Xz, y_bin)

    p_base = m_base.predict_proba(X)
    p_aug = m_aug.predict_proba(Xz)

    delta_series = p_aug - p_base
    delta_p_latest = float(delta_series[-1])
    mean_abs_delta_p = float(np.mean(np.abs(delta_series)))

    # Counterfactual +/- 1 SD shift at median X
    x_med = np.median(X, axis=0, keepdims=True)
    z_mean = float(np.mean(z))
    z_std = float(np.std(z)) if float(np.std(z)) > EPS else 1.0
    p_base_med = float(m_base.predict_proba(x_med)[0])
    p_high = float(m_aug.predict_proba(np.column_stack([x_med, [[z_mean + z_std]]]))[0])
    p_low = float(m_aug.predict_proba(np.column_stack([x_med, [[z_mean - z_std]]]))[0])
    delta_p_high_z = p_high - p_base_med
    delta_p_low_z = p_low - p_base_med

    # Block bootstrap for CI and sign stability (preserves temporal autocorrelation)
    rng = np.random.default_rng(random_seed)
    block_len = max(3, min(8, n // 8))
    boot_shifts: List[float] = []
    for _ in range(bootstrap_samples):
        idx_parts: List[np.ndarray] = []
        while sum(len(a) for a in idx_parts) < n:
            start = int(rng.integers(0, max(1, n - block_len + 1)))
            idx_parts.append(np.arange(start, min(n, start + block_len)))
        idx = np.concatenate(idx_parts)[:n]
        yb = y_bin[idx]
        if yb.mean() < 0.02 or yb.mean() > 0.98:
            continue
        mb = RegularizedLogisticModel(l2_reg=l2_reg).fit(X[idx], yb)
        ma = RegularizedLogisticModel(l2_reg=l2_reg).fit(Xz[idx], yb)
        pb = float(mb.predict_proba(x_med)[0])
        pa = float(ma.predict_proba(np.column_stack([x_med, [[z_mean + z_std]]]))[0])
        boot_shifts.append(pa - pb)

    if len(boot_shifts) >= 10:
        arr_b = np.array(boot_shifts)
        ci_low = float(np.quantile(arr_b, 0.025))
        ci_high = float(np.quantile(arr_b, 0.975))
        ref_sign = 1.0 if delta_p_high_z >= 0 else -1.0
        sign_stability = float(np.mean(np.sign(arr_b) == ref_sign))
    else:
        ci_low = delta_p_high_z
        ci_high = delta_p_high_z
        sign_stability = 0.5

    # Blocked out-of-sample cross-validation (no temporal leakage across folds)
    n_splits = min(cv_splits, max(2, n // 12))
    fold_size = n // (n_splits + 1)
    oos_brier_base: List[float] = []
    oos_brier_aug: List[float] = []
    oos_ll_base: List[float] = []
    oos_ll_aug: List[float] = []

    if fold_size >= 6:
        for fold in range(1, n_splits + 1):
            split_idx = fold * fold_size
            test_end = min(n, (fold + 1) * fold_size) if fold < n_splits else n
            y_tr, y_te = y_bin[:split_idx], y_bin[split_idx:test_end]
            if len(y_te) < 4 or y_tr.mean() < 0.03 or y_tr.mean() > 0.97:
                continue
            mb = RegularizedLogisticModel(l2_reg=l2_reg).fit(X[:split_idx], y_tr)
            ma = RegularizedLogisticModel(l2_reg=l2_reg).fit(Xz[:split_idx], y_tr)
            pb = mb.predict_proba(X[split_idx:test_end])
            pa = ma.predict_proba(Xz[split_idx:test_end])
            oos_brier_base.append(brier_score(y_te, pb))
            oos_brier_aug.append(brier_score(y_te, pa))
            oos_ll_base.append(log_loss(y_te, pb))
            oos_ll_aug.append(log_loss(y_te, pa))

    if oos_brier_base:
        oos_delta_brier = float(np.mean(oos_brier_base) - np.mean(oos_brier_aug))
        oos_delta_logloss = float(np.mean(oos_ll_base) - np.mean(oos_ll_aug))
    else:
        oos_delta_brier = 0.0
        oos_delta_logloss = 0.0

    return OutcomeShift(
        delta_p_latest=delta_p_latest,
        delta_p_high_z=delta_p_high_z,
        delta_p_low_z=delta_p_low_z,
        mean_abs_delta_p=mean_abs_delta_p,
        ci_low=ci_low,
        ci_high=ci_high,
        sign_stability=sign_stability,
        oos_delta_brier=oos_delta_brier,
        oos_delta_logloss=oos_delta_logloss,
    )


def run_causal_diagnostics(
    X: np.ndarray,
    y_continuous: np.ndarray,
    z: np.ndarray,
    source_independent: bool,
    max_granger_lag: int = 4,
    series_lag_steps: int = 0,
) -> CausalDiagnostics:
    """
    Execute causal identification checks beyond raw conditional probability shift:
      - FWL residualized partial correlation r(Y, z | X)
      - Normalized conditional mutual information NCMI(Y; z | X)
      - Bidirectional Granger lag precedence (z -> Y vs Y -> z)
      - Confounder / mediator attenuation of X's effect on Y
      - Amplification (X * z) and interruption (regime break) tests
      - Collinearity R²(z ~ X)
    """
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    y = np.asarray(y_continuous, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)

    partial_r, partial_p = fwl_partial_correlation(X, y, z)
    ncmi = normalized_cond_mutual_info(X, y, z)
    _, collin_r2, _ = ridge_residuals(X, z, alpha=1e-2)
    attenuation = compute_x_effect_attenuation(X, y, z)
    inter_strength, inter_p, interrupter_score = assess_interaction_and_interruption(X, y, z)

    # Bidirectional Granger test on residualized/standardized series
    ry_for_granger, _, _ = ridge_residuals(X, y, alpha=1e-2)
    fwd_f, fwd_p, opt_lag = _granger_f_test(z, ry_for_granger, max_lag=max_granger_lag)
    rev_f, rev_p, _ = _granger_f_test(y, z, max_lag=max_granger_lag)

    # If the series itself is already a lagged construct (z_{t-k} with k > 0),
    # it has structural temporal precedence over contemporaneous Y_t.
    if series_lag_steps > 0:
        precedence_ratio = max(
            0.75,
            float((fwd_f + 1.0) / (fwd_f + rev_f + 1.0 + EPS)),
        )
        effective_lag = series_lag_steps
    else:
        if fwd_f < 1e-3 and rev_f < 1e-3:
            precedence_ratio = 0.5
        else:
            precedence_ratio = float(fwd_f / (fwd_f + rev_f + EPS))
        effective_lag = opt_lag if fwd_p < 0.15 else 0

    warnings: List[str] = []
    if collin_r2 > 0.80:
        warnings.append(f"High collinearity with X (R²={collin_r2:.2f}); limited orthogonal information.")
    if not source_independent:
        warnings.append("Shares provenance/source with an existing predictor in X.")

    # Structural role classification
    is_reverse_dominant = (
        series_lag_steps == 0
        and rev_p < 0.05
        and (
            rev_f > max(3.5 * fwd_f, 4.0)
            or (rev_f > max(2.0 * fwd_f, 3.0) and fwd_p > 0.10)
        )
    )

    if is_reverse_dominant:
        if collin_r2 > 0.15:
            role = CausalRole.POTENTIAL_COLLIDER
            warnings.append(
                f"Potential collider (X -> z <- Y): reverse precedence F={rev_f:.2f} (p={rev_p:.3f}) "
                f"dominates forward F={fwd_f:.2f}."
            )
        else:
            role = CausalRole.REVERSE_CAUSAL
            warnings.append(
                f"Reverse temporal precedence detected: Y predicts z (F={rev_f:.2f}, p={rev_p:.3f}) "
                f"more strongly than z predicts Y (F={fwd_f:.2f})."
            )
    elif attenuation >= 0.30 and collin_r2 >= 0.10 and (abs(partial_r) >= 0.15 or ncmi >= 0.08):
        if precedence_ratio >= 0.45 or series_lag_steps > 0:
            role = CausalRole.CONFOUNDER
            warnings.append(
                f"Confounder signature: controlling for z attenuates X -> Y effect by {attenuation:.0%}."
            )
        else:
            role = CausalRole.MEDIATOR
    elif interrupter_score >= 0.45:
        role = CausalRole.INTERRUPTER
    elif abs(inter_strength) >= 0.18 and inter_p < 0.05:
        role = CausalRole.AMPLIFIER
    elif abs(partial_r) >= 0.12 or ncmi >= 0.07 or (fwd_p < 0.05 and fwd_f > 2.5):
        role = CausalRole.DIRECT_DRIVER
    else:
        role = CausalRole.NOISE

    return CausalDiagnostics(
        partial_corr=partial_r,
        partial_p_value=partial_p,
        cond_mutual_info=ncmi,
        optimal_lag=effective_lag,
        granger_forward_f=fwd_f,
        granger_forward_p=fwd_p,
        granger_reverse_f=rev_f,
        granger_reverse_p=rev_p,
        temporal_precedence_ratio=precedence_ratio,
        x_effect_attenuation=attenuation,
        interaction_strength=inter_strength,
        interaction_p_value=inter_p,
        interrupter_score=interrupter_score,
        collinearity_r2=collin_r2,
        source_independent=source_independent,
        causal_role=role,
        warnings=warnings,
    )
