# Truth Trail: Sovereign Intelligence Mesh — Technical Specification

## 1. Repository Layout

```text
Truth-Trail/
├── pyproject.toml                       # Installs both `truth_trail` and `pvd`
├── README.md                            # Quickstart and overview
├── SPEC.md                              # This architectural specification
├── sql/
│   └── schema.sql                       # PostgreSQL DDL (pgvector-ready)
├── src/
│   ├── pvd/                             # Independent Peripheral Variable Discovery subsystem
│   │   ├── schemas.py                   # 5-stage workflow, 5-scale, S(z), ΔP(Y), CausalDiagnostics, BiasAudit
│   │   ├── math_core.py                 # Regularized logistic ΔP(Y), FWL, NCMI, bidirectional Granger, Fisher-z break
│   │   ├── scoring.py                   # Gated S(z) = f(R_z, T_z, I_z, C_z, D_z) & polarity classifier
│   │   ├── bias_guard.py                # Dual-polarity >=50% adversarial parity & parent deduplication
│   │   ├── scales.py                    # 5-scale discovery agents & cross-scale trigger DAG
│   │   ├── workflow.py                  # PVDEngine (OBSERVE -> HYPOTHESIZE -> PERIPHERAL -> VALIDATE -> UPDATE)
│   │   ├── connectors/                  # Live FRED, World Bank, and CSV/DataFrame connectors
│   │   ├── api.py                       # Standalone PVD FastAPI service
│   │   └── cli.py                       # Standalone PVD CLI
│   └── truth_trail/                     # Sovereign Intelligence Mesh
│       ├── protocol/
│       │   ├── events.py                # EvidenceEvent, EpistemicClass, MultidimensionalTime, NodeSigner, lineage
│       │   ├── messages.py              # Observation, Hypothesis, InvestigationRequest, Adjudication
│       │   └── hypothesis.py            # RichHypothesis (8 anti-echo-chamber fields), PeripheralProposal (7 types), ScenarioTree
│       ├── graph/
│       │   ├── store.py                 # Versioned TemporalGraphStore (SQLite/PostgreSQL-aligned, availability mask)
│       │   └── multiscale.py            # S0..S4 projections G_{s+1}=R_s(G_s) & cross-scale consistency check
│       ├── nodes/
│       │   ├── base.py                  # Bidirectional ObservationNode protocol with offline history & signing
│       │   ├── gov_regulatory.py        # Live Federal Register API node
│       │   ├── sec_ownership.py         # Live SEC EDGAR node (13F/13G/13D/10-K/8-K + w1/w2/w3 heads)
│       │   └── news_wire.py             # Live multi-publisher RSS/wire node with source-lineage clustering
│       ├── reasoning/
│       │   ├── pvd_bridge.py            # Bridges `pvd` into Truth Trail 7-type PeripheralProposal + rejection tests
│       │   ├── agents.py                # All 6 reasoning agents (Correlation, Peripheral, Temporal, Multiscale, Adversarial, Scenario)
│       │   ├── adjudicator.py           # Z³ Adjudicator (novelty, Φ, σ, independence, contradiction -> 7 actions)
│       │   └── orchestrator.py          # Recursive H_t -> Q_{t+1} -> E_{t+1} -> G_{t+1} -> H_{t+1} engine
│       └── api.py                       # Streaming-first FastAPI + SSE service
├── examples/
│   └── live_investigation.py            # End-to-end live investigation (Federal Register + SEC EDGAR + News RSS + PVD)
└── tests/
    ├── test_pvd_core.py                 # Quantitative PVD math, causal identification, and bias parity tests
    ├── test_protocol_and_graph.py       # Epistemic separation, 5 timestamps, signatures, availability mask, S0..S4
    ├── test_reasoning_and_z3.py         # 6 agents, PVD bridge, 8 anti-echo-chamber fields, Z³ 7-state machine
    └── test_live_nodes_and_mesh.py      # Live Federal Register + SEC EDGAR + News RSS + full recursive investigation
```

## 2. Core Epistemic & Sovereignty Invariants

1. **Three Non-Collapsible Epistemic Classes**: Every `EvidenceEvent` carries `epistemic_class ∈ {observation, claim, hypothesis}`. Primary filings and statutory notices are `observation`; attributed press statements are `claim`; mesh outputs are `hypothesis`. Model inferences never silently promote into verified facts.
2. **Multidimensional Time**: Every event records `event_time`, `effective_time`, `published_at`, `observed_at`, and `recorded_at`. Point-in-time queries (`as_of_published_at`) enforce the public availability mask so filings disclosed weeks after period end cannot leak backward.
3. **Source Lineage Over Citation Count**: `compute_lineage_id` groups syndicated reprints of the same wire story under one `lineage_id`. `SourceIndependenceAudit` exposes syndication overlap explicitly.
4. **Authenticity vs. Accuracy**: Every node signs published events via `NodeSigner` (`operator_id` + `signature`). Signature verification proves operator authenticity and tamper-resistance; it never certifies factual truth.
5. **Typed Semantic Graph Edges**: Ownership (`reported_ownership` with domain-specific `w1`/`w2`/`w3` heads), regulation (`proposed_regulation`, `enacted_regulation`), supply dependencies (`supply_dependency`), litigation (`litigation`), and news co-mentions (`co_mentioned`, `is_direct=False`) remain distinct typed edges.
6. **Mandatory 8-Field Anti-Echo-Chamber Hypothesis Record**: Every `RichHypothesis` carries `supporting_evidence`, `contradictory_evidence`, `alternative_explanations`, `missing_variables`, `assumptions`, `falsification_conditions`, `confidence_history`, and `source_independence`.

## 3. Multiscale Projections ($S_0 \dots S_4$)

- $S_0$ Entity $\to S_1$ Institutional $\to S_2$ Sector $\to S_3$ National $\to S_4$ Global via explicit coarse-graining operator $G_{s+1} = R_s(G_s)$.
- `evaluate_multiscale_consistency` tests $R_s(F_s(G_s)) \approx F_{s+1}(R_s(G_s))$ per relation type and flags cross-scale divergences rather than smoothing them away.

## 4. Z³ Adjudication State Machine

The Z³ Adjudicator evaluates `novelty`, `phi` ($\Phi$), `sigma` ($\sigma$), `source_independence`, and `contradiction_load`, emitting one of seven operational transitions:

`HOLD_STABLE` | `NEW_EVIDENCE` | `EXPAND_HYPOTHESIS` | `REQUEST_PERIPHERAL_ANALYSIS` | `REQUEST_COUNTEREVIDENCE` | `REVISE_MODEL` | `REJECT_HYPOTHESIS`

Anti-coherence-trap invariant: high $\Phi$ paired with weak source independence or missing adversarial coverage explicitly raises `coherence_warning` and blocks `HOLD_STABLE`.

## 5. Evaluation Benchmarks (Section 14)

| Capability | Verification Criterion |
|---|---|
| Evidence integrity | Every claim and edge traces to `event_id`, `source.url`, `lineage_id`, and verified operator signature |
| Entity resolution | Canonical alias + CIK/ticker resolution without false merges |
| Relationship discovery | Strict `is_direct` separation between primary relations and inferred co-mentions |
| Peripheral discovery | Out-of-sample $\Delta\text{Brier}$ / $\Delta\text{LogLoss}$, FWL partial correlation, bidirectional Granger precedence, $\ge 50\%$ adversarial parity |
| Anticipatory analysis | Conditional `ScenarioTree` branches with explicit `likelihood_range`, `observable_indicators`, and `invalidation_condition` |
| User agency | Open JSON contracts, append-only revision history, reproducible local SQLite or PostgreSQL storage |
