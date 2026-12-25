# Truth Trail: Sovereign Intelligence Mesh

A distributed, agentic intelligence commons for public evidence, cross-domain analysis, peripheral variable discovery, and anticipatory reasoning.

## Components Included

- **Shared Evidence Protocol (`truth_trail.protocol`)**: Strict `observation` / `claim` / `hypothesis` epistemic separation, 5-dimensional timestamps, source-lineage clustering, cryptographic node signatures, 4-message mesh protocol, and 8-field anti-echo-chamber hypothesis records.
- **Versioned Temporal Graph & Multiscale Engine (`truth_trail.graph`)**: PostgreSQL DDL (`sql/schema.sql`) + zero-config SQLite store with point-in-time public availability masking (`as_of_published_at`), entity resolution, and $S_0 \dots S_4$ scale projections ($G_{s+1} = R_s(G_s)$).
- **Three Live Bidirectional Observation Nodes (`truth_trail.nodes`)**:
  - `GovernmentRegulatoryNode` — live Federal Register API (`federalregister.gov`)
  - `SECOwnershipNode` — live SEC EDGAR API (`data.sec.gov`) with `w1`/`w2`/`w3` institutional exposure heads and disclosure-lag masks
  - `NewsWireNode` — live multi-publisher RSS/wire ingestion with source-lineage syndication clustering
- **6-Agent Reasoning Mesh + Peripheral Variable Discovery (`truth_trail.reasoning` + `pvd`)**:
  - `CorrelationAgent`, `PeripheralDiscoveryAgent` (powered by the standalone `pvd` engine with $S(z) = f(R_z, T_z, I_z, C_z, D_z)$, $\Delta P(Y)$, Granger precedence, Fisher-$z$ regime-break tests, and $\ge 50\%$ adversarial parity), `TemporalAgent`, `MultiscaleAgent`, `AdversarialAgent`, and `ScenarioAgent`.
- **Z³ Adjudicator (`truth_trail.reasoning.adjudicator`)**: Evaluates `novelty`, $\Phi$, $\sigma$, source independence, and contradiction load to emit one of the 7 operational transitions (`HOLD_STABLE`, `NEW_EVIDENCE`, `EXPAND_HYPOTHESIS`, `REQUEST_PERIPHERAL_ANALYSIS`, `REQUEST_COUNTEREVIDENCE`, `REVISE_MODEL`, `REJECT_HYPOTHESIS`).
- **Streaming-First API (`truth_trail.api`)**: FastAPI + Server-Sent Events (`/stream`, `/events`, `/graph/edges`, `/graph/multiscale`, `/investigate`).

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
python3 examples/live_investigation.py
```

See [SPEC.md](SPEC.md) for the complete technical specification and [sql/schema.sql](sql/schema.sql) for the PostgreSQL schema.
