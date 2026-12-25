-- Truth Trail: Sovereign Intelligence Mesh
-- PostgreSQL Reference Schema (pgvector-ready, append-only versioned evidence & temporal graph)

CREATE EXTENSION IF NOT EXISTS pgcrypto;
-- Enable pgvector when deploying semantic retrieval:
-- CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Canonical Entity Registry (S0..S4 multiscale tagged)
CREATE TABLE IF NOT EXISTS entities (
    entity_id        TEXT PRIMARY KEY,
    canonical_name   TEXT NOT NULL,
    entity_type      TEXT NOT NULL,          -- company | institution | agency | person_public | sector | resource | legislation | country
    scale_level      TEXT NOT NULL DEFAULT 'S0', -- S0..S4
    parent_entity_id TEXT REFERENCES entities(entity_id),
    external_ids     JSONB NOT NULL DEFAULT '{}'::jsonb, -- cik, ticker, lei, fr_agency_slug, etc.
    aliases          JSONB NOT NULL DEFAULT '[]'::jsonb,
    geography        JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata         JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(entity_type);
CREATE INDEX IF NOT EXISTS idx_entities_scale ON entities(scale_level);

-- 2. Source Lineage Table (distinguishes independent reporting from syndicated reprints)
CREATE TABLE IF NOT EXISTS source_lineages (
    lineage_id       TEXT PRIMARY KEY,
    origin_publisher TEXT NOT NULL,
    origin_url       TEXT,
    first_seen_at    TIMESTAMPTZ NOT NULL,
    fingerprint      TEXT NOT NULL,
    reprint_count    INTEGER NOT NULL DEFAULT 1,
    metadata         JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- 3. Evidence Events (strict epistemic separation: observation | claim | hypothesis)
CREATE TABLE IF NOT EXISTS evidence_events (
    event_id         TEXT NOT NULL,
    revision         INTEGER NOT NULL DEFAULT 1,
    node_id          TEXT NOT NULL,
    epistemic_class  TEXT NOT NULL CHECK (epistemic_class IN ('observation', 'claim', 'hypothesis')),
    evidence_class   TEXT NOT NULL CHECK (evidence_class IN ('primary', 'secondary', 'derived')),
    event_type       TEXT NOT NULL,
    subject_ids      JSONB NOT NULL DEFAULT '[]'::jsonb,
    object_ids       JSONB NOT NULL DEFAULT '[]'::jsonb,
    claims           JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_publisher TEXT NOT NULL,
    source_url       TEXT NOT NULL,
    source_id        TEXT NOT NULL,
    lineage_id       TEXT NOT NULL REFERENCES source_lineages(lineage_id),
    -- Multidimensional time (prevents occurrence vs public availability confusion)
    event_time       TIMESTAMPTZ NOT NULL,
    effective_time   TIMESTAMPTZ,
    published_at     TIMESTAMPTZ NOT NULL,
    observed_at      TIMESTAMPTZ NOT NULL,
    recorded_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    geography        JSONB NOT NULL DEFAULT '[]'::jsonb,
    topics           JSONB NOT NULL DEFAULT '[]'::jsonb,
    relationships    JSONB NOT NULL DEFAULT '[]'::jsonb,
    confidence       DOUBLE PRECISION NOT NULL DEFAULT 0.8,
    operator_id      TEXT NOT NULL,
    signature        TEXT NOT NULL,
    payload          JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (event_id, revision)
);

CREATE INDEX IF NOT EXISTS idx_events_node ON evidence_events(node_id);
CREATE INDEX IF NOT EXISTS idx_events_published ON evidence_events(published_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_lineage ON evidence_events(lineage_id);
CREATE INDEX IF NOT EXISTS idx_events_epistemic ON evidence_events(epistemic_class);

-- 4. Shared Temporal Graph Edges (typed semantic relationships, never generic weights)
CREATE TABLE IF NOT EXISTS temporal_edges (
    edge_id          TEXT NOT NULL,
    revision         INTEGER NOT NULL DEFAULT 1,
    source_entity_id TEXT NOT NULL REFERENCES entities(entity_id),
    target_entity_id TEXT NOT NULL REFERENCES entities(entity_id),
    relation_type    TEXT NOT NULL,          -- reported_ownership | proposed_regulation | supply_dependency | funding | litigation | public_claim | co_mentioned
    is_direct        BOOLEAN NOT NULL DEFAULT TRUE,
    epistemic_class  TEXT NOT NULL CHECK (epistemic_class IN ('observation', 'claim', 'hypothesis')),
    event_id         TEXT NOT NULL,
    source_publisher TEXT NOT NULL,
    lineage_id       TEXT NOT NULL,
    effective_start  TIMESTAMPTZ,
    effective_end    TIMESTAMPTZ,
    published_at     TIMESTAMPTZ NOT NULL,   -- Filing/disclosure availability mask boundary
    observed_at      TIMESTAMPTZ NOT NULL,
    confidence       DOUBLE PRECISION NOT NULL DEFAULT 0.8,
    attributes       JSONB NOT NULL DEFAULT '{}'::jsonb, -- e.g. ownership node w1, w2, w3 heads
    PRIMARY KEY (edge_id, revision)
);

CREATE INDEX IF NOT EXISTS idx_edges_src ON temporal_edges(source_entity_id);
CREATE INDEX IF NOT EXISTS idx_edges_tgt ON temporal_edges(target_entity_id);
CREATE INDEX IF NOT EXISTS idx_edges_rel ON temporal_edges(relation_type);
CREATE INDEX IF NOT EXISTS idx_edges_pub ON temporal_edges(published_at);

-- 5. Hypotheses (enforces all 8 mandatory anti-echo-chamber fields)
CREATE TABLE IF NOT EXISTS hypotheses (
    hypothesis_id            TEXT NOT NULL,
    version                  INTEGER NOT NULL DEFAULT 1,
    statement                TEXT NOT NULL,
    status                   TEXT NOT NULL,
    supporting_evidence      JSONB NOT NULL DEFAULT '[]'::jsonb,
    contradictory_evidence   JSONB NOT NULL DEFAULT '[]'::jsonb,
    alternative_explanations JSONB NOT NULL DEFAULT '[]'::jsonb,
    missing_variables        JSONB NOT NULL DEFAULT '[]'::jsonb,
    assumptions              JSONB NOT NULL DEFAULT '[]'::jsonb,
    falsification_conditions JSONB NOT NULL DEFAULT '[]'::jsonb,
    confidence_history       JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_independence      JSONB NOT NULL DEFAULT '{}'::jsonb,
    scenario_tree            JSONB,
    z3_state                 JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at               TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (hypothesis_id, version)
);

-- 6. Bidirectional Investigation Requests & Adjudications
CREATE TABLE IF NOT EXISTS investigation_requests (
    request_id        TEXT PRIMARY KEY,
    origin_agent      TEXT NOT NULL,
    target_node       TEXT NOT NULL,
    hypothesis_id     TEXT,
    question          TEXT NOT NULL,
    entity_scope      JSONB NOT NULL DEFAULT '[]'::jsonb,
    time_horizon      JSONB NOT NULL DEFAULT '{}'::jsonb,
    requested_outputs JSONB NOT NULL DEFAULT '[]'::jsonb,
    priority          DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    status            TEXT NOT NULL DEFAULT 'pending', -- pending | accepted | completed | deferred | rejected
    response_event_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS adjudications (
    adjudication_id   TEXT PRIMARY KEY,
    hypothesis_id     TEXT NOT NULL,
    hypothesis_version INTEGER NOT NULL,
    action            TEXT NOT NULL,         -- HOLD_STABLE | NEW_EVIDENCE | EXPAND_HYPOTHESIS | REQUEST_PERIPHERAL_ANALYSIS | REQUEST_COUNTEREVIDENCE | REVISE_MODEL | REJECT_HYPOTHESIS
    novelty           DOUBLE PRECISION NOT NULL,
    phi               DOUBLE PRECISION NOT NULL,
    sigma             DOUBLE PRECISION NOT NULL,
    independence      DOUBLE PRECISION NOT NULL,
    contradiction_load DOUBLE PRECISION NOT NULL,
    rationale         TEXT NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
