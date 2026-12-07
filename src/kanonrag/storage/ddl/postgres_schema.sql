-- KanonRAG PostgreSQL 16 + pgvector 0.8+ Physical Schema (SPEC-012, 14 Tables)

CREATE EXTENSION IF NOT EXISTS btree_gist;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS vector;

CREATE OR REPLACE FUNCTION fn_format_lsn_hex(p_tli INT, p_lsn PG_LSN, p_seq INT)
RETURNS CHAR(25) LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
    SELECT upper(
        lpad(to_hex(p_tli), 4, '0')
        || lpad(split_part(p_lsn::text, '/', 1), 8, '0')
        || lpad(split_part(p_lsn::text, '/', 2), 8, '0')
        || lpad(to_hex(p_seq), 5, '0')
    )::char(25);
$$;

-- Table 1: kb_ontology_schemas
CREATE TABLE IF NOT EXISTS kb_ontology_schemas (
    ontology_version    VARCHAR(32)     NOT NULL,
    rel_type            VARCHAR(64)     NOT NULL,
    allowed_subj_types  TEXT[]          NOT NULL,
    allowed_obj_types   TEXT[]          NOT NULL,
    exclusivity_policy  VARCHAR(24)     NOT NULL,
    ppr_edge_weight     NUMERIC(4,3)    NOT NULL DEFAULT 1.000,
    extract_json_schema JSONB           NOT NULL,
    nli_hypothesis_tpl  TEXT            NOT NULL,
    is_active           BOOLEAN         NOT NULL DEFAULT TRUE,
    updated_at          TIMESTAMPTZ     NOT NULL DEFAULT now(),
    PRIMARY KEY (ontology_version, rel_type),
    CONSTRAINT chk_ont_excl_policy CHECK (
        exclusivity_policy IN ('NONE', 'TARGET_EXCLUSIVE', 'SYMMETRIC_EXCLUSIVE')
    ),
    CONSTRAINT chk_ont_ppr_weight CHECK (ppr_edge_weight > 0.000 AND ppr_edge_weight <= 5.000)
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_kb_ontology_active_rel
    ON kb_ontology_schemas (rel_type)
    WHERE is_active = TRUE;

-- Table 2: kb_entities
CREATE TABLE IF NOT EXISTS kb_entities (
    entity_id           VARCHAR(64)     NOT NULL PRIMARY KEY,
    entity_type         VARCHAR(32)     NOT NULL,
    canonical_name      VARCHAR(256)    NOT NULL,
    normalized_aliases  TEXT[]          NOT NULL DEFAULT '{}',
    cert_no_hmac        CHAR(64)        NULL,
    cert_no_cipher      BYTEA           NULL,
    cert_no_masked      VARCHAR(32)     NULL,
    risk_status         VARCHAR(32)     NOT NULL DEFAULT '正常',
    entity_status       VARCHAR(16)     NOT NULL,
    merged_into_id      VARCHAR(64)     NULL REFERENCES kb_entities(entity_id),
    ver_tli             INT             NOT NULL,
    ver_lsn             PG_LSN          NOT NULL,
    ver_seq             INT             NOT NULL,
    created_at          TIMESTAMPTZ     NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ     NOT NULL DEFAULT now(),
    CONSTRAINT chk_ent_type CHECK (
        entity_type IN ('Company', 'Person', 'PolicyDoc', 'Clause')
    ),
    CONSTRAINT chk_ent_status CHECK (
        entity_status IN ('VERIFIED', 'PROVISIONAL', 'MERGED')
    ),
    CONSTRAINT chk_ent_merge_ptr CHECK (
        (entity_status = 'MERGED' AND merged_into_id IS NOT NULL AND merged_into_id <> entity_id)
        OR (entity_status <> 'MERGED' AND merged_into_id IS NULL)
    )
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_kb_entities_cert_active
    ON kb_entities (entity_type, cert_no_hmac)
    WHERE cert_no_hmac IS NOT NULL AND entity_status <> 'MERGED';

CREATE INDEX IF NOT EXISTS idx_kb_entities_name_trgm
    ON kb_entities USING gin (canonical_name gin_trgm_ops)
    WHERE entity_status <> 'MERGED';

CREATE INDEX IF NOT EXISTS idx_kb_entities_aliases_gin
    ON kb_entities USING gin (normalized_aliases)
    WHERE entity_status <> 'MERGED';

CREATE INDEX IF NOT EXISTS idx_kb_entities_clause_type
    ON kb_entities (entity_type)
    WHERE entity_type = 'Clause' AND entity_status <> 'MERGED';

CREATE INDEX IF NOT EXISTS idx_kb_entities_merged_into
    ON kb_entities (merged_into_id)
    WHERE merged_into_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_kb_entities_bucket256
    ON kb_entities ((get_byte(decode(md5(entity_id), 'hex'), 0)))
    WHERE entity_status <> 'MERGED';

-- Table 3: kb_canonical_facts
CREATE TABLE IF NOT EXISTS kb_canonical_facts (
    fact_id                     VARCHAR(64)     NOT NULL PRIMARY KEY,
    subj_entity_id              VARCHAR(64)     NOT NULL REFERENCES kb_entities(entity_id),
    obj_entity_id               VARCHAR(64)     NOT NULL REFERENCES kb_entities(entity_id),
    rel_type                    VARCHAR(64)     NOT NULL,
    rel_sub_type                VARCHAR(64)     NOT NULL DEFAULT '',
    external_biz_key            VARCHAR(128)    NOT NULL DEFAULT '',
    exclusivity_mode            VARCHAR(24)     NOT NULL,
    rel_props                   JSONB           NOT NULL DEFAULT '{}'::jsonb,
    source_channel              VARCHAR(24)     NOT NULL,
    authority_rank              SMALLINT        NOT NULL DEFAULT 50,
    source_chunk_ids            TEXT[]          NOT NULL DEFAULT '{}',
    verbatim_quote              TEXT            NULL,
    table_cell_ref              JSONB           NULL,
    confidence                  NUMERIC(4,3)    NOT NULL DEFAULT 1.000,
    report_publish_date         DATE            NULL,
    valid_from                  DATE            NOT NULL,
    valid_to                    DATE            NULL,
    is_masked                   BOOLEAN         NOT NULL DEFAULT FALSE,
    effective_visibility_tier   VARCHAR(24)     NOT NULL,
    owner_org_codes             TEXT[]          NOT NULL DEFAULT '{}',
    effective_acl_roles         TEXT[]          NOT NULL DEFAULT '{}',
    ver_tli                     INT             NOT NULL,
    ver_lsn                     PG_LSN          NOT NULL,
    ver_seq                     INT             NOT NULL,
    ingested_at                 TIMESTAMPTZ     NOT NULL DEFAULT now(),
    invalidated_at              TIMESTAMPTZ     NULL,
    base_visibility_tier        VARCHAR(24)     NULL,
    base_owner_org_codes        TEXT[]          NOT NULL DEFAULT '{}',
    base_acl_roles              TEXT[]          NOT NULL DEFAULT '{}',
    has_structured_support      BOOLEAN         NOT NULL DEFAULT FALSE,
    chunk_evidence_map          JSONB           NOT NULL DEFAULT '{}'::jsonb,
    CONSTRAINT chk_fact_excl_mode CHECK (
        exclusivity_mode IN ('NONE', 'TARGET_EXCLUSIVE', 'SYMMETRIC_EXCLUSIVE')
    ),
    CONSTRAINT chk_fact_auth_rank CHECK (authority_rank BETWEEN 1 AND 100),
    CONSTRAINT chk_fact_confidence CHECK (confidence >= 0.000 AND confidence <= 1.000),
    CONSTRAINT chk_fact_valid_range CHECK (valid_to IS NULL OR valid_to > valid_from),
    CONSTRAINT chk_fact_sym_order CHECK (
        exclusivity_mode <> 'SYMMETRIC_EXCLUSIVE' OR subj_entity_id < obj_entity_id
    ),
    CONSTRAINT chk_fact_vis_tier CHECK (
        effective_visibility_tier IN ('PUBLIC_FULL', 'CROSS_ORG_CLUE', 'STRICT_ISOLATED')
    ),
    CONSTRAINT chk_fact_base_vis_tier CHECK (
        base_visibility_tier IS NULL
        OR base_visibility_tier IN ('PUBLIC_FULL', 'CROSS_ORG_CLUE', 'STRICT_ISOLATED')
    ),
    CONSTRAINT excl_fact_target_temporal EXCLUDE USING gist (
        obj_entity_id WITH =,
        rel_type WITH =,
        daterange(valid_from, valid_to, '[)') WITH &&
    ) WHERE (exclusivity_mode = 'TARGET_EXCLUSIVE' AND is_masked = FALSE)
);

CREATE INDEX IF NOT EXISTS idx_kb_facts_subj_active
    ON kb_canonical_facts (subj_entity_id, rel_type)
    WHERE valid_to IS NULL AND is_masked = FALSE;

CREATE INDEX IF NOT EXISTS idx_kb_facts_obj_active
    ON kb_canonical_facts (obj_entity_id, rel_type)
    WHERE valid_to IS NULL AND is_masked = FALSE;

CREATE INDEX IF NOT EXISTS idx_kb_facts_subj_hist ON kb_canonical_facts (subj_entity_id, valid_from, valid_to);
CREATE INDEX IF NOT EXISTS idx_kb_facts_obj_hist  ON kb_canonical_facts (obj_entity_id, valid_from, valid_to);

CREATE INDEX IF NOT EXISTS idx_kb_facts_chunks_gin
    ON kb_canonical_facts USING gin (source_chunk_ids)
    WHERE valid_to IS NULL;

CREATE INDEX IF NOT EXISTS idx_kb_facts_bucket256
    ON kb_canonical_facts ((get_byte(decode(md5(fact_id), 'hex'), 0)))
    WHERE valid_to IS NULL AND is_masked = FALSE;

CREATE OR REPLACE FUNCTION fn_chk_symmetric_exclusive_facts()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.exclusivity_mode = 'SYMMETRIC_EXCLUSIVE' AND NEW.is_masked = FALSE THEN
        IF EXISTS (
            SELECT 1
            FROM kb_canonical_facts f
            WHERE f.fact_id <> NEW.fact_id
              AND f.rel_type = NEW.rel_type
              AND f.rel_sub_type = NEW.rel_sub_type
              AND f.exclusivity_mode = 'SYMMETRIC_EXCLUSIVE'
              AND f.is_masked = FALSE
              AND (
                  f.subj_entity_id IN (NEW.subj_entity_id, NEW.obj_entity_id)
                  OR f.obj_entity_id IN (NEW.subj_entity_id, NEW.obj_entity_id)
              )
              AND daterange(f.valid_from, f.valid_to, '[)') && daterange(NEW.valid_from, NEW.valid_to, '[)')
        ) THEN
            RAISE EXCEPTION 'SYMMETRIC_EXCLUSIVE temporal overlap violation for fact %', NEW.fact_id
                USING ERRCODE = '23P01';
        END IF;
    END IF;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_kb_facts_sym_excl ON kb_canonical_facts;
CREATE TRIGGER trg_kb_facts_sym_excl
    BEFORE INSERT OR UPDATE ON kb_canonical_facts
    FOR EACH ROW EXECUTE FUNCTION fn_chk_symmetric_exclusive_facts();

-- Table 4: kb_entity_merge_lineage
CREATE TABLE IF NOT EXISTS kb_entity_merge_lineage (
    lineage_id          BIGSERIAL       NOT NULL PRIMARY KEY,
    action_type         VARCHAR(16)     NOT NULL,
    source_entity_id    VARCHAR(64)     NOT NULL REFERENCES kb_entities(entity_id),
    target_entity_id    VARCHAR(64)     NOT NULL REFERENCES kb_entities(entity_id),
    affected_fact_ids   TEXT[]          NOT NULL,
    prev_entity_status  VARCHAR(16)     NOT NULL,
    parent_merge_id     BIGINT          NULL REFERENCES kb_entity_merge_lineage(lineage_id),
    operator_id         VARCHAR(64)     NOT NULL,
    reason              VARCHAR(256)    NOT NULL,
    commit_lsn          PG_LSN          NOT NULL,
    created_at          TIMESTAMPTZ     NOT NULL DEFAULT now(),
    CONSTRAINT chk_lineage_action CHECK (action_type IN ('MERGE', 'SPLIT')),
    CONSTRAINT chk_lineage_prev_status CHECK (prev_entity_status IN ('VERIFIED', 'PROVISIONAL')),
    CONSTRAINT chk_lineage_parent CHECK (
        (action_type = 'MERGE' AND parent_merge_id IS NULL)
        OR (action_type = 'SPLIT' AND parent_merge_id IS NOT NULL)
    )
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_kb_lineage_single_split
    ON kb_entity_merge_lineage (parent_merge_id)
    WHERE action_type = 'SPLIT';

-- Table 5: kb_documents
CREATE TABLE IF NOT EXISTS kb_documents (
    doc_id              VARCHAR(64)     NOT NULL PRIMARY KEY,
    doc_title           VARCHAR(512)    NOT NULL,
    masked_doc_title    VARCHAR(256)    NOT NULL,
    doc_no              VARCHAR(128)    NULL,
    doc_category        VARCHAR(32)     NOT NULL,
    provenance_type     VARCHAR(32)     NOT NULL,
    visibility_tier     VARCHAR(24)     NOT NULL,
    org_code            VARCHAR(32)     NOT NULL,
    acl_roles           TEXT[]          NOT NULL DEFAULT '{}',
    ocr_confidence      NUMERIC(3,2)    NOT NULL,
    ingest_status       VARCHAR(24)     NOT NULL,
    publish_date        DATE            NOT NULL,
    valid_from          DATE            NOT NULL,
    valid_to            DATE            NULL,
    content_uri         VARCHAR(512)    NOT NULL,
    content_sha256      CHAR(64)        NOT NULL,
    ingested_at         TIMESTAMPTZ     NOT NULL DEFAULT now(),
    invalidated_at      TIMESTAMPTZ     NULL,
    CONSTRAINT chk_doc_category CHECK (
        doc_category IN ('POLICY', 'REPORT', 'AUDIT', 'EXTERNAL')
    ),
    CONSTRAINT chk_doc_provenance CHECK (
        provenance_type IN ('POLICY_ORIGINAL', 'REPORT_ORIGINAL', 'AUDIT_ARCHIVE', 'EXTERNAL_FILING', 'AI_DERIVED_SUMMARY')
    ),
    CONSTRAINT chk_doc_vis_tier CHECK (
        visibility_tier IN ('PUBLIC_FULL', 'CROSS_ORG_CLUE', 'STRICT_ISOLATED')
    ),
    CONSTRAINT chk_doc_ingest_status CHECK (
        ingest_status IN ('QUEUED', 'PARSING', 'INDEXED', 'EXCEPTION_PENDING', 'BLOCKED')
    ),
    CONSTRAINT chk_doc_valid_range CHECK (valid_to IS NULL OR valid_to > valid_from)
);

CREATE INDEX IF NOT EXISTS idx_kb_documents_doc_no ON kb_documents (doc_no) WHERE doc_no IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_kb_documents_status ON kb_documents (ingest_status, ingested_at);

-- Table 6: kb_chunks
CREATE TABLE IF NOT EXISTS kb_chunks (
    chunk_id            VARCHAR(64)     NOT NULL PRIMARY KEY,
    doc_id              VARCHAR(64)     NOT NULL REFERENCES kb_documents(doc_id),
    parent_chunk_id     VARCHAR(64)     NULL REFERENCES kb_chunks(chunk_id),
    prev_chunk_id       VARCHAR(64)     NULL REFERENCES kb_chunks(chunk_id),
    chunk_type          VARCHAR(24)     NOT NULL,
    page_no             INT             NOT NULL,
    section_path        VARCHAR(512)    NOT NULL,
    raw_text            TEXT            NOT NULL,
    contextualized_text TEXT            NOT NULL,
    table_coord_meta    JSONB           NULL,
    tsv_tokens          TSVECTOR        NOT NULL,
    doc_category        VARCHAR(32)     NOT NULL,
    org_code            VARCHAR(32)     NOT NULL,
    visibility_tier     VARCHAR(24)     NOT NULL,
    acl_roles           TEXT[]          NOT NULL DEFAULT '{}',
    is_active           BOOLEAN         NOT NULL DEFAULT TRUE,
    valid_from          DATE            NOT NULL,
    valid_to            DATE            NULL,
    ver_tli             INT             NOT NULL,
    ver_lsn             PG_LSN          NOT NULL,
    ver_seq             INT             NOT NULL,
    CONSTRAINT chk_chunk_type CHECK (
        chunk_type IN ('DIRECTORY_NODE', 'CLAUSE_BODY', 'TABLE_BLOCK', 'FOOTNOTE')
    ),
    CONSTRAINT chk_chunk_table_meta CHECK (
        chunk_type <> 'TABLE_BLOCK' OR table_coord_meta IS NOT NULL
    ),
    CONSTRAINT chk_chunk_vis_tier CHECK (
        visibility_tier IN ('PUBLIC_FULL', 'CROSS_ORG_CLUE', 'STRICT_ISOLATED')
    )
);

CREATE INDEX IF NOT EXISTS idx_kb_chunks_tsv_active
    ON kb_chunks USING gin (tsv_tokens)
    WHERE is_active = TRUE;

CREATE INDEX IF NOT EXISTS idx_kb_chunks_doc_tree
    ON kb_chunks (doc_id, parent_chunk_id);

CREATE INDEX IF NOT EXISTS idx_kb_chunks_acl_filter
    ON kb_chunks (visibility_tier, org_code, doc_category)
    WHERE is_active = TRUE;

CREATE INDEX IF NOT EXISTS idx_kb_chunks_bucket256
    ON kb_chunks ((get_byte(decode(md5(chunk_id), 'hex'), 0)))
    WHERE is_active = TRUE;

-- Table 7: kb_chunk_embeddings
CREATE TABLE IF NOT EXISTS kb_chunk_embeddings (
    model_id            VARCHAR(64)     NOT NULL,
    chunk_id            VARCHAR(64)     NOT NULL,
    embedding           VECTOR(1024)    NOT NULL,
    doc_category        VARCHAR(32)     NOT NULL,
    org_code            VARCHAR(32)     NOT NULL,
    visibility_tier     VARCHAR(24)     NOT NULL,
    acl_roles           TEXT[]          NOT NULL DEFAULT '{}',
    is_active           BOOLEAN         NOT NULL DEFAULT TRUE,
    ver_tli             INT             NOT NULL,
    ver_lsn             PG_LSN          NOT NULL,
    ver_seq             INT             NOT NULL,
    updated_at          TIMESTAMPTZ     NOT NULL DEFAULT now(),
    PRIMARY KEY (model_id, chunk_id)
) PARTITION BY LIST (model_id);

CREATE TABLE IF NOT EXISTS kb_chunk_embeddings_emb_zh_v1
    PARTITION OF kb_chunk_embeddings FOR VALUES IN ('emb-zh-v1');

CREATE INDEX IF NOT EXISTS idx_chunk_emb_v1_hnsw_active
    ON kb_chunk_embeddings_emb_zh_v1 USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128)
    WHERE is_active = TRUE;

CREATE INDEX IF NOT EXISTS idx_chunk_emb_v1_narrow_filter
    ON kb_chunk_embeddings_emb_zh_v1 (org_code, doc_category, visibility_tier)
    WHERE is_active = TRUE;

CREATE INDEX IF NOT EXISTS idx_chunk_emb_v1_vis_cat
    ON kb_chunk_embeddings_emb_zh_v1 (visibility_tier, doc_category)
    WHERE is_active = TRUE;

CREATE INDEX IF NOT EXISTS idx_chunk_emb_v1_bucket256
    ON kb_chunk_embeddings_emb_zh_v1 ((get_byte(decode(md5(chunk_id), 'hex'), 0)))
    WHERE is_active = TRUE;

-- Table 8: kb_graph_embeddings
CREATE TABLE IF NOT EXISTS kb_graph_embeddings (
    model_id            VARCHAR(64)     NOT NULL,
    target_type         VARCHAR(16)     NOT NULL,
    target_id           VARCHAR(64)     NOT NULL,
    semantic_text       TEXT            NOT NULL,
    embedding           VECTOR(1024)    NOT NULL,
    type_filter_code    VARCHAR(64)     NOT NULL,
    visibility_tier     VARCHAR(24)     NOT NULL,
    owner_org_codes     TEXT[]          NOT NULL DEFAULT '{}',
    acl_roles           TEXT[]          NOT NULL DEFAULT '{}',
    is_active           BOOLEAN         NOT NULL DEFAULT TRUE,
    ver_tli             INT             NOT NULL,
    ver_lsn             PG_LSN          NOT NULL,
    ver_seq             INT             NOT NULL,
    updated_at          TIMESTAMPTZ     NOT NULL DEFAULT now(),
    entity_status       VARCHAR(16)     NULL,
    PRIMARY KEY (model_id, target_type, target_id),
    CONSTRAINT chk_graph_emb_target_type CHECK (target_type IN ('ENTITY', 'FACT')),
    CONSTRAINT chk_graph_emb_ent_status CHECK (
        entity_status IS NULL OR entity_status IN ('VERIFIED', 'PROVISIONAL', 'MERGED')
    )
) PARTITION BY LIST (model_id);

CREATE TABLE IF NOT EXISTS kb_graph_embeddings_emb_zh_v1
    PARTITION OF kb_graph_embeddings FOR VALUES IN ('emb-zh-v1');

CREATE INDEX IF NOT EXISTS idx_graph_emb_v1_entity_hnsw
    ON kb_graph_embeddings_emb_zh_v1 USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128)
    WHERE target_type = 'ENTITY' AND is_active = TRUE;

CREATE INDEX IF NOT EXISTS idx_graph_emb_v1_fact_hnsw
    ON kb_graph_embeddings_emb_zh_v1 USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128)
    WHERE target_type = 'FACT' AND is_active = TRUE;

CREATE INDEX IF NOT EXISTS idx_graph_emb_v1_bucket256
    ON kb_graph_embeddings_emb_zh_v1 (target_type, (get_byte(decode(md5(target_id), 'hex'), 0)))
    WHERE is_active = TRUE;

-- Table 9: kb_topic_communities
CREATE TABLE IF NOT EXISTS kb_topic_communities (
    community_id        VARCHAR(64)     NOT NULL PRIMARY KEY,
    parent_community_id VARCHAR(64)     NULL REFERENCES kb_topic_communities(community_id),
    community_level     SMALLINT        NOT NULL,
    doc_category        VARCHAR(32)     NOT NULL,
    community_label     VARCHAR(256)    NOT NULL,
    keyword_tags        TEXT[]          NOT NULL DEFAULT '{}',
    core_entity_ids     TEXT[]          NOT NULL DEFAULT '{}',
    relation_stats      JSONB           NOT NULL DEFAULT '{}'::jsonb,
    member_chunk_ids    TEXT[]          NOT NULL DEFAULT '{}',
    rep_chunk_ids       TEXT[]          NOT NULL DEFAULT '{}',
    member_count        INT             NOT NULL DEFAULT 0,
    is_active           BOOLEAN         NOT NULL DEFAULT TRUE,
    ver_tli             INT             NOT NULL,
    ver_lsn             PG_LSN          NOT NULL,
    ver_seq             INT             NOT NULL,
    updated_at          TIMESTAMPTZ     NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_kb_comm_cat_level_active
    ON kb_topic_communities (doc_category, community_level)
    WHERE is_active = TRUE;

CREATE INDEX IF NOT EXISTS idx_kb_comm_keywords_gin ON kb_topic_communities USING gin (keyword_tags) WHERE is_active = TRUE;
CREATE INDEX IF NOT EXISTS idx_kb_comm_entities_gin ON kb_topic_communities USING gin (core_entity_ids) WHERE is_active = TRUE;
CREATE INDEX IF NOT EXISTS idx_kb_comm_members_gin  ON kb_topic_communities USING gin (member_chunk_ids) WHERE is_active = TRUE;

-- Table 10: kb_idempotency_keys
CREATE TABLE IF NOT EXISTS kb_idempotency_keys (
    created_date        DATE            NOT NULL,
    idempotency_key     VARCHAR(128)    NOT NULL,
    request_sha256      CHAR(64)        NOT NULL,
    lock_status         VARCHAR(16)     NOT NULL,
    locked_until        TIMESTAMPTZ     NOT NULL,
    http_status         INT             NULL,
    response_json       JSONB           NULL,
    created_at          TIMESTAMPTZ     NOT NULL DEFAULT now(),
    PRIMARY KEY (created_date, idempotency_key),
    CONSTRAINT chk_idem_status CHECK (lock_status IN ('IN_PROGRESS', 'COMPLETED'))
) PARTITION BY RANGE (created_date);

-- Table 11: kb_ingestion_step_journal
CREATE TABLE IF NOT EXISTS kb_ingestion_step_journal (
    doc_id              VARCHAR(64)     NOT NULL REFERENCES kb_documents(doc_id) ON DELETE CASCADE,
    step_name           VARCHAR(32)     NOT NULL,
    content_sha256      CHAR(64)        NOT NULL,
    step_status         VARCHAR(16)     NOT NULL,
    artifact_payload    JSONB           NULL,
    updated_at          TIMESTAMPTZ     NOT NULL DEFAULT now(),
    PRIMARY KEY (doc_id, step_name, content_sha256),
    CONSTRAINT chk_journal_step CHECK (
        step_name IN ('SOURCE_CHECK', 'LAYOUT_PARSE', 'CHUNK_SAVE', 'ONTOLOGY_EXTRACT', 'NLI_VERIFY', 'ENTITY_DISAMBIG')
    ),
    CONSTRAINT chk_journal_status CHECK (step_status IN ('RUNNING', 'SUCCEEDED', 'FAILED'))
);

-- Table 12: kb_extract_review_queue
CREATE TABLE IF NOT EXISTS kb_extract_review_queue (
    review_id           BIGSERIAL       NOT NULL PRIMARY KEY,
    doc_id              VARCHAR(64)     NULL REFERENCES kb_documents(doc_id),
    chunk_id            VARCHAR(64)     NULL REFERENCES kb_chunks(chunk_id),
    candidate_json      JSONB           NOT NULL,
    nli_score           NUMERIC(4,3)    NULL,
    trigger_reason      VARCHAR(64)     NOT NULL,
    status              VARCHAR(16)     NOT NULL DEFAULT 'PENDING',
    created_at          TIMESTAMPTZ     NOT NULL DEFAULT now(),
    CONSTRAINT chk_review_reason CHECK (
        trigger_reason IN ('NLI_GRAY_ZONE', 'AUTHORITY_RANK_SUPPRESSED')
    ),
    CONSTRAINT chk_review_status CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED'))
);

CREATE INDEX IF NOT EXISTS idx_kb_review_pending
    ON kb_extract_review_queue (status, created_at)
    WHERE status = 'PENDING';

-- Table 13: kb_query_audit_log
CREATE TABLE IF NOT EXISTS kb_query_audit_log (
    created_at          TIMESTAMPTZ     NOT NULL,
    trace_id            VARCHAR(64)     NOT NULL,
    caller_id           VARCHAR(64)     NOT NULL,
    org_code            VARCHAR(32)     NOT NULL,
    access_roles        TEXT[]          NOT NULL,
    endpoint            VARCHAR(64)     NOT NULL,
    query_mode          VARCHAR(24)     NOT NULL,
    request_payload     JSONB           NOT NULL,
    hit_fact_ids        TEXT[]          NOT NULL,
    hit_chunk_ids       TEXT[]          NOT NULL,
    degraded_operators  TEXT[]          NOT NULL,
    graph_lsn           VARCHAR(32)     NOT NULL,
    doc_lsn             VARCHAR(32)     NOT NULL,
    latency_ms          INT             NOT NULL,
    PRIMARY KEY (created_at, trace_id)
) PARTITION BY RANGE (created_at);

CREATE INDEX IF NOT EXISTS idx_kb_audit_caller_time ON kb_query_audit_log (caller_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_kb_audit_org_time    ON kb_query_audit_log (org_code, created_at DESC);

-- Table 14: kb_outbox_events
CREATE SEQUENCE IF NOT EXISTS seq_kb_outbox_scn AS BIGINT START WITH 1 INCREMENT BY 1 CACHE 1;

CREATE TABLE IF NOT EXISTS kb_outbox_consumer_cursor (
    scanner_id          VARCHAR(64)     NOT NULL PRIMARY KEY,
    last_scn            BIGINT          NOT NULL DEFAULT 0,
    last_seq            INT             NOT NULL DEFAULT 0,
    updated_at          TIMESTAMPTZ     NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS kb_outbox_events (
    created_date        DATE            NOT NULL,
    event_id            BIGSERIAL       NOT NULL,
    commit_scn          BIGINT          NOT NULL,
    tx_op_seq           INT             NOT NULL,
    routing_key         VARCHAR(64)     NOT NULL,
    event_type          VARCHAR(32)     NOT NULL,
    payload             JSONB           NOT NULL,
    created_at          TIMESTAMPTZ     NOT NULL DEFAULT now(),
    PRIMARY KEY (created_date, event_id)
) PARTITION BY RANGE (created_date);

CREATE INDEX IF NOT EXISTS idx_kb_outbox_scn_seq ON kb_outbox_events (commit_scn ASC, tx_op_seq ASC);

-- Pre-create initial daily (D-1 .. D+7) and monthly (M0 .. M+3) range partitions on bootstrap
DO $$
DECLARE
    d DATE;
    m_start TIMESTAMPTZ;
    m_end TIMESTAMPTZ;
    sfx TEXT;
BEGIN
    FOR d IN SELECT generate_series(CURRENT_DATE - 1, CURRENT_DATE + 7, INTERVAL '1 day')::date LOOP
        sfx := to_char(d, 'YYYYMMDD');
        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS kb_idempotency_keys_p%s PARTITION OF kb_idempotency_keys FOR VALUES FROM (%L) TO (%L)',
            sfx, d, d + 1
        );
        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS kb_outbox_events_p%s PARTITION OF kb_outbox_events FOR VALUES FROM (%L) TO (%L)',
            sfx, d, d + 1
        );
    END LOOP;

    FOR i IN 0..3 LOOP
        m_start := date_trunc('month', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' + make_interval(months => i);
        m_end := m_start + INTERVAL '1 month';
        sfx := to_char(m_start AT TIME ZONE 'UTC', 'YYYYMM');
        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS kb_query_audit_log_p%s PARTITION OF kb_query_audit_log FOR VALUES FROM (%L) TO (%L)',
            sfx, m_start, m_end
        );
    END LOOP;
END $$;

-- Seed Default Ontology Rules (v1.0)
INSERT INTO kb_ontology_schemas (
    ontology_version, rel_type, allowed_subj_types, allowed_obj_types,
    exclusivity_policy, ppr_edge_weight, extract_json_schema, nli_hypothesis_tpl, is_active
) VALUES
('v1.0', 'LEGAL_REP_OF', ARRAY['Person'], ARRAY['Company'], 'TARGET_EXCLUSIVE', 1.000, '{"type":"object"}', '{valid_from_clause}{subj_name}担任{obj_name}的法定代表人。', TRUE),
('v1.0', 'KINSHIP_WITH', ARRAY['Person'], ARRAY['Person'], 'NONE', 0.950, '{"type":"object"}', '{valid_from_clause}{subj_name}与{obj_name}存在{rel_sub_type_or_default}亲属关系。', TRUE),
('v1.0', 'HOLDS_SHARE', ARRAY['Person','Company'], ARRAY['Company'], 'NONE', 1.000, '{"type":"object"}', '{valid_from_clause}{subj_name}持有{obj_name}股权{formatted_rel_props}。', TRUE),
('v1.0', 'GUARANTEES', ARRAY['Person','Company'], ARRAY['Company'], 'NONE', 1.000, '{"type":"object"}', '{valid_from_clause}{subj_name}对{obj_name}承担{rel_sub_type_or_default}担保{biz_key_clause}{formatted_rel_props}。', TRUE),
('v1.0', 'IMPLICIT_ASSOC', ARRAY['Person','Company'], ARRAY['Company'], 'NONE', 0.850, '{"type":"object"}', '{valid_from_clause}{subj_name}与{obj_name}存在隐性关联关系{formatted_rel_props}。', TRUE),
('v1.0', 'SUPERSEDES', ARRAY['PolicyDoc','Clause'], ARRAY['PolicyDoc','Clause'], 'NONE', 0.900, '{"type":"object"}', '{valid_from_clause}制度《{subj_name}》替代废止《{obj_name}》。', TRUE),
('v1.0', 'SUPPLEMENTS', ARRAY['PolicyDoc','Clause'], ARRAY['PolicyDoc','Clause'], 'NONE', 0.900, '{"type":"object"}', '{valid_from_clause}《{subj_name}》对《{obj_name}》作出补充修订。', TRUE),
('v1.0', 'REFERS_TO', ARRAY['PolicyDoc','Clause'], ARRAY['PolicyDoc','Clause'], 'NONE', 0.850, '{"type":"object"}', '{valid_from_clause}《{subj_name}》引用适用《{obj_name}》。', TRUE)
ON CONFLICT (ontology_version, rel_type) DO NOTHING;
