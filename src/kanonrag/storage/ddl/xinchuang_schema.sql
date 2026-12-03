-- KanonRAG OceanBase 4.x / GaussDB Equivalent Exclusivity & Outbox Schema (SPEC-012 §5)

ALTER TABLE kb_canonical_facts
    ADD COLUMN IF NOT EXISTS active_target_key VARCHAR(140)
    GENERATED ALWAYS AS (
        CASE
            WHEN valid_to IS NULL AND NOT is_masked AND exclusivity_mode = 'TARGET_EXCLUSIVE'
            THEN obj_entity_id || '|' || rel_type
            ELSE NULL
        END
    ) STORED;

CREATE UNIQUE INDEX IF NOT EXISTS uq_kb_facts_active_target_xinchuang
    ON kb_canonical_facts (active_target_key)
    WHERE active_target_key IS NOT NULL;

CREATE OR REPLACE FUNCTION fn_chk_target_exclusive_history_xinchuang()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.exclusivity_mode = 'TARGET_EXCLUSIVE' AND NEW.is_masked = FALSE THEN
        IF EXISTS (
            SELECT 1
            FROM kb_canonical_facts f
            WHERE f.fact_id <> NEW.fact_id
              AND f.obj_entity_id = NEW.obj_entity_id
              AND f.rel_type = NEW.rel_type
              AND f.exclusivity_mode = 'TARGET_EXCLUSIVE'
              AND f.is_masked = FALSE
              AND f.valid_from < COALESCE(NEW.valid_to, DATE '9999-12-31')
              AND NEW.valid_from < COALESCE(f.valid_to, DATE '9999-12-31')
        ) THEN
            RAISE EXCEPTION 'TARGET_EXCLUSIVE temporal overlap violation for fact %', NEW.fact_id
                USING ERRCODE = '23P01';
        END IF;
    END IF;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_kb_facts_target_excl_xc ON kb_canonical_facts;
CREATE TRIGGER trg_kb_facts_target_excl_xc
    BEFORE INSERT OR UPDATE ON kb_canonical_facts
    FOR EACH ROW EXECUTE FUNCTION fn_chk_target_exclusive_history_xinchuang();
