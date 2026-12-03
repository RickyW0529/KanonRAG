// KanonRAG Neo4j 5.x Property Graph Schema & Indexes (SPEC-012 §3.1)

CREATE CONSTRAINT uq_entity_id IF NOT EXISTS
FOR (e:Entity) REQUIRE e.entity_id IS UNIQUE;

CREATE INDEX idx_entity_status IF NOT EXISTS FOR (e:Entity) ON (e.entity_status);
CREATE INDEX idx_entity_bucket IF NOT EXISTS FOR (e:Entity) ON (e.bucket_id);

// 8 Active Native Relation Types + :HIST_REL fact_id indexes
CREATE INDEX idx_rel_legal_rep_fid IF NOT EXISTS FOR ()-[r:LEGAL_REP_OF]-()   ON (r.fact_id);
CREATE INDEX idx_rel_kinship_fid   IF NOT EXISTS FOR ()-[r:KINSHIP_WITH]-()   ON (r.fact_id);
CREATE INDEX idx_rel_share_fid     IF NOT EXISTS FOR ()-[r:HOLDS_SHARE]-()    ON (r.fact_id);
CREATE INDEX idx_rel_guar_fid      IF NOT EXISTS FOR ()-[r:GUARANTEES]-()     ON (r.fact_id);
CREATE INDEX idx_rel_implicit_fid  IF NOT EXISTS FOR ()-[r:IMPLICIT_ASSOC]-() ON (r.fact_id);
CREATE INDEX idx_rel_super_fid     IF NOT EXISTS FOR ()-[r:SUPERSEDES]-()     ON (r.fact_id);
CREATE INDEX idx_rel_supp_fid      IF NOT EXISTS FOR ()-[r:SUPPLEMENTS]-()    ON (r.fact_id);
CREATE INDEX idx_rel_refers_fid    IF NOT EXISTS FOR ()-[r:REFERS_TO]-()      ON (r.fact_id);
CREATE INDEX idx_rel_hist_fid      IF NOT EXISTS FOR ()-[h:HIST_REL]-()       ON (h.fact_id);
CREATE INDEX idx_rel_hist_dates    IF NOT EXISTS FOR ()-[h:HIST_REL]-()       ON (h.orig_rel_type, h.valid_from, h.valid_to);

// 256-Bucket Reconciliation Indexes
CREATE INDEX idx_rel_legal_rep_bucket IF NOT EXISTS FOR ()-[r:LEGAL_REP_OF]-()   ON (r.bucket_id);
CREATE INDEX idx_rel_kinship_bucket   IF NOT EXISTS FOR ()-[r:KINSHIP_WITH]-()   ON (r.bucket_id);
CREATE INDEX idx_rel_share_bucket     IF NOT EXISTS FOR ()-[r:HOLDS_SHARE]-()    ON (r.bucket_id);
CREATE INDEX idx_rel_guar_bucket      IF NOT EXISTS FOR ()-[r:GUARANTEES]-()     ON (r.bucket_id);
CREATE INDEX idx_rel_implicit_bucket  IF NOT EXISTS FOR ()-[r:IMPLICIT_ASSOC]-() ON (r.bucket_id);
CREATE INDEX idx_rel_super_bucket     IF NOT EXISTS FOR ()-[r:SUPERSEDES]-()     ON (r.bucket_id);
CREATE INDEX idx_rel_supp_bucket      IF NOT EXISTS FOR ()-[r:SUPPLEMENTS]-()    ON (r.bucket_id);
CREATE INDEX idx_rel_refers_bucket    IF NOT EXISTS FOR ()-[r:REFERS_TO]-()      ON (r.bucket_id);
