"""Neo4j 5.x dual-layer property graph store implementation (SPEC-006 §2, SPEC-009 §2, SPEC-012 §3)."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Any

from neo4j import AsyncDriver, AsyncGraphDatabase

from kanonrag.core.codecs.ids import compute_bucket_id
from kanonrag.core.codecs.lsn import ZERO_LSN_HEX, decode_lsn_hex
from kanonrag.core.domain.enums import ALL_ACTIVE_REL_TYPES, is_safe_rel_type
from kanonrag.core.domain.models import SecurityFilterPredicate
from kanonrag.storage.ports.interfaces import GraphEdgeView

_REL_UNION_PATTERN = "|".join(ALL_ACTIVE_REL_TYPES)


def _validate_rel_types(
    rel_types: list[str] | None, known_rel_types: set[str] | None = None
) -> list[str]:
    if not rel_types:
        base = list(ALL_ACTIVE_REL_TYPES)
        if known_rel_types:
            for r in sorted(known_rel_types):
                if r not in base and is_safe_rel_type(r):
                    base.append(r)
        return base
    valid = [r for r in rel_types if is_safe_rel_type(r)]
    if not valid or len(valid) != len(rel_types):
        raise ValueError(f"Disallowed relation type in {rel_types!r}")
    return valid


class Neo4jGraphStore:
    """Production Neo4j 5.x driver maintaining active native edge types + `:HIST_REL` archive layer."""

    def __init__(self, driver: AsyncDriver, database: str = "neo4j") -> None:
        self._driver = driver
        self._database = database
        self._known_rel_types: set[str] = set(ALL_ACTIVE_REL_TYPES)

    def register_known_rel_types(self, rel_types: Any) -> None:
        for r in rel_types:
            if isinstance(r, str) and is_safe_rel_type(r):
                self._known_rel_types.add(r)

    def _active_rel_union_pattern(self) -> str:
        ordered = list(ALL_ACTIVE_REL_TYPES)
        for r in sorted(self._known_rel_types):
            if r not in ordered and is_safe_rel_type(r):
                ordered.append(r)
        return "|".join(ordered)

    @classmethod
    def from_credentials(
        cls, uri: str, user: str, password: str, database: str = "neo4j"
    ) -> Neo4jGraphStore:
        driver = AsyncGraphDatabase.driver(uri, auth=(user, password))
        return cls(driver=driver, database=database)

    async def close(self) -> None:
        await self._driver.close()

    async def apply_entity_upsert(
        self, payload: dict[str, Any], lsn_hex: str, force_overwrite: bool = False
    ) -> bool:
        comp = decode_lsn_hex(lsn_hex)
        entity_id = payload["entity_id"]
        bucket_id = payload.get("bucket_id", compute_bucket_id(entity_id))
        cypher = """
        MERGE (e:Entity {entity_id: $entity_id})
        WITH e, COALESCE(e.lsn_hex, $zero_lsn) AS cur_lsn
        WHERE $lsn_hex > cur_lsn OR ($force_overwrite = true AND $lsn_hex = cur_lsn)
        SET e.entity_type = $entity_type,
            e.canonical_name = $canonical_name,
            e.cert_no_masked = $cert_no_masked,
            e.risk_status = $risk_status,
            e.entity_status = $entity_status,
            e.merged_into_id = $merged_into_id,
            e.ver_tli = $ver_tli,
            e.ver_lsn = $ver_lsn,
            e.ver_seq = $ver_seq,
            e.lsn_hex = $lsn_hex,
            e.bucket_id = $bucket_id
        WITH e
        OPTIONAL MATCH (e)-[old_m:MERGED_INTO]->()
        DELETE old_m
        WITH e
        FOREACH (_ IN CASE WHEN $entity_status = 'MERGED' AND $merged_into_id IS NOT NULL THEN [1] ELSE [] END |
            MERGE (t:Entity {entity_id: $merged_into_id})
              ON CREATE SET t.lsn_hex = $zero_lsn, t.entity_status = 'VERIFIED'
            MERGE (e)-[:MERGED_INTO]->(t)
        )
        RETURN e.entity_id AS updated_id
        """
        async with self._driver.session(database=self._database) as session:
            res = await session.run(
                cypher,
                entity_id=entity_id,
                zero_lsn=ZERO_LSN_HEX,
                lsn_hex=lsn_hex,
                force_overwrite=force_overwrite,
                entity_type=payload["entity_type"],
                canonical_name=payload["canonical_name"],
                cert_no_masked=payload.get("cert_no_masked"),
                risk_status=payload.get("risk_status", "正常"),
                entity_status=payload["entity_status"],
                merged_into_id=payload.get("merged_into_id"),
                ver_tli=comp.ver_tli,
                ver_lsn=comp.pg_lsn,
                ver_seq=comp.ver_seq,
                bucket_id=bucket_id,
            )
            rec = await res.single()
            return rec is not None

    async def apply_fact_upsert(
        self, payload: dict[str, Any], lsn_hex: str, force_overwrite: bool = False
    ) -> bool:
        rel_type = _validate_rel_types([payload["rel_type"]], self._known_rel_types)[0]
        self._known_rel_types.add(rel_type)
        comp = decode_lsn_hex(lsn_hex)
        fact_id = payload["fact_id"]
        bucket_id = payload.get("bucket_id", compute_bucket_id(fact_id))
        cypher = f"""
        MERGE (subj:Entity {{entity_id: $subj_entity_id}})
          ON CREATE SET subj.lsn_hex = $zero_lsn, subj.entity_status = 'PROVISIONAL'
        MERGE (obj:Entity {{entity_id: $obj_entity_id}})
          ON CREATE SET obj.lsn_hex = $zero_lsn, obj.entity_status = 'PROVISIONAL'
        WITH subj, obj
        OPTIONAL MATCH (sa)-[r_act:{rel_type} {{fact_id: $fact_id}}]->(oa)
        OPTIONAL MATCH (sh)-[r_hist:HIST_REL {{fact_id: $fact_id}}]->(oh)
        WITH subj, obj, r_act, sa, oa, r_hist,
             CASE
               WHEN r_act IS NOT NULL AND r_hist IS NOT NULL THEN
                 CASE WHEN r_act.lsn_hex >= r_hist.lsn_hex THEN r_act.lsn_hex ELSE r_hist.lsn_hex END
               WHEN r_act IS NOT NULL THEN r_act.lsn_hex
               WHEN r_hist IS NOT NULL THEN r_hist.lsn_hex
               ELSE $zero_lsn
             END AS max_stored_lsn
        WHERE $lsn_hex > max_stored_lsn OR ($force_overwrite = true AND $lsn_hex = max_stored_lsn)
        FOREACH (_ IN CASE WHEN r_hist IS NOT NULL THEN [1] ELSE [] END | DELETE r_hist)
        FOREACH (_ IN CASE WHEN r_act IS NOT NULL AND (sa.entity_id <> $subj_entity_id OR oa.entity_id <> $obj_entity_id) THEN [1] ELSE [] END | DELETE r_act)
        MERGE (subj)-[r_new:{rel_type} {{fact_id: $fact_id}}]->(obj)
        SET r_new.rel_sub_type = $rel_sub_type,
            r_new.external_biz_key = $external_biz_key,
            r_new.rel_props_json = $rel_props_json,
            r_new.authority_rank = $authority_rank,
            r_new.confidence = $confidence,
            r_new.valid_from = date($valid_from),
            r_new.effective_visibility_tier = $effective_visibility_tier,
            r_new.owner_org_codes = $owner_org_codes,
            r_new.effective_acl_roles = $effective_acl_roles,
            r_new.ver_tli = $ver_tli,
            r_new.ver_lsn = $ver_lsn,
            r_new.ver_seq = $ver_seq,
            r_new.lsn_hex = $lsn_hex,
            r_new.bucket_id = $bucket_id
        RETURN r_new.fact_id AS updated_fid
        """
        async with self._driver.session(database=self._database) as session:
            res = await session.run(
                cypher,
                zero_lsn=ZERO_LSN_HEX,
                subj_entity_id=payload["subj_entity_id"],
                obj_entity_id=payload["obj_entity_id"],
                fact_id=fact_id,
                lsn_hex=lsn_hex,
                force_overwrite=force_overwrite,
                rel_sub_type=payload.get("rel_sub_type", ""),
                external_biz_key=payload.get("external_biz_key", ""),
                rel_props_json=json.dumps(payload.get("rel_props") or {}, ensure_ascii=False),
                authority_rank=int(payload.get("authority_rank", 50)),
                confidence=float(payload.get("confidence", 1.0)),
                valid_from=str(payload["valid_from"]),
                effective_visibility_tier=payload["effective_visibility_tier"],
                owner_org_codes=list(payload.get("owner_org_codes") or []),
                effective_acl_roles=list(payload.get("effective_acl_roles") or []),
                ver_tli=comp.ver_tli,
                ver_lsn=comp.pg_lsn,
                ver_seq=comp.ver_seq,
                bucket_id=bucket_id,
            )
            rec = await res.single()
            return rec is not None

    async def apply_fact_archive(
        self, payload: dict[str, Any], lsn_hex: str, force_overwrite: bool = False
    ) -> bool:
        comp = decode_lsn_hex(lsn_hex)
        fact_id = payload["fact_id"]
        bucket_id = payload.get("bucket_id", compute_bucket_id(fact_id))

        # Wildcard / phantom active edge cleanup when primary record does not exist (MOD-2C repair)
        if payload.get("rel_type") == "*" or "subj_entity_id" not in payload:
            rel_union = self._active_rel_union_pattern()
            purge_cypher = f"""
            OPTIONAL MATCH ()-[r_act:{rel_union} {{fact_id: $fact_id}}]->()
            OPTIONAL MATCH ()-[r_hist:HIST_REL {{fact_id: $fact_id}}]->()
            WITH r_act, r_hist,
                 CASE
                   WHEN r_act IS NOT NULL AND r_hist IS NOT NULL THEN
                     CASE WHEN r_act.lsn_hex >= r_hist.lsn_hex THEN r_act.lsn_hex ELSE r_hist.lsn_hex END
                   WHEN r_act IS NOT NULL THEN r_act.lsn_hex
                   WHEN r_hist IS NOT NULL THEN r_hist.lsn_hex
                   ELSE $zero_lsn
                 END AS max_stored_lsn
            WHERE (r_act IS NOT NULL OR r_hist IS NOT NULL)
              AND ($lsn_hex > max_stored_lsn OR ($force_overwrite = true AND $lsn_hex = max_stored_lsn))
            FOREACH (_ IN CASE WHEN r_act IS NOT NULL THEN [1] ELSE [] END | DELETE r_act)
            FOREACH (_ IN CASE WHEN r_hist IS NOT NULL THEN [1] ELSE [] END |
              SET r_hist.is_masked = true, r_hist.lsn_hex = $lsn_hex
            )
            RETURN $fact_id AS purged_fid
            """
            async with self._driver.session(database=self._database) as session:
                res = await session.run(
                    purge_cypher,
                    zero_lsn=ZERO_LSN_HEX,
                    fact_id=fact_id,
                    lsn_hex=lsn_hex,
                    force_overwrite=force_overwrite,
                )
                rec = await res.single()
                return rec is not None

        rel_type = _validate_rel_types([payload["rel_type"]], self._known_rel_types)[0]
        self._known_rel_types.add(rel_type)
        cypher = f"""
        MERGE (subj:Entity {{entity_id: $subj_entity_id}})
          ON CREATE SET subj.lsn_hex = $zero_lsn, subj.entity_status = 'PROVISIONAL'
        MERGE (obj:Entity {{entity_id: $obj_entity_id}})
          ON CREATE SET obj.lsn_hex = $zero_lsn, obj.entity_status = 'PROVISIONAL'
        WITH subj, obj
        OPTIONAL MATCH ()-[r_act:{rel_type} {{fact_id: $fact_id}}]->()
        OPTIONAL MATCH (sh)-[r_hist:HIST_REL {{fact_id: $fact_id}}]->(oh)
        WITH subj, obj, r_act, r_hist, sh, oh,
             CASE
               WHEN r_act IS NOT NULL AND r_hist IS NOT NULL THEN
                 CASE WHEN r_act.lsn_hex >= r_hist.lsn_hex THEN r_act.lsn_hex ELSE r_hist.lsn_hex END
               WHEN r_act IS NOT NULL THEN r_act.lsn_hex
               WHEN r_hist IS NOT NULL THEN r_hist.lsn_hex
               ELSE $zero_lsn
             END AS max_stored_lsn
        WHERE $lsn_hex > max_stored_lsn OR ($force_overwrite = true AND $lsn_hex = max_stored_lsn)
        FOREACH (_ IN CASE WHEN r_act IS NOT NULL THEN [1] ELSE [] END | DELETE r_act)
        FOREACH (_ IN CASE WHEN r_hist IS NOT NULL AND (sh.entity_id <> $subj_entity_id OR oh.entity_id <> $obj_entity_id) THEN [1] ELSE [] END | DELETE r_hist)
        MERGE (subj)-[h:HIST_REL {{fact_id: $fact_id}}]->(obj)
        SET h.orig_rel_type = $rel_type,
            h.rel_sub_type = $rel_sub_type,
            h.external_biz_key = $external_biz_key,
            h.rel_props_json = $rel_props_json,
            h.authority_rank = $authority_rank,
            h.confidence = $confidence,
            h.valid_from = date($valid_from),
            h.valid_to = CASE WHEN $valid_to IS NULL THEN NULL ELSE date($valid_to) END,
            h.is_masked = $is_masked,
            h.closed_at_lsn = $lsn_hex,
            h.effective_visibility_tier = $effective_visibility_tier,
            h.owner_org_codes = $owner_org_codes,
            h.effective_acl_roles = $effective_acl_roles,
            h.ver_tli = $ver_tli,
            h.ver_lsn = $ver_lsn,
            h.ver_seq = $ver_seq,
            h.lsn_hex = $lsn_hex,
            h.bucket_id = $bucket_id
        RETURN h.fact_id AS archived_fid
        """
        async with self._driver.session(database=self._database) as session:
            res = await session.run(
                cypher,
                zero_lsn=ZERO_LSN_HEX,
                subj_entity_id=payload["subj_entity_id"],
                obj_entity_id=payload["obj_entity_id"],
                fact_id=fact_id,
                rel_type=rel_type,
                lsn_hex=lsn_hex,
                force_overwrite=force_overwrite,
                rel_sub_type=payload.get("rel_sub_type", ""),
                external_biz_key=payload.get("external_biz_key", ""),
                rel_props_json=json.dumps(payload.get("rel_props") or {}, ensure_ascii=False),
                authority_rank=int(payload.get("authority_rank", 50)),
                confidence=float(payload.get("confidence", 1.0)),
                valid_from=str(payload["valid_from"]),
                valid_to=str(payload["valid_to"]) if payload.get("valid_to") else None,
                is_masked=bool(payload.get("is_masked", False)),
                effective_visibility_tier=payload["effective_visibility_tier"],
                owner_org_codes=list(payload.get("owner_org_codes") or []),
                effective_acl_roles=list(payload.get("effective_acl_roles") or []),
                ver_tli=comp.ver_tli,
                ver_lsn=comp.pg_lsn,
                ver_seq=comp.ver_seq,
                bucket_id=bucket_id,
            )
            rec = await res.single()
            return rec is not None

    async def get_active_degrees(self, entity_ids: list[str]) -> dict[str, int]:
        if not entity_ids:
            return {}
        rel_union = self._active_rel_union_pattern()
        cypher = f"""
        UNWIND $seed_ids AS sid
        OPTIONAL MATCH (n:Entity {{entity_id: sid}})
        RETURN sid AS entity_id,
               CASE WHEN n IS NULL THEN 0
                    ELSE COUNT {{ (n)-[:{rel_union}]-() }}
               END AS active_degree
        """
        async with self._driver.session(database=self._database) as session:
            res = await session.run(cypher, seed_ids=entity_ids)
            rows = await res.data()
        return {r["entity_id"]: int(r["active_degree"]) for r in rows}

    @staticmethod
    def _row_to_edge_view(row: dict[str, Any], is_hist: bool = False) -> GraphEdgeView:
        vf = row["valid_from"]
        vt = row.get("valid_to")
        return GraphEdgeView(
            fact_id=row["fact_id"],
            subj_entity_id=row["subj_id"],
            obj_entity_id=row["obj_id"],
            rel_type=row["rel_type"],
            rel_sub_type=row.get("rel_sub_type") or "",
            external_biz_key=row.get("external_biz_key") or "",
            rel_props=json.loads(row.get("rel_props_json") or "{}"),
            authority_rank=int(row.get("authority_rank", 50)),
            confidence=float(row.get("confidence", 1.0)),
            valid_from=vf if isinstance(vf, date) else date.fromisoformat(str(vf)),
            valid_to=(vt if isinstance(vt, date) else date.fromisoformat(str(vt))) if vt else None,
            is_masked=bool(row.get("is_masked", False)),
            effective_visibility_tier=row["effective_visibility_tier"],
            owner_org_codes=list(row.get("owner_org_codes") or []),
            effective_acl_roles=list(row.get("effective_acl_roles") or []),
            lsn_hex=row["lsn_hex"],
            bucket_id=int(row.get("bucket_id", 0)),
            is_historical=is_hist,
        )

    async def traverse_active_subgraph(
        self,
        start_entity_ids: list[str],
        max_hops: int,
        rel_types: list[str] | None,
        direction: str,
        predicate: SecurityFilterPredicate,
        supernode_degree_threshold: int = 2000,
        max_edges: int = 300,
    ) -> tuple[list[GraphEdgeView], set[str]]:
        rels = _validate_rel_types(rel_types, self._known_rel_types)
        rel_pat = "|".join(rels)
        frontier = set(start_entity_ids)
        visited = set(start_entity_ids)
        edges_by_id: dict[str, GraphEdgeView] = {}
        encountered_hubs: set[str] = set()

        for _hop in range(max_hops):
            if not frontier or len(edges_by_id) >= max_edges:
                break
            degrees = await self.get_active_degrees(list(frontier))
            normal_frontier = []
            for nid in frontier:
                if degrees.get(nid, 0) >= supernode_degree_threshold:
                    encountered_hubs.add(nid)
                else:
                    normal_frontier.append(nid)
            if not normal_frontier:
                break

            if direction == "OUTBOUND":
                match_clause = f"MATCH (a:Entity)-[r:{rel_pat}]->(b:Entity) WHERE a.entity_id IN $fids"
            elif direction == "INBOUND":
                match_clause = f"MATCH (a:Entity)<-[r:{rel_pat}]-(b:Entity) WHERE a.entity_id IN $fids"
            else:
                match_clause = f"MATCH (a:Entity)-[r:{rel_pat}]-(b:Entity) WHERE a.entity_id IN $fids"

            cypher = f"""
            {match_clause}
              AND (r.effective_visibility_tier IN ['PUBLIC_FULL', 'CROSS_ORG_CLUE']
                   OR (r.effective_visibility_tier = 'STRICT_ISOLATED'
                       AND $caller_org IN r.owner_org_codes
                       AND any(x IN $caller_roles WHERE x IN r.effective_acl_roles)))
            RETURN startNode(r).entity_id AS subj_id,
                   endNode(r).entity_id AS obj_id,
                   type(r) AS rel_type,
                   r.fact_id AS fact_id,
                   r.rel_sub_type AS rel_sub_type,
                   r.external_biz_key AS external_biz_key,
                   r.rel_props_json AS rel_props_json,
                   r.authority_rank AS authority_rank,
                   r.confidence AS confidence,
                   toString(r.valid_from) AS valid_from,
                   r.effective_visibility_tier AS effective_visibility_tier,
                   r.owner_org_codes AS owner_org_codes,
                   r.effective_acl_roles AS effective_acl_roles,
                   r.lsn_hex AS lsn_hex,
                   r.bucket_id AS bucket_id,
                   b.entity_id AS next_id
            ORDER BY r.authority_rank DESC, r.confidence DESC
            LIMIT $lim
            """
            async with self._driver.session(database=self._database) as session:
                res = await session.run(
                    cypher,
                    fids=normal_frontier,
                    caller_org=predicate.caller_org,
                    caller_roles=list(predicate.caller_roles),
                    lim=max_edges,
                )
                rows = await res.data()

            next_frontier: set[str] = set()
            for row in rows:
                ev = self._row_to_edge_view(row)
                edges_by_id.setdefault(ev.fact_id, ev)
                nid = row["next_id"]
                if nid not in visited:
                    visited.add(nid)
                    next_frontier.add(nid)

            if next_frontier and (_hop + 1 < max_hops):
                ndegs = await self.get_active_degrees(list(next_frontier))
                frontier = set()
                for nid in next_frontier:
                    if ndegs.get(nid, 0) >= supernode_degree_threshold:
                        encountered_hubs.add(nid)
                    else:
                        frontier.add(nid)
            else:
                frontier = set()

        sorted_edges = sorted(
            edges_by_id.values(),
            key=lambda e: (e.authority_rank, e.confidence),
            reverse=True,
        )[:max_edges]
        return sorted_edges, encountered_hubs

    async def reverse_intersect_supernodes(
        self,
        peer_entity_ids: list[str],
        hub_entity_ids: list[str],
        rel_types: list[str] | None,
        predicate: SecurityFilterPredicate,
        supernode_degree_threshold: int = 2000,
        max_hops: int = 2,
    ) -> tuple[list[GraphEdgeView], set[str]]:
        if not peer_entity_ids or not hub_entity_ids:
            return [], set()
        rels = _validate_rel_types(rel_types, self._known_rel_types)
        rel_pat = "|".join(rels)
        two_hop_union = ""
        rel_union = self._active_rel_union_pattern()
        if max_hops >= 2:
            two_hop_union = f"""
          UNION ALL
          MATCH (peer:Entity)-[ra:{rel_pat}]-(mid:Entity)-[rb:{rel_pat}]-(hub:Entity)
          WHERE peer.entity_id IN $peer_ids
            AND hub.entity_id IN $hub_ids
            AND mid.entity_id <> peer.entity_id
            AND mid.entity_id <> hub.entity_id
            AND COUNT {{ (mid)-[:{rel_union}]-() }} < $deg_cap
            AND (ra.effective_visibility_tier IN ['PUBLIC_FULL', 'CROSS_ORG_CLUE']
                 OR (ra.effective_visibility_tier = 'STRICT_ISOLATED'
                     AND $caller_org IN ra.owner_org_codes
                     AND any(x IN $caller_roles WHERE x IN ra.effective_acl_roles)))
            AND (rb.effective_visibility_tier IN ['PUBLIC_FULL', 'CROSS_ORG_CLUE']
                 OR (rb.effective_visibility_tier = 'STRICT_ISOLATED'
                     AND $caller_org IN rb.owner_org_codes
                     AND any(x IN $caller_roles WHERE x IN rb.effective_acl_roles)))
          RETURN [ra, rb] AS rel_list, mid.entity_id AS mid_id
          LIMIT 200
            """
        cypher = f"""
        CALL {{
          MATCH (peer:Entity)-[r1:{rel_pat}]-(hub:Entity)
          WHERE peer.entity_id IN $peer_ids
            AND hub.entity_id IN $hub_ids
            AND (r1.effective_visibility_tier IN ['PUBLIC_FULL', 'CROSS_ORG_CLUE']
                 OR (r1.effective_visibility_tier = 'STRICT_ISOLATED'
                     AND $caller_org IN r1.owner_org_codes
                     AND any(x IN $caller_roles WHERE x IN r1.effective_acl_roles)))
          RETURN [r1] AS rel_list, null AS mid_id
          LIMIT 100
          {two_hop_union}
        }}
        UNWIND rel_list AS r
        RETURN DISTINCT startNode(r).entity_id AS subj_id,
               endNode(r).entity_id AS obj_id,
               type(r) AS rel_type,
               r.fact_id AS fact_id,
               r.rel_sub_type AS rel_sub_type,
               r.external_biz_key AS external_biz_key,
               r.rel_props_json AS rel_props_json,
               r.authority_rank AS authority_rank,
               r.confidence AS confidence,
               toString(r.valid_from) AS valid_from,
               r.effective_visibility_tier AS effective_visibility_tier,
               r.owner_org_codes AS owner_org_codes,
               r.effective_acl_roles AS effective_acl_roles,
               r.lsn_hex AS lsn_hex,
               r.bucket_id AS bucket_id,
               mid_id
        """
        async with self._driver.session(database=self._database) as session:
            res = await session.run(
                cypher,
                peer_ids=peer_entity_ids[:50],
                hub_ids=hub_entity_ids,
                caller_org=predicate.caller_org,
                caller_roles=list(predicate.caller_roles),
                deg_cap=supernode_degree_threshold,
            )
            rows = await res.data()

        edges: dict[str, GraphEdgeView] = {}
        bridge_fids: set[str] = set()
        for row in rows:
            ev = self._row_to_edge_view(row)
            edges[ev.fact_id] = ev
            if row.get("mid_id"):
                bridge_fids.add(ev.fact_id)
        return list(edges.values()), bridge_fids

    async def sample_supernode_top_edges(
        self,
        hub_entity_id: str,
        rel_types: list[str] | None,
        predicate: SecurityFilterPredicate,
        limit: int = 50,
    ) -> list[GraphEdgeView]:
        rels = _validate_rel_types(rel_types, self._known_rel_types)
        rel_pat = "|".join(rels)
        cypher = f"""
        MATCH (hub:Entity {{entity_id: $hub_id}})-[r:{rel_pat}]-(other:Entity)
        WHERE r.effective_visibility_tier IN ['PUBLIC_FULL', 'CROSS_ORG_CLUE']
           OR (r.effective_visibility_tier = 'STRICT_ISOLATED'
               AND $caller_org IN r.owner_org_codes
               AND any(x IN $caller_roles WHERE x IN r.effective_acl_roles))
        RETURN startNode(r).entity_id AS subj_id,
               endNode(r).entity_id AS obj_id,
               type(r) AS rel_type,
               r.fact_id AS fact_id,
               r.rel_sub_type AS rel_sub_type,
               r.external_biz_key AS external_biz_key,
               r.rel_props_json AS rel_props_json,
               r.authority_rank AS authority_rank,
               r.confidence AS confidence,
               toString(r.valid_from) AS valid_from,
               r.effective_visibility_tier AS effective_visibility_tier,
               r.owner_org_codes AS owner_org_codes,
               r.effective_acl_roles AS effective_acl_roles,
               r.lsn_hex AS lsn_hex,
               r.bucket_id AS bucket_id
        ORDER BY r.authority_rank DESC, r.confidence DESC
        LIMIT $lim
        """
        async with self._driver.session(database=self._database) as session:
            res = await session.run(
                cypher,
                hub_id=hub_entity_id,
                caller_org=predicate.caller_org,
                caller_roles=list(predicate.caller_roles),
                lim=limit,
            )
            rows = await res.data()
        return [self._row_to_edge_view(r) for r in rows]

    async def query_historical_coarse_edges(
        self,
        seed_entity_ids: list[str],
        as_of_valid_date: date,
        rel_types: list[str] | None,
        predicate: SecurityFilterPredicate,
    ) -> list[str]:
        rels = _validate_rel_types(rel_types, self._known_rel_types)
        rel_pat = "|".join(rels)
        cypher = f"""
        CALL {{
          MATCH (a:Entity)-[r:{rel_pat}]-(b:Entity)
          WHERE a.entity_id IN $seed_ids
            AND r.valid_from <= date($v_date)
            AND (r.effective_visibility_tier IN ['PUBLIC_FULL', 'CROSS_ORG_CLUE']
                 OR (r.effective_visibility_tier = 'STRICT_ISOLATED'
                     AND $caller_org IN r.owner_org_codes
                     AND any(x IN $caller_roles WHERE x IN r.effective_acl_roles)))
          RETURN r.fact_id AS fid
          UNION
          MATCH (a:Entity)-[h:HIST_REL]-(b:Entity)
          WHERE a.entity_id IN $seed_ids
            AND h.orig_rel_type IN $rel_list
            AND h.valid_from <= date($v_date)
            AND (h.effective_visibility_tier IN ['PUBLIC_FULL', 'CROSS_ORG_CLUE']
                 OR (h.effective_visibility_tier = 'STRICT_ISOLATED'
                     AND $caller_org IN h.owner_org_codes
                     AND any(x IN $caller_roles WHERE x IN h.effective_acl_roles)))
          RETURN h.fact_id AS fid
        }}
        RETURN DISTINCT fid
        """
        async with self._driver.session(database=self._database) as session:
            res = await session.run(
                cypher,
                seed_ids=seed_entity_ids,
                v_date=as_of_valid_date.isoformat(),
                rel_list=rels,
                caller_org=predicate.caller_org,
                caller_roles=list(predicate.caller_roles),
            )
            rows = await res.data()
        return [r["fid"] for r in rows]

    async def scan_active_edge_bucket_fingerprints(
        self, bucket_id: int, safe_lsn_hex: str
    ) -> dict[str, tuple[str, str]]:
        rel_union = self._active_rel_union_pattern()
        cypher = f"""
        MATCH (s:Entity)-[r:{rel_union}]->(o:Entity)
        WHERE r.bucket_id = $bucket_id AND r.lsn_hex <= $safe_lsn
        RETURN r.fact_id AS fact_id,
               s.entity_id AS subj_id,
               type(r) AS rel_type,
               o.entity_id AS obj_id,
               r.effective_visibility_tier AS vis_tier,
               r.lsn_hex AS lsn_hex
        """
        async with self._driver.session(database=self._database) as session:
            res = await session.run(cypher, bucket_id=bucket_id, safe_lsn=safe_lsn_hex)
            rows = await res.data()
        out: dict[str, tuple[str, str]] = {}
        for r in rows:
            fp = f"{r['fact_id']}|{r['subj_id']}|{r['rel_type']}|{r['obj_id']}|{r['vis_tier']}|{r['lsn_hex']}"
            out[r["fact_id"]] = (hashlib.md5(fp.encode("utf-8")).hexdigest(), r["lsn_hex"])
        return out
