"""Direct primary-DB two-level entity disambiguator (SPEC-004 §3.6)."""

from __future__ import annotations

import secrets
import unicodedata
from datetime import UTC, datetime
from typing import Any

from kanonrag.core.codecs.crypto import compute_cert_no_hmac, encrypt_cert_no, mask_cert_no
from kanonrag.core.codecs.ids import (
    INTERNAL_ENTITY_ALIAS_PREFIXES,
    extract_entity_owner_orgs,
    extract_marker_fact_ids,
    extract_policy_doc_ids,
    has_internal_alias_prefix,
    has_unindexed_policy_lineage,
    is_own_ext_or_prov_doc_id,
    make_entity_id,
    make_entity_owner_org_marker,
    normalize_policy_doc_id_aliases,
    parse_unindexed_policy_marker_specs,
    uuid7_hex,
)
from kanonrag.core.config.settings import KanonSettings
from kanonrag.core.domain.enums import DocCategory, EntityStatus, EntityType, VisibilityTier
from kanonrag.core.domain.models import DocumentRecord, EntityRecord
from kanonrag.ingestion.mod_1a_tx_writer.bitemporal import (
    CandidateFactInput,
    derive_marker_spec_visibility,
    does_org_own_fact_ro,
    expand_marker_specs_for_entity,
    filter_facts_for_entity_owners,
    intersect_document_visibility,
    is_marker_spec_allowed_for_org,
    is_provisional_entity_allowed_for_org_ro,
    load_policy_entity_facts_with_markers_ro,
    resolve_primary_owner_orgs_for_entity,
)
from kanonrag.ingestion.mod_1b_doc_pipeline.chunker import safe_parse_valid_from
from kanonrag.storage.ports.interfaces import RelationalStorePort


def normalize_entity_name(name: str) -> str:
    s = unicodedata.normalize("NFKC", name).strip()
    return s.replace("（", "(").replace("）", ")")


def _can_doc_reference_target(src_doc: DocumentRecord, tgt_doc: DocumentRecord) -> bool:
    """Prevent cross-org documents from binding another org's STRICT_ISOLATED / non-public policy (#3)."""
    if tgt_doc.org_code == src_doc.org_code:
        return True
    return tgt_doc.visibility_tier == VisibilityTier.PUBLIC_FULL.value


async def _is_policy_entity_allowed(
    relational: RelationalStorePort,
    ent: EntityRecord,
    src_doc: DocumentRecord,
    *,
    for_doc_ownership: bool = False,
    _visited: set[str] | None = None,
) -> bool:
    if ent.entity_type not in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value):
        return False
    seen = set(_visited or ())
    if ent.entity_id in seen:
        return False
    seen.add(ent.entity_id)
    eff_org = src_doc.org_code
    doc_ids = extract_policy_doc_ids(ent.normalized_aliases)
    dmap = await relational.get_documents_map(doc_ids, use_primary=True) if doc_ids else {}
    cached_facts: list[Any] | None = None
    if not dmap and not doc_ids:
        # Check if entity_id deterministically matches an indexed/queued PolicyDoc in kb_documents
        raw_matches = await relational.find_documents_by_no_or_title_ro(
            ent.canonical_name, use_primary=True
        )
        for cand_d in raw_matches:
            if make_entity_id(EntityType.POLICY_DOC.value, doc_id=cand_d.doc_id) == ent.entity_id:
                if cached_facts is None:
                    cached_facts = await load_policy_entity_facts_with_markers_ro(
                        relational, ent, use_primary=True
                    )
                cand_org = cand_d.org_code
                ent_owners = extract_entity_owner_orgs(ent.normalized_aliases)
                cand_ok = not ent_owners or (
                    cand_org in ent_owners and all(o == cand_org for o in ent_owners)
                )
                if cand_ok:
                    cand_ms = parse_unindexed_policy_marker_specs(ent.normalized_aliases)
                    if cand_ms:
                        eff_cand_ms = expand_marker_specs_for_entity(
                            cand_ms,
                            cached_facts,
                            ent.entity_id,
                            owner_orgs=ent_owners or [cand_org],
                        )
                        if any(
                            not is_marker_spec_allowed_for_org(ms, cached_facts, cand_org)
                            for ms in eff_cand_ms
                        ):
                            cand_ok = False
                if cand_ok and not ent_owners:
                    unm_cf = [f for f in cached_facts if not f.is_masked]
                    pool_cf = [f for f in unm_cf if f.valid_to is None] or unm_cf
                    if pool_cf:
                        cand_ok = all(
                            f.effective_visibility_tier == VisibilityTier.PUBLIC_FULL.value
                            or cand_org in f.owner_org_codes
                            for f in pool_cf
                        )
                    elif cached_facts:
                        cand_ok = all(cand_org in f.owner_org_codes for f in cached_facts)
                if cand_ok:
                    dmap[cand_d.doc_id] = cand_d
                    doc_ids.append(cand_d.doc_id)

    for ref_doc in dmap.values():
        if for_doc_ownership:
            if ref_doc.org_code != src_doc.org_code:
                return False
        elif not _can_doc_reference_target(src_doc, ref_doc):
            return False

    stub_owners = extract_entity_owner_orgs(ent.normalized_aliases)
    if for_doc_ownership and stub_owners and (
        eff_org not in stub_owners or any(o != eff_org for o in stub_owners)
    ):
        return False
    for ref_doc_id in doc_ids:
        if ref_doc_id.startswith(("ext_", "prov_")):
            if stub_owners:
                if eff_org not in stub_owners:
                    return False
            elif not is_own_ext_or_prov_doc_id(ref_doc_id, eff_org):
                return False

    unindexed_ext_prov_ids = [
        did for did in doc_ids if did.startswith(("ext_", "prov_")) and did not in dmap
    ]
    has_own_primary_pol = (
        (bool(dmap) and all(d.org_code == eff_org for d in dmap.values()))
        or (
            bool(stub_owners)
            and eff_org in stub_owners
            and not any(o != eff_org for o in stub_owners)
        )
        or (
            not dmap
            and not stub_owners
            and bool(unindexed_ext_prov_ids)
            and all(
                is_own_ext_or_prov_doc_id(did, eff_org)
                for did in unindexed_ext_prov_ids
            )
        )
    )

    marker_specs = parse_unindexed_policy_marker_specs(ent.normalized_aliases)
    if marker_specs:
        all_facts = (
            cached_facts
            if cached_facts is not None
            else await load_policy_entity_facts_with_markers_ro(
                relational, ent, use_primary=True
            )
        )
        cached_facts = all_facts
        primary_owners_m, _ = resolve_primary_owner_orgs_for_entity(ent, dmap, all_facts)
        claimed_m = set(extract_marker_fact_ids(ent.normalized_aliases))
        eval_facts_m = (
            all_facts
            if for_doc_ownership
            else filter_facts_for_entity_owners(
                all_facts, primary_owners_m, claimed_marker_fids=claimed_m
            )
        )
        eff_specs = expand_marker_specs_for_entity(
            marker_specs, eval_facts_m, ent.entity_id, owner_orgs=primary_owners_m
        )
        for ms in eff_specs:
            if not is_marker_spec_allowed_for_org(ms, eval_facts_m, eff_org):
                return False
            if for_doc_ownership:
                ms_tier, ms_orgs, _ = derive_marker_spec_visibility(ms, eval_facts_m)
                ms_is_pub = ms_tier == VisibilityTier.PUBLIC_FULL.value and (
                    ms[1] is None or ms[1][0] == VisibilityTier.PUBLIC_FULL.value
                )
                if not ms_is_pub:
                    if any(o != eff_org for o in ms_orgs) or (
                        ms[1] is not None and any(o != eff_org for o in ms[1][1])
                    ):
                        return False
                elif not has_own_primary_pol:
                    if ms[1] is not None and any(o != eff_org for o in ms[1][1]):
                        return False
                    if not (
                        bool(all_facts)
                        and all(
                            [
                                eff_org in f.owner_org_codes
                                or await does_org_own_fact_ro(
                                    relational, f, eff_org, use_primary=True
                                )
                                for f in all_facts
                            ]
                        )
                    ):
                        return False
                elif (
                    ms[0] == ent.entity_id
                    and ms[1] is not None
                    and any(o != eff_org for o in ms[1][1])
                ):
                    return False
        if for_doc_ownership and not has_own_primary_pol:
            for f in all_facts:
                if (
                    f.effective_visibility_tier != VisibilityTier.PUBLIC_FULL.value
                    or (f.base_visibility_tier not in (None, VisibilityTier.PUBLIC_FULL.value))
                    or (
                        f.is_masked
                        and bool((f.chunk_evidence_map or {}).get("__gov_masked__"))
                    )
                ) and not (
                    eff_org in f.owner_org_codes
                    or await does_org_own_fact_ro(relational, f, eff_org, use_primary=True)
                ):
                    return False

    if ent.entity_status == EntityStatus.MERGED.value:
        own_facts = await relational.list_facts_for_entities_ro(
            [ent.entity_id], use_primary=True
        )
        if (
            own_facts
            and not has_own_primary_pol
            and not all(
                [
                    eff_org in f.owner_org_codes
                    or await does_org_own_fact_ro(relational, f, eff_org, use_primary=True)
                    for f in own_facts
                ]
            )
        ):
            return False
        if not own_facts and stub_owners and eff_org not in stub_owners:
            find_mrg_ro_fn = getattr(
                relational, "find_latest_merge_for_source_ro", None
            )
            latest_mrg_ro = None
            if callable(find_mrg_ro_fn):
                try:
                    latest_mrg_ro = await find_mrg_ro_fn(
                        ent.entity_id, use_primary=True
                    )
                except TypeError:
                    latest_mrg_ro = await find_mrg_ro_fn(ent.entity_id)
            else:
                lineages = getattr(relational, "lineages", None) or getattr(
                    relational, "merge_lineages", None
                )
                if isinstance(lineages, dict):
                    split_parents = {
                        r.parent_merge_id
                        for r in lineages.values()
                        if r.action_type == "SPLIT"
                    }
                    cand_mrgs = [
                        rec
                        for rec in lineages.values()
                        if rec.action_type == "MERGE"
                        and rec.source_entity_id == ent.entity_id
                        and rec.lineage_id not in split_parents
                    ]
                    latest_mrg_ro = (
                        max(cand_mrgs, key=lambda r: r.lineage_id)
                        if cand_mrgs
                        else None
                    )
            mig_fids_ro = (
                [
                    tok.split(":", 1)[1]
                    for tok in latest_mrg_ro.affected_fact_ids
                    if tok.startswith(
                        ("SUBJ:", "OBJ:", "SWAP_SUBJ:", "SWAP_OBJ:", "SELF_MASKED:")
                    )
                ]
                if latest_mrg_ro is not None
                else []
            )
            fetched_mfs = (
                await relational.get_facts_by_ids(mig_fids_ro, use_primary=True)
                if mig_fids_ro
                else {}
            )
            if not any(
                (
                    not mf.is_masked
                    or (
                        bool((mf.chunk_evidence_map or {}).get("__merge_self_masked__"))
                        and not bool((mf.chunk_evidence_map or {}).get("__gov_masked__"))
                    )
                )
                and mf.effective_visibility_tier == VisibilityTier.PUBLIC_FULL.value
                for mf in fetched_mfs.values()
            ):
                return False
        next_eid = ent.merged_into_id
        if not next_eid or next_eid == ent.entity_id:
            return False
        next_map = await relational.get_entities_by_ids([next_eid], use_primary=True)
        next_ent = next_map.get(next_eid)
        if next_ent is None:
            return False
        return await _is_policy_entity_allowed(
            relational,
            next_ent,
            src_doc,
            for_doc_ownership=for_doc_ownership,
            _visited=seen,
        )

    if not marker_specs and has_unindexed_policy_lineage(
        ent.entity_type, ent.normalized_aliases, dmap
    ):
        if has_own_primary_pol:
            return True
        all_facts = (
            cached_facts
            if cached_facts is not None
            else await load_policy_entity_facts_with_markers_ro(
                relational, ent, use_primary=True
            )
        )
        if for_doc_ownership:
            return bool(all_facts) and all(
                [
                    eff_org in f.owner_org_codes
                    or await does_org_own_fact_ro(relational, f, eff_org, use_primary=True)
                    for f in all_facts
                ]
            )
        primary_owners_u, _ = resolve_primary_owner_orgs_for_entity(ent, dmap, all_facts)
        own_facts_u = filter_facts_for_entity_owners(all_facts, primary_owners_u)
        unmasked = [f for f in own_facts_u if not f.is_masked]
        pool = [f for f in unmasked if f.valid_to is None] or unmasked
        if not pool:
            if own_facts_u and all(
                [
                    eff_org in f.owner_org_codes
                    or await does_org_own_fact_ro(relational, f, eff_org, use_primary=True)
                    for f in own_facts_u
                ]
            ):
                return True
            if stub_owners:
                return eff_org in stub_owners
            return (
                bool(doc_ids)
                and all(
                    did in dmap or is_own_ext_or_prov_doc_id(did, eff_org)
                    for did in doc_ids
                )
            )
        is_mixed_dids = bool(dmap) or len(doc_ids) > 1
        if is_mixed_dids:
            return all(
                f.effective_visibility_tier == VisibilityTier.PUBLIC_FULL.value
                or eff_org in f.owner_org_codes
                for f in pool
            )
        return any(
            f.effective_visibility_tier == VisibilityTier.PUBLIC_FULL.value for f in pool
        ) or all(eff_org in f.owner_org_codes for f in pool)

    return True


async def disambiguate_document_candidates(
    doc: DocumentRecord,
    verified_extractions: list[dict[str, Any]],
    doc_entities: list[EntityRecord],
    raw_ref_candidates: list[dict[str, Any]],
    relational: RelationalStorePort,
    settings: KanonSettings,
) -> tuple[list[EntityRecord], list[CandidateFactInput]]:
    """Disambiguate mentions directly against primary relational tables (`kb_entities` & `kb_canonical_facts`)."""
    now = datetime.now(UTC)
    entities_by_id: dict[str, EntityRecord] = {}
    doc_ent_remap: dict[str, str] = {}
    effective_doc_entities: list[EntityRecord] = []
    if doc_entities:
        raw_de_map = await relational.get_entities_by_ids(
            [de.entity_id for de in doc_entities], use_primary=True
        )
        for de in doc_entities:
            de.normalized_aliases = normalize_policy_doc_id_aliases(de.normalized_aliases)
            raw_de = raw_de_map.get(de.entity_id)
            if raw_de is not None:
                canon_de, _ = await relational.resolve_entity_chain(
                    de.entity_id, use_primary=True
                )
                disallowed_de = (
                    raw_de.entity_type != de.entity_type
                    or (canon_de is not None and canon_de.entity_type != de.entity_type)
                    or not await _is_policy_entity_allowed(
                        relational, raw_de, doc, for_doc_ownership=True
                    )
                    or (
                        canon_de is not None
                        and not await _is_policy_entity_allowed(
                            relational, canon_de, doc, for_doc_ownership=True
                        )
                    )
                )
                if disallowed_de:
                    cls_spath = (
                        next(
                            (
                                a.split(":", 2)[2]
                                for a in de.normalized_aliases
                                if a.startswith(f"CLAUSE:{doc.doc_id}:")
                                and len(a.split(":", 2)) == 3
                            ),
                            (
                                de.canonical_name[len(doc.doc_title) :].strip()
                                if (
                                    doc.doc_title
                                    and de.canonical_name.startswith(doc.doc_title)
                                )
                                else de.canonical_name
                            ),
                        )
                        or de.canonical_name
                    )
                    find_pol_ro = getattr(
                        relational, "find_policy_entities_by_doc_id_ro", None
                    )
                    reused_iso: EntityRecord | None = None
                    if callable(find_pol_ro):
                        for cand_ep in await find_pol_ro(doc.doc_id, use_primary=True):
                            if (
                                cand_ep.entity_id == de.entity_id
                                or cand_ep.entity_type != de.entity_type
                            ):
                                continue
                            if de.entity_type == EntityType.CLAUSE.value and not (
                                f"CLAUSE:{doc.doc_id}:{cls_spath}"
                                in cand_ep.normalized_aliases
                                or any(
                                    a.startswith("CHUNK_ID:")
                                    and a in cand_ep.normalized_aliases
                                    for a in de.normalized_aliases
                                )
                                or cand_ep.canonical_name == de.canonical_name
                            ):
                                continue
                            canon_ep, _ = await relational.resolve_entity_chain(
                                cand_ep.entity_id, use_primary=True
                            )
                            if (
                                canon_ep is not None
                                and canon_ep.entity_type == de.entity_type
                                and await _is_policy_entity_allowed(
                                    relational, cand_ep, doc, for_doc_ownership=True
                                )
                                and await _is_policy_entity_allowed(
                                    relational, canon_ep, doc, for_doc_ownership=True
                                )
                            ):
                                reused_iso = canon_ep
                                break
                    if de.entity_type == EntityType.CLAUSE.value:
                        iso_al = normalize_policy_doc_id_aliases(
                            [
                                f"DOC_ID:{doc.doc_id}",
                                f"CLAUSE:{doc.doc_id}:{cls_spath}",
                                make_entity_owner_org_marker(doc.org_code),
                                *(
                                    a
                                    for a in de.normalized_aliases
                                    if a.startswith("CHUNK_ID:")
                                ),
                            ]
                        )
                    else:
                        iso_al = [
                            f"DOC_ID:{doc.doc_id}",
                            make_entity_owner_org_marker(doc.org_code),
                            *(
                                [doc.doc_no]
                                if (doc.doc_no and not has_internal_alias_prefix(doc.doc_no))
                                else []
                            ),
                        ]
                    if reused_iso is not None:
                        iso_eid = reused_iso.entity_id
                        merged_iso_al = list(reused_iso.normalized_aliases)
                        for al_item in iso_al:
                            if al_item not in merged_iso_al:
                                merged_iso_al.append(al_item)
                        iso_de = EntityRecord(
                            entity_id=iso_eid,
                            entity_type=de.entity_type,
                            canonical_name=de.canonical_name,
                            normalized_aliases=normalize_policy_doc_id_aliases(merged_iso_al),
                            cert_no_hmac=None,
                            cert_no_cipher=None,
                            cert_no_masked=None,
                            risk_status=reused_iso.risk_status,
                            entity_status=reused_iso.entity_status,
                            merged_into_id=None,
                            ver_tli=reused_iso.ver_tli,
                            ver_lsn=reused_iso.ver_lsn,
                            ver_seq=reused_iso.ver_seq,
                            created_at=reused_iso.created_at,
                            updated_at=now,
                        )
                    else:
                        while True:
                            iso_key = f"ext_{doc.org_code}_{doc.doc_id}_{secrets.token_hex(4)}"
                            if de.entity_type == EntityType.CLAUSE.value:
                                iso_eid = make_entity_id(
                                    EntityType.CLAUSE.value,
                                    doc_id=iso_key,
                                    section_path=cls_spath,
                                )
                            else:
                                iso_eid = make_entity_id(
                                    EntityType.POLICY_DOC.value, doc_id=iso_key
                                )
                            if iso_eid not in entities_by_id and not await relational.get_entities_by_ids(
                                [iso_eid], use_primary=True
                            ):
                                break
                        iso_de = EntityRecord(
                            entity_id=iso_eid,
                            entity_type=de.entity_type,
                            canonical_name=de.canonical_name,
                            normalized_aliases=iso_al,
                            cert_no_hmac=None,
                            cert_no_cipher=None,
                            cert_no_masked=None,
                            risk_status="正常",
                            entity_status=EntityStatus.VERIFIED.value,
                            merged_into_id=None,
                            ver_tli=1,
                            ver_lsn="0/1",
                            ver_seq=1,
                            created_at=now,
                            updated_at=now,
                        )
                    doc_ent_remap[de.entity_id] = iso_eid
                    entities_by_id[iso_eid] = iso_de
                    effective_doc_entities.append(iso_de)
                    continue
                if (
                    raw_de.entity_status == EntityStatus.MERGED.value
                    and canon_de is not None
                    and canon_de.entity_id != de.entity_id
                ):
                    doc_ent_remap[de.entity_id] = canon_de.entity_id
                    tgt_de = entities_by_id.get(canon_de.entity_id, canon_de)
                    merged_al = list(tgt_de.normalized_aliases)
                    tgt_de_has_owner = bool(extract_entity_owner_orgs(merged_al))
                    for al in (
                        *(
                            []
                            if has_internal_alias_prefix(de.canonical_name)
                            else [de.canonical_name]
                        ),
                        *de.normalized_aliases,
                    ):
                        if has_internal_alias_prefix(al):
                            if not al.startswith(INTERNAL_ENTITY_ALIAS_PREFIXES):
                                continue
                            if al.startswith("UNINDEXED_POL:"):
                                continue
                            if al.startswith("OWNER_ORG:") and (
                                tgt_de_has_owner
                                or al != make_entity_owner_org_marker(doc.org_code)
                            ):
                                continue
                        if al and al != tgt_de.canonical_name and al not in merged_al:
                            merged_al.append(al)
                    tgt_de.normalized_aliases = normalize_policy_doc_id_aliases(merged_al)
                    entities_by_id[canon_de.entity_id] = tgt_de
                    effective_doc_entities.append(tgt_de)
                    continue
            entities_by_id[de.entity_id] = de
            effective_doc_entities.append(de)
    doc_entities = effective_doc_entities
    doc_known_orgs: set[str] = set()
    provisional_company_by_name: dict[str, str] = {}
    provisional_person_by_name: dict[str, str] = {}
    provisional_ext_policy_by_key: dict[tuple[str, str], str] = {}
    provisional_ref_policy_by_key: dict[str, str] = {}

    async def _resolve_level1_mention(
        m_name: str, m_type: str, m_cert: str | None
    ) -> str | None:
        norm_name = normalize_entity_name(m_name)
        if m_cert:
            hmac_hex = compute_cert_no_hmac(m_cert, settings.cert_hmac_key)
            found = await relational.find_entity_by_cert_hmac_ro(
                m_type, hmac_hex, use_primary=True
            )
            if found is not None:
                canon_ent, _ = await relational.resolve_entity_chain(
                    found.entity_id, use_primary=True
                )
                if canon_ent is not None and not await is_provisional_entity_allowed_for_org_ro(
                    relational, canon_ent, doc.org_code, use_primary=True
                ):
                    iso_c_eid = make_entity_id(m_type)
                    entities_by_id[iso_c_eid] = EntityRecord(
                        entity_id=iso_c_eid,
                        entity_type=m_type,
                        canonical_name=norm_name,
                        normalized_aliases=[make_entity_owner_org_marker(doc.org_code)],
                        cert_no_hmac=None,
                        cert_no_cipher=None,
                        cert_no_masked=None,
                        risk_status="正常",
                        entity_status=EntityStatus.PROVISIONAL.value,
                        merged_into_id=None,
                        ver_tli=1,
                        ver_lsn="0/1",
                        ver_seq=1,
                        created_at=now,
                        updated_at=now,
                    )
                    return iso_c_eid
                canon_id = canon_ent.entity_id if canon_ent else found.entity_id
                if canon_ent:
                    entities_by_id.setdefault(canon_id, canon_ent)
                    if canon_ent.entity_type == EntityType.COMPANY.value:
                        doc_known_orgs.add(canon_id)
                return canon_id

            in_batch_cert_eid = next(
                (
                    eb.entity_id
                    for eb in entities_by_id.values()
                    if eb.entity_type == m_type and eb.cert_no_hmac == hmac_hex
                ),
                None,
            )
            if in_batch_cert_eid is not None:
                return in_batch_cert_eid
            eid = make_entity_id(m_type, cert_no_hmac=hmac_hex)
            while eid in entities_by_id or await relational.get_entities_by_ids(
                [eid], use_primary=True
            ):
                eid = f"ent_{uuid7_hex()}"
            entities_by_id[eid] = EntityRecord(
                entity_id=eid,
                entity_type=m_type,
                canonical_name=norm_name,
                normalized_aliases=[],
                cert_no_hmac=hmac_hex,
                cert_no_cipher=encrypt_cert_no(
                    m_cert, settings.cert_aes_key, settings.kms_cert_key_version
                ),
                cert_no_masked=mask_cert_no(m_cert),
                risk_status="正常",
                entity_status=EntityStatus.VERIFIED.value,
                merged_into_id=None,
                ver_tli=1,
                ver_lsn="0/1",
                ver_seq=1,
                created_at=now,
                updated_at=now,
            )
            return eid

        if m_type == EntityType.COMPANY.value:
            matches = await relational.find_entities_by_name_or_alias_ro(
                EntityType.COMPANY.value, norm_name, use_primary=True
            )
            verified_matches = [
                m
                for m in matches
                if m.entity_status == EntityStatus.VERIFIED.value
                and await is_provisional_entity_allowed_for_org_ro(
                    relational, m, doc.org_code, use_primary=True
                )
            ]
            if len(verified_matches) == 1:
                hit = verified_matches[0]
                entities_by_id.setdefault(hit.entity_id, hit)
                doc_known_orgs.add(hit.entity_id)
                return hit.entity_id

            if norm_name in provisional_company_by_name:
                return provisional_company_by_name[norm_name]
            eid = make_entity_id(EntityType.COMPANY.value)
            provisional_company_by_name[norm_name] = eid
            entities_by_id[eid] = EntityRecord(
                entity_id=eid,
                entity_type=EntityType.COMPANY.value,
                canonical_name=norm_name,
                normalized_aliases=[make_entity_owner_org_marker(doc.org_code)],
                cert_no_hmac=None,
                cert_no_cipher=None,
                cert_no_masked=None,
                risk_status="正常",
                entity_status=EntityStatus.PROVISIONAL.value,
                merged_into_id=None,
                ver_tli=1,
                ver_lsn="0/1",
                ver_seq=1,
                created_at=now,
                updated_at=now,
            )
            return eid

        if m_type in (EntityType.POLICY_DOC.value, EntityType.CLAUSE.value):
            for de in doc_entities:
                if de.canonical_name == norm_name or norm_name in de.normalized_aliases:
                    return de.entity_id
            matches = await relational.find_entities_by_name_or_alias_ro(
                m_type, norm_name, use_primary=True
            )
            allowed_matches = [
                m
                for m in matches
                if await _is_policy_entity_allowed(relational, m, doc)
            ]
            if len(allowed_matches) == 1:
                entities_by_id.setdefault(allowed_matches[0].entity_id, allowed_matches[0])
                return allowed_matches[0].entity_id
            if (m_type, norm_name) in provisional_ext_policy_by_key:
                return provisional_ext_policy_by_key[(m_type, norm_name)]
            ext_doc_key = f"ext_{doc.org_code}_{norm_name}"
            if m_type == EntityType.CLAUSE.value:
                eid = make_entity_id(
                    EntityType.CLAUSE.value, doc_id=ext_doc_key, section_path=norm_name
                )
                ext_etype = EntityType.CLAUSE.value
            else:
                eid = make_entity_id(EntityType.POLICY_DOC.value, doc_id=ext_doc_key)
                ext_etype = EntityType.POLICY_DOC.value
            raw_ext_map = await relational.get_entities_by_ids([eid], use_primary=True)
            raw_ext = raw_ext_map.get(eid)
            canon_ext, _ = await relational.resolve_entity_chain(eid, use_primary=True)
            if eid in entities_by_id or raw_ext is not None or canon_ext is not None:
                if (
                    eid not in entities_by_id
                    and canon_ext is not None
                    and canon_ext.entity_type == ext_etype
                    and (
                        raw_ext is None
                        or (
                            raw_ext.entity_type == ext_etype
                            and await _is_policy_entity_allowed(
                                relational, raw_ext, doc, for_doc_ownership=True
                            )
                        )
                    )
                    and await _is_policy_entity_allowed(
                        relational, canon_ext, doc, for_doc_ownership=True
                    )
                ):
                    provisional_ext_policy_by_key[(ext_etype, norm_name)] = canon_ext.entity_id
                    entities_by_id.setdefault(canon_ext.entity_id, canon_ext)
                    return canon_ext.entity_id
                base_ext_doc_key = ext_doc_key
                while True:
                    ext_doc_key = f"{base_ext_doc_key}_{secrets.token_hex(4)}"
                    eid = (
                        make_entity_id(
                            EntityType.CLAUSE.value, doc_id=ext_doc_key, section_path=norm_name
                        )
                        if ext_etype == EntityType.CLAUSE.value
                        else make_entity_id(EntityType.POLICY_DOC.value, doc_id=ext_doc_key)
                    )
                    if eid not in entities_by_id and not await relational.get_entities_by_ids(
                        [eid], use_primary=True
                    ):
                        break
            provisional_ext_policy_by_key[(ext_etype, norm_name)] = eid
            entities_by_id.setdefault(
                eid,
                EntityRecord(
                    entity_id=eid,
                    entity_type=ext_etype,
                    canonical_name=norm_name,
                    normalized_aliases=[
                        f"DOC_ID:{ext_doc_key}",
                        make_entity_owner_org_marker(doc.org_code),
                    ],
                    cert_no_hmac=None,
                    cert_no_cipher=None,
                    cert_no_masked=None,
                    risk_status="正常",
                    entity_status=EntityStatus.PROVISIONAL.value,
                    merged_into_id=None,
                    ver_tli=1,
                    ver_lsn="0/1",
                    ver_seq=1,
                    created_at=now,
                    updated_at=now,
                ),
            )
            return eid
        return None  # Uncertified Person deferred to Round 2

    # Round 1: Resolve all certified entities & Company / PolicyDoc mentions
    safe_extractions = [
        item
        for item in verified_extractions
        if not has_internal_alias_prefix(str(item.get("subj_name") or ""))
        and not has_internal_alias_prefix(str(item.get("obj_name") or ""))
    ]
    resolved_slots: list[list[str | None]] = []
    for item in safe_extractions:
        s_eid = await _resolve_level1_mention(
            item["subj_name"], item["subj_type"], item.get("subj_cert_no")
        )
        o_eid = await _resolve_level1_mention(
            item["obj_name"], item["obj_type"], item.get("obj_cert_no")
        )
        resolved_slots.append([s_eid, o_eid])

    # Round 2: Disambiguate uncertified Person mentions via 1~2 hop co-occurring Company links
    async def _resolve_uncertified_person(p_name: str, counterpart_id: str | None) -> str:
        norm_p = normalize_entity_name(p_name)
        co_orgs = set(doc_known_orgs)
        if counterpart_id and counterpart_id in entities_by_id:
            cp = entities_by_id[counterpart_id]
            if cp.entity_type == EntityType.COMPANY.value and cp.entity_status != "PROVISIONAL":
                co_orgs.add(counterpart_id)

        if co_orgs:
            raw_p_cands = await relational.find_entities_by_name_or_alias_ro(
                EntityType.PERSON.value, norm_p, use_primary=True
            )
            p_cands = [
                p
                for p in raw_p_cands
                if await is_provisional_entity_allowed_for_org_ro(
                    relational, p, doc.org_code, use_primary=True
                )
            ]
            if p_cands:
                matched_ids = await relational.find_active_1_to_2_hop_org_matches(
                    [p.entity_id for p in p_cands],
                    list(co_orgs),
                    caller_org=doc.org_code,
                )
                if len(matched_ids) == 1:
                    winner_id = matched_ids[0]
                    winner = next(p for p in p_cands if p.entity_id == winner_id)
                    entities_by_id.setdefault(winner_id, winner)
                    return winner_id

        if norm_p in provisional_person_by_name:
            return provisional_person_by_name[norm_p]
        eid = make_entity_id(EntityType.PERSON.value)
        provisional_person_by_name[norm_p] = eid
        entities_by_id[eid] = EntityRecord(
            entity_id=eid,
            entity_type=EntityType.PERSON.value,
            canonical_name=norm_p,
            normalized_aliases=[make_entity_owner_org_marker(doc.org_code)],
            cert_no_hmac=None,
            cert_no_cipher=None,
            cert_no_masked=None,
            risk_status="正常",
            entity_status=EntityStatus.PROVISIONAL.value,
            merged_into_id=None,
            ver_tli=1,
            ver_lsn="0/1",
            ver_seq=1,
            created_at=now,
            updated_at=now,
        )
        return eid

    auth_rank = 80 if doc.doc_category == DocCategory.POLICY.value else 50
    fact_inputs: list[CandidateFactInput] = []

    for idx, item in enumerate(safe_extractions):
        s_eid, o_eid = resolved_slots[idx]
        if s_eid is None:
            s_eid = await _resolve_uncertified_person(item["subj_name"], o_eid)
        if o_eid is None:
            o_eid = await _resolve_uncertified_person(item["obj_name"], s_eid)

        vf = safe_parse_valid_from(item.get("valid_from"), doc.publish_date)
        vt = (
            safe_parse_valid_from(item.get("valid_to"), doc.publish_date)
            if item.get("valid_to")
            else None
        )
        if vt is not None and vt <= vf:
            vt = None

        fact_inputs.append(
            CandidateFactInput(
                subj_entity_id=s_eid,
                obj_entity_id=o_eid,
                rel_type=item["rel_type"],
                rel_sub_type=item.get("rel_sub_type") or "",
                external_biz_key=item.get("external_biz_key") or "",
                rel_props=dict(item.get("rel_props") or {}),
                source_channel="DOC_EXTRACT",
                authority_rank=auth_rank,
                source_chunk_ids=[item["chunk_id"]],
                verbatim_quote=item.get("verbatim_quote"),
                table_cell_ref=item.get("table_cell_ref"),
                confidence=float(item.get("confidence", 0.90)),
                report_publish_date=doc.publish_date,
                valid_from=vf,
                valid_to=vt,
                base_visibility_tier=doc.visibility_tier,
                base_owner_org_codes=[doc.org_code],
                base_acl_roles=list(doc.acl_roles),
                source_doc_id=doc.doc_id,
                submitter_org_code=doc.org_code,
            )
        )

    # Round 3: Resolve internal & external cross-reference facts (`REFERS_TO` / `SUPPLEMENTS`, rank 80)
    for rc in raw_ref_candidates:
        if rc["kind"] == "INTERNAL":
            rc_subj = doc_ent_remap.get(rc["subj_entity_id"], rc["subj_entity_id"])
            rc_obj = doc_ent_remap.get(rc["obj_entity_id"], rc["obj_entity_id"])
            if rc_subj == rc_obj:
                continue
            fact_inputs.append(
                CandidateFactInput(
                    subj_entity_id=rc_subj,
                    obj_entity_id=rc_obj,
                    rel_type=rc["rel_type"],
                    source_channel="DOC_EXTRACT",
                    authority_rank=80,
                    source_chunk_ids=[rc["source_chunk_id"]],
                    verbatim_quote=rc["verbatim_quote"],
                    confidence=1.000,
                    report_publish_date=doc.publish_date,
                    valid_from=doc.valid_from,
                    valid_to=doc.valid_to,
                    rel_props=rc["rel_props"],
                    base_visibility_tier=doc.visibility_tier,
                    base_owner_org_codes=[doc.org_code],
                    base_acl_roles=list(doc.acl_roles),
                    source_doc_id=doc.doc_id,
                    submitter_org_code=doc.org_code,
                )
            )
        else:
            ext_title = (rc.get("target_title") or "").strip()
            if not ext_title or has_internal_alias_prefix(ext_title):
                continue
            ext_doc_no = (rc.get("target_doc_no") or "").strip() or None
            if ext_doc_no and has_internal_alias_prefix(ext_doc_no):
                ext_doc_no = None
            clause_tag = (rc.get("target_clause") or "").strip() or None
            if clause_tag and has_internal_alias_prefix(clause_tag):
                clause_tag = None
            rc_ext_subj = doc_ent_remap.get(rc["subj_entity_id"], rc["subj_entity_id"])
            lookup_tok = ext_doc_no or ext_title
            raw_matched_docs = await relational.find_documents_by_no_or_title_ro(
                lookup_tok, use_primary=True
            )
            matched_docs = [
                d for d in raw_matched_docs if _can_doc_reference_target(doc, d)
            ]
            if not matched_docs and ext_doc_no:
                fallback_docs = await relational.find_documents_by_no_or_title_ro(
                    ext_title, use_primary=True
                )
                matched_docs = [
                    d for d in fallback_docs if _can_doc_reference_target(doc, d)
                ]

            ref_tier = doc.visibility_tier
            ref_orgs = [doc.org_code]
            ref_roles = list(doc.acl_roles)

            if matched_docs:
                tgt_doc = matched_docs[0]
                ref_tier, ref_orgs, ref_roles = intersect_document_visibility(doc, tgt_doc)
                tgt_chunks = await relational.list_chunks_by_doc_ro(
                    tgt_doc.doc_id, active_only=True, use_primary=True
                )
                hit_cids: list[str] = []
                tgt_eid: str | None = None
                tgt_etype = EntityType.POLICY_DOC.value
                tgt_cname = tgt_doc.doc_title
                tgt_aliases = [f"DOC_ID:{tgt_doc.doc_id}"]
                if tgt_doc.doc_no and not has_internal_alias_prefix(tgt_doc.doc_no):
                    tgt_aliases.append(tgt_doc.doc_no)
                matched_tc_spath: str | None = None
                matched_tc_cid: str | None = None
                if clause_tag:
                    for tc in tgt_chunks:
                        if tc.chunk_type == "CLAUSE_BODY" and tc.section_path.endswith(clause_tag):
                            hit_cids.append(tc.chunk_id)
                            matched_tc_spath = tc.section_path
                            matched_tc_cid = tc.chunk_id
                            tgt_eid = make_entity_id(
                                EntityType.CLAUSE.value,
                                doc_id=tgt_doc.doc_id,
                                section_path=tc.section_path,
                            )
                            tgt_etype = EntityType.CLAUSE.value
                            tgt_cname = f"{tgt_doc.doc_title} {tc.section_path}"
                            tgt_aliases = [
                                f"DOC_ID:{tgt_doc.doc_id}",
                                f"CLAUSE:{tgt_doc.doc_id}:{tc.section_path}",
                                f"CHUNK_ID:{tc.chunk_id}",
                            ]
                            break
                if tgt_eid is None:
                    tgt_eid = make_entity_id(EntityType.POLICY_DOC.value, doc_id=tgt_doc.doc_id)
                    if not hit_cids:
                        hit_cids = [
                            tc.chunk_id
                            for tc in tgt_chunks
                            if tc.chunk_type == "CLAUSE_BODY"
                        ][:3]
                raw_te = await relational.get_entities_by_ids([tgt_eid], use_primary=True)
                raw_te_ent = raw_te.get(tgt_eid)
                canon_te, _ = await relational.resolve_entity_chain(tgt_eid, use_primary=True)
                det_is_tgt_doc_ent = raw_te_ent is None or (
                    raw_te_ent.entity_type == tgt_etype
                    and await _is_policy_entity_allowed(
                        relational, raw_te_ent, tgt_doc, for_doc_ownership=True
                    )
                )
                resolved_backed_ent: EntityRecord | None = None
                te_disallowed = False
                if not det_is_tgt_doc_ent:
                    find_pol_ro_ref = getattr(
                        relational, "find_policy_entities_by_doc_id_ro", None
                    )
                    found_tgt_doc_pols: list[tuple[EntityRecord, EntityRecord]] = []
                    if callable(find_pol_ro_ref):
                        for cand_pe in await find_pol_ro_ref(
                            tgt_doc.doc_id, use_primary=True
                        ):
                            if cand_pe.entity_type != tgt_etype:
                                continue
                            if (
                                tgt_etype == EntityType.CLAUSE.value
                                and matched_tc_spath is not None
                                and not (
                                    f"CLAUSE:{tgt_doc.doc_id}:{matched_tc_spath}"
                                    in cand_pe.normalized_aliases
                                    or (
                                        matched_tc_cid is not None
                                        and f"CHUNK_ID:{matched_tc_cid}"
                                        in cand_pe.normalized_aliases
                                    )
                                    or cand_pe.canonical_name == tgt_cname
                                )
                            ):
                                continue
                            if not await _is_policy_entity_allowed(
                                relational, cand_pe, tgt_doc, for_doc_ownership=True
                            ):
                                continue
                            canon_pe, _ = await relational.resolve_entity_chain(
                                cand_pe.entity_id, use_primary=True
                            )
                            if canon_pe is not None and canon_pe.entity_type == tgt_etype:
                                found_tgt_doc_pols.append((cand_pe, canon_pe))
                    if found_tgt_doc_pols:
                        for raw_pe, canon_pe in found_tgt_doc_pols:
                            if await _is_policy_entity_allowed(
                                relational, raw_pe, doc
                            ) and await _is_policy_entity_allowed(
                                relational, canon_pe, doc
                            ):
                                resolved_backed_ent = canon_pe
                                break
                        if resolved_backed_ent is None:
                            te_disallowed = True
                    else:
                        in_batch_backed = next(
                            (
                                eb
                                for eb in entities_by_id.values()
                                if eb.entity_type == tgt_etype
                                and f"DOC_ID:{tgt_doc.doc_id}" in eb.normalized_aliases
                                and (
                                    tgt_etype != EntityType.CLAUSE.value
                                    or matched_tc_spath is None
                                    or f"CLAUSE:{tgt_doc.doc_id}:{matched_tc_spath}"
                                    in eb.normalized_aliases
                                    or eb.canonical_name == tgt_cname
                                )
                            ),
                            None,
                        )
                        if in_batch_backed is not None:
                            resolved_backed_ent = in_batch_backed
                        else:
                            while True:
                                iso_t_key = (
                                    f"ext_{tgt_doc.org_code}_{tgt_doc.doc_id}_{secrets.token_hex(4)}"
                                )
                                iso_t_eid = (
                                    make_entity_id(
                                        EntityType.CLAUSE.value,
                                        doc_id=iso_t_key,
                                        section_path=matched_tc_spath or tgt_cname,
                                    )
                                    if tgt_etype == EntityType.CLAUSE.value
                                    else make_entity_id(
                                        EntityType.POLICY_DOC.value, doc_id=iso_t_key
                                    )
                                )
                                if (
                                    iso_t_eid not in entities_by_id
                                    and not await relational.get_entities_by_ids(
                                        [iso_t_eid], use_primary=True
                                    )
                                ):
                                    break
                            iso_t_aliases = normalize_policy_doc_id_aliases(
                                [
                                    *tgt_aliases,
                                    make_entity_owner_org_marker(tgt_doc.org_code),
                                ]
                            )
                            resolved_backed_ent = EntityRecord(
                                entity_id=iso_t_eid,
                                entity_type=tgt_etype,
                                canonical_name=tgt_cname,
                                normalized_aliases=iso_t_aliases,
                                cert_no_hmac=None,
                                cert_no_cipher=None,
                                cert_no_masked=None,
                                risk_status="正常",
                                entity_status=EntityStatus.VERIFIED.value,
                                merged_into_id=None,
                                ver_tli=1,
                                ver_lsn="0/1",
                                ver_seq=1,
                                created_at=now,
                                updated_at=now,
                            )
                else:
                    te_disallowed = (
                        raw_te_ent is not None
                        and (
                            raw_te_ent.entity_type != tgt_etype
                            or not await _is_policy_entity_allowed(relational, raw_te_ent, doc)
                        )
                    ) or (
                        canon_te is not None
                        and (
                            canon_te.entity_type != tgt_etype
                            or not await _is_policy_entity_allowed(relational, canon_te, doc)
                        )
                    )
                    if not te_disallowed and canon_te is not None:
                        resolved_backed_ent = canon_te

                if te_disallowed:
                    base_ref_key = f"{doc.org_code}_{ext_doc_no or ext_title}"
                    spath_iso = str(clause_tag or ext_title)
                    dedup_ref_key = (
                        f"CLAUSE:{base_ref_key}:{spath_iso}"
                        if tgt_etype == EntityType.CLAUSE.value
                        else base_ref_key
                    )
                    if dedup_ref_key in provisional_ref_policy_by_key:
                        tgt_eid = provisional_ref_policy_by_key[dedup_ref_key]
                    else:
                        prov_doc_token = f"prov_{base_ref_key}"
                        if tgt_etype == EntityType.CLAUSE.value:
                            tgt_eid = make_entity_id(
                                EntityType.CLAUSE.value,
                                doc_id=prov_doc_token,
                                section_path=spath_iso,
                            )
                        else:
                            tgt_eid = make_entity_id(
                                EntityType.POLICY_DOC.value, doc_id=prov_doc_token
                            )
                        raw_prov_map = await relational.get_entities_by_ids(
                            [tgt_eid], use_primary=True
                        )
                        raw_prov = raw_prov_map.get(tgt_eid)
                        canon_prov, _ = await relational.resolve_entity_chain(
                            tgt_eid, use_primary=True
                        )
                        if (
                            tgt_eid in entities_by_id
                            or raw_prov is not None
                            or canon_prov is not None
                        ):
                            if (
                                tgt_eid not in entities_by_id
                                and canon_prov is not None
                                and canon_prov.entity_type == tgt_etype
                                and (
                                    raw_prov is None
                                    or (
                                        raw_prov.entity_type == tgt_etype
                                        and await _is_policy_entity_allowed(
                                            relational, raw_prov, doc, for_doc_ownership=True
                                        )
                                    )
                                )
                                and await _is_policy_entity_allowed(
                                    relational, canon_prov, doc, for_doc_ownership=True
                                )
                            ):
                                tgt_eid = canon_prov.entity_id
                                provisional_ref_policy_by_key[dedup_ref_key] = tgt_eid
                                entities_by_id.setdefault(tgt_eid, canon_prov)
                            else:
                                base_prov_token = prov_doc_token
                                while True:
                                    prov_doc_token = f"{base_prov_token}_{secrets.token_hex(4)}"
                                    if tgt_etype == EntityType.CLAUSE.value:
                                        tgt_eid = make_entity_id(
                                            EntityType.CLAUSE.value,
                                            doc_id=prov_doc_token,
                                            section_path=spath_iso,
                                        )
                                    else:
                                        tgt_eid = make_entity_id(
                                            EntityType.POLICY_DOC.value, doc_id=prov_doc_token
                                        )
                                    if (
                                        tgt_eid not in entities_by_id
                                        and not await relational.get_entities_by_ids(
                                            [tgt_eid], use_primary=True
                                        )
                                    ):
                                        break
                                canon_prov = None
                        if canon_prov is None and dedup_ref_key not in provisional_ref_policy_by_key:
                            if tgt_etype == EntityType.CLAUSE.value:
                                aliases = [
                                    f"DOC_ID:{prov_doc_token}",
                                    f"CLAUSE:{prov_doc_token}:{spath_iso}",
                                    make_entity_owner_org_marker(doc.org_code),
                                ]
                                iso_cname = f"{ext_title} {spath_iso}".strip()
                            else:
                                aliases = [
                                    f"DOC_ID:{prov_doc_token}",
                                    make_entity_owner_org_marker(doc.org_code),
                                ]
                                iso_cname = ext_title
                            if ext_doc_no:
                                aliases.append(ext_doc_no)
                            provisional_ref_policy_by_key[dedup_ref_key] = tgt_eid
                            entities_by_id.setdefault(
                                tgt_eid,
                                EntityRecord(
                                    entity_id=tgt_eid,
                                    entity_type=tgt_etype,
                                    canonical_name=iso_cname,
                                    normalized_aliases=aliases,
                                    cert_no_hmac=None,
                                    cert_no_cipher=None,
                                    cert_no_masked=None,
                                    risk_status="正常",
                                    entity_status=EntityStatus.PROVISIONAL.value,
                                    merged_into_id=None,
                                    ver_tli=1,
                                    ver_lsn="0/1",
                                    ver_seq=1,
                                    created_at=now,
                                    updated_at=now,
                                ),
                            )
                    hit_cids = []
                    target_doc_id_val = ""
                    ref_tier = doc.visibility_tier
                    ref_orgs = [doc.org_code]
                    ref_roles = list(doc.acl_roles)
                elif resolved_backed_ent is not None:
                    tgt_eid = resolved_backed_ent.entity_id
                    entities_by_id.setdefault(tgt_eid, resolved_backed_ent)
                    target_doc_id_val = tgt_doc.doc_id
                else:
                    entities_by_id.setdefault(
                        tgt_eid,
                        EntityRecord(
                            entity_id=tgt_eid,
                            entity_type=tgt_etype,
                            canonical_name=tgt_cname,
                            normalized_aliases=tgt_aliases,
                            cert_no_hmac=None,
                            cert_no_cipher=None,
                            cert_no_masked=None,
                            risk_status="正常",
                            entity_status=EntityStatus.VERIFIED.value,
                            merged_into_id=None,
                            ver_tli=1,
                            ver_lsn="0/1",
                            ver_seq=1,
                            created_at=now,
                            updated_at=now,
                        ),
                    )
                    target_doc_id_val = tgt_doc.doc_id
            else:
                # External or unauthorized policy: create isolated PROVISIONAL PolicyDoc entity (SPEC-004 §3.3.3)
                ref_key = f"{doc.org_code}_{ext_doc_no or ext_title}"
                if ref_key in provisional_ref_policy_by_key:
                    tgt_eid = provisional_ref_policy_by_key[ref_key]
                    hit_cids = []
                    target_doc_id_val = ""
                else:
                    prov_doc_token = f"prov_{ref_key}"
                    tgt_eid = make_entity_id(EntityType.POLICY_DOC.value, doc_id=prov_doc_token)
                    raw_prov_map = await relational.get_entities_by_ids([tgt_eid], use_primary=True)
                    raw_prov = raw_prov_map.get(tgt_eid)
                    canon_prov, _ = await relational.resolve_entity_chain(tgt_eid, use_primary=True)
                    if tgt_eid in entities_by_id or raw_prov is not None or canon_prov is not None:
                        if (
                            tgt_eid not in entities_by_id
                            and canon_prov is not None
                            and canon_prov.entity_type == EntityType.POLICY_DOC.value
                            and (
                                raw_prov is None
                                or (
                                    raw_prov.entity_type == EntityType.POLICY_DOC.value
                                    and await _is_policy_entity_allowed(
                                        relational, raw_prov, doc, for_doc_ownership=True
                                    )
                                )
                            )
                            and await _is_policy_entity_allowed(
                                relational, canon_prov, doc, for_doc_ownership=True
                            )
                        ):
                            tgt_eid = canon_prov.entity_id
                            provisional_ref_policy_by_key[ref_key] = tgt_eid
                            entities_by_id.setdefault(tgt_eid, canon_prov)
                            hit_cids = []
                            target_doc_id_val = ""
                        else:
                            base_prov_token = prov_doc_token
                            while True:
                                prov_doc_token = f"{base_prov_token}_{secrets.token_hex(4)}"
                                tgt_eid = make_entity_id(
                                    EntityType.POLICY_DOC.value, doc_id=prov_doc_token
                                )
                                if (
                                    tgt_eid not in entities_by_id
                                    and not await relational.get_entities_by_ids(
                                        [tgt_eid], use_primary=True
                                    )
                                ):
                                    break
                            canon_prov = None
                    if canon_prov is None:
                        aliases = [
                            f"DOC_ID:{prov_doc_token}",
                            make_entity_owner_org_marker(doc.org_code),
                        ]
                        if ext_doc_no:
                            aliases.append(ext_doc_no)
                        provisional_ref_policy_by_key[ref_key] = tgt_eid
                        entities_by_id.setdefault(
                            tgt_eid,
                            EntityRecord(
                                entity_id=tgt_eid,
                                entity_type=EntityType.POLICY_DOC.value,
                                canonical_name=ext_title,
                                normalized_aliases=aliases,
                                cert_no_hmac=None,
                                cert_no_cipher=None,
                                cert_no_masked=None,
                                risk_status="正常",
                                entity_status=EntityStatus.PROVISIONAL.value,
                                merged_into_id=None,
                                ver_tli=1,
                                ver_lsn="0/1",
                                ver_seq=1,
                                created_at=now,
                                updated_at=now,
                            ),
                        )
                        hit_cids = []
                        target_doc_id_val = ""

            if tgt_eid != rc_ext_subj:
                fact_inputs.append(
                    CandidateFactInput(
                        subj_entity_id=rc_ext_subj,
                        obj_entity_id=tgt_eid,
                        rel_type=rc["rel_type"],
                        source_channel="DOC_EXTRACT",
                        authority_rank=80,
                        source_chunk_ids=[rc["subj_chunk_id"]],
                        verbatim_quote=rc["verbatim_quote"],
                        confidence=1.000,
                        report_publish_date=doc.publish_date,
                        valid_from=doc.valid_from,
                        valid_to=doc.valid_to,
                        rel_props={
                            "subj_doc_id": doc.doc_id,
                            "subj_chunk_id": rc["subj_chunk_id"],
                            "obj_doc_id": target_doc_id_val,
                            "obj_chunk_ids": hit_cids,
                        },
                        base_visibility_tier=ref_tier,
                        base_owner_org_codes=ref_orgs,
                        base_acl_roles=ref_roles,
                        source_doc_id=doc.doc_id,
                        submitter_org_code=doc.org_code,
                    )
                )

    return list(entities_by_id.values()), fact_inputs
