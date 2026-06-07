"""RAG search service — transforms raw DB retrieval results into answer-safe DTOs.

This service sits between the database/retrieval layer and the tool response.
It joins retrieval_units with their evidence, entities, and knowledge_item
context, then strips internal fields to produce answer-safe output.
"""

from __future__ import annotations

from typing import Any

from api.schemas.rag_search import (
    ClaimStatus,
    ConflictLevel,
    EntityRef,
    EvidenceSummary,
    NegativeSignal,
    RAGSearchResponse,
    RankingSignal,
    RetrievalUnit,
    ResponsePolicy,
    SourceModality,
)


def _bucket_confidence(score: float | None) -> str | None:
    if score is None:
        return None
    if score >= 0.85:
        return "high"
    if score >= 0.65:
        return "medium"
    return "low"


def _build_entity_ref(entity_row: dict[str, Any]) -> EntityRef:
    opening_hours_raw = entity_row.get("opening_hours") or {}
    opening_hours_str = None
    if opening_hours_raw:
        opening_hours_str = next(iter(opening_hours_raw.values()), None)

    return EntityRef(
        canonical_name=entity_row["canonical_name"],
        entity_type=entity_row["entity_type"],
        city=entity_row.get("city"),
        district=entity_row.get("district"),
        category=entity_row.get("category") or [],
        verification_status=entity_row.get("verification_status"),
        opening_hours=opening_hours_str,
        geo=entity_row.get("geo"),
    )


def _build_evidence_summary(evidence_row: dict[str, Any]) -> EvidenceSummary:
    extracted = evidence_row.get("extracted_fields") or {}
    confidence = extracted.get("confidence_score")

    modality_str = evidence_row.get("source_modality", "text")
    try:
        modality = SourceModality(modality_str)
    except ValueError:
        modality = SourceModality.text

    return EvidenceSummary(
        summary=evidence_row.get("evidence_summary", ""),
        source_modality=modality,
        confidence=confidence,
        needs_reverify=evidence_row.get("needs_reverify", False),
    )


def _extract_structured_facts(
    knowledge_item: dict[str, Any] | None, retrieval_unit: dict[str, Any]
) -> dict[str, Any] | None:
    """Pull out structured facts from knowledge_item.structured_data."""
    if not knowledge_item:
        return None

    sd = knowledge_item.get("structured_data") or {}
    facts: dict[str, Any] = {}

    for key in (
        "ticket_price",
        "entry_deadline",
        "entry_method",
        "ticket_booth",
        "tip_aspects",
        "route_steps",
        "route_notes",
        "route_name",
        "warnings",
        "key_points",
        "supporting_facts",
    ):
        if key in sd:
            facts[key] = sd[key]

    if sd.get("requires_external_verification"):
        facts["requires_external_verification"] = True

    return facts if facts else None


def _build_negative_signals(
    retrieval_units: list[dict[str, Any]],
    entities: dict[str, dict[str, Any]],
) -> list[NegativeSignal]:
    signals: list[NegativeSignal] = []

    for unit in retrieval_units:
        if unit.get("negative_signal_text"):
            signals.append(
                NegativeSignal(
                    signal_type="warning",
                    description=unit["negative_signal_text"],
                    applies_to=unit.get("keyword_text", "").split(" ")[0] if unit.get("keyword_text") else None,
                )
            )

        if unit.get("ad_label") and unit["ad_label"] not in ("unknown", None):
            signals.append(
                NegativeSignal(
                    signal_type="ad_suspected",
                    description=f"Content flagged as potential advertisement (label: {unit['ad_label']})",
                    applies_to=None,
                )
            )

        if unit.get("conflict_level") and unit["conflict_level"] != "none":
            signals.append(
                NegativeSignal(
                    signal_type="disputed",
                    description=f"This claim has conflict level: {unit['conflict_level']}",
                    applies_to=None,
                )
            )

    return signals


def _build_response_policy(
    retrieval_units: list[dict[str, Any]],
    knowledge_items: dict[str, dict[str, Any]],
) -> ResponsePolicy:
    must_caveat = False
    must_suggest_official = False
    max_confidence = None

    for unit in retrieval_units:
        if unit.get("needs_reverify"):
            must_caveat = True

        ki = knowledge_items.get(unit.get("knowledge_item_id", ""))
        if ki:
            sd = ki.get("structured_data") or {}
            if sd.get("requires_external_verification"):
                must_suggest_official = True
                must_caveat = True

        if unit.get("claim_type") == "fact" and unit.get("confidence_score", 1.0) < 0.75:
            max_confidence = "reportedly"

    return ResponsePolicy(
        must_caveat_timeliness=must_caveat,
        must_suggest_official_source=must_suggest_official,
        max_confidence_language=max_confidence,
    )


def build_rag_search_response(
    retrieval_units: list[dict[str, Any]],
    evidence_map: dict[str, dict[str, Any]],
    entity_map: dict[str, dict[str, Any]],
    knowledge_item_map: dict[str, dict[str, Any]],
    ranking_reasons: dict[str, list[dict[str, str]]] | None = None,
) -> RAGSearchResponse:
    """Transform raw DB rows into the answer-safe RAGSearchResponse.

    Args:
        retrieval_units: Raw retrieval_unit rows from DB query.
        evidence_map: {evidence_id: evidence_row} for referenced evidence.
        entity_map: {entity_id: entity_row} for referenced entities.
        knowledge_item_map: {ki_id: knowledge_item_row} for parent items.
        ranking_reasons: Optional {chunk_id: [{match_type, reason}]} from ranker.
    """
    primary: list[RetrievalUnit] = []
    all_entity_ids: set[str] = set()

    for unit in retrieval_units:
        entity_ids = unit.get("entity_ids") or []
        evidence_ids = unit.get("evidence_refs") or []
        ki_id = unit.get("knowledge_item_id")
        ki = knowledge_item_map.get(ki_id) if ki_id else None

        unit_entities = [
            _build_entity_ref(entity_map[eid])
            for eid in entity_ids
            if eid in entity_map
        ]
        all_entity_ids.update(entity_ids)

        unit_evidence = [
            _build_evidence_summary(evidence_map[eid])
            for eid in evidence_ids
            if eid in evidence_map
        ]

        chunk_id = unit.get("id", "")
        signals = []
        if ranking_reasons and chunk_id in ranking_reasons:
            signals = [RankingSignal(**r) for r in ranking_reasons[chunk_id]]

        structured_facts = _extract_structured_facts(ki, unit)

        primary.append(
            RetrievalUnit(
                title=ki.get("title", unit.get("semantic_summary", "")) if ki else unit.get("semantic_summary", ""),
                item_type=unit.get("item_type", "unknown"),
                claim_type=unit.get("claim_type", "fact"),
                city=unit.get("city"),
                district=unit.get("district"),
                vertical=unit.get("vertical"),
                context_text=unit.get("search_text", ""),
                semantic_summary=unit.get("semantic_summary"),
                entities=unit_entities,
                evidence_summaries=unit_evidence,
                ranking_signals=signals,
                tags=unit.get("tags") or [],
                claim_status=ClaimStatus(unit.get("claim_status", "active")),
                conflict_level=ConflictLevel(unit.get("conflict_level", "none")),
                confidence_tier=_bucket_confidence(unit.get("confidence_score")),
                needs_reverify=unit.get("needs_reverify", False),
                structured_facts=structured_facts,
            )
        )

    related_entity_ids = set(entity_map.keys()) - all_entity_ids
    related_entities = [
        _build_entity_ref(entity_map[eid])
        for eid in related_entity_ids
        if eid in entity_map
    ]

    negative_signals = _build_negative_signals(retrieval_units, entity_map)
    response_policy = _build_response_policy(retrieval_units, knowledge_item_map)

    return RAGSearchResponse(
        primary_units=primary,
        supporting_units=[],
        negative_signals=negative_signals,
        related_entities=related_entities,
        response_policy=response_policy,
    )
