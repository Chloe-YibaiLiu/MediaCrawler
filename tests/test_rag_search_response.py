"""Test that rag_search service produces enriched, answer-safe responses.

Uses the real dryrun import data as input fixtures.
"""

import json
from pathlib import Path

from api.schemas.rag_search import RAGSearchResponse
from api.services.rag_search import build_rag_search_response

IMPORT_DIR = Path(__file__).parent.parent / (
    "xhs_note_exports/forbidden_city_20260514/"
    "db_import_dryrun_20260518/import_rows"
)


def _load_jsonl(filename: str) -> list[dict]:
    rows = []
    with open(IMPORT_DIR / filename) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _build_maps():
    units = _load_jsonl("retrieval_units.jsonl")
    evidence_rows = _load_jsonl("source_evidence.jsonl")
    entity_rows = _load_jsonl("entities.jsonl")
    ki_rows = _load_jsonl("knowledge_items.jsonl")

    evidence_map = {r["id"]: r for r in evidence_rows}
    entity_map = {r["id"]: r for r in entity_rows}
    ki_map = {r["id"]: r for r in ki_rows}

    return units, evidence_map, entity_map, ki_map


def test_full_response_structure():
    units, evidence_map, entity_map, ki_map = _build_maps()

    ranking_reasons = {
        units[0]["id"]: [
            {"match_type": "semantic", "reason": "Query about 故宫 matched story chunk"},
            {"match_type": "entity", "reason": "Entity 故宫 directly referenced"},
        ],
        units[1]["id"]: [
            {"match_type": "keyword", "reason": "票价/预约 keyword hit"},
        ],
    }

    response = build_rag_search_response(
        retrieval_units=units,
        evidence_map=evidence_map,
        entity_map=entity_map,
        knowledge_item_map=ki_map,
        ranking_reasons=ranking_reasons,
    )

    assert isinstance(response, RAGSearchResponse)
    assert len(response.primary_units) == len(units)

    first = response.primary_units[0]
    assert first.title == "故宫背景故事"
    assert first.item_type == "story"
    assert first.city == "北京"
    assert len(first.entities) == 2
    assert first.entities[0].canonical_name in ("故宫", "太和殿")
    assert len(first.evidence_summaries) == 2
    assert first.evidence_summaries[0].source_modality in ("text", "image")
    assert len(first.ranking_signals) == 2
    assert first.ranking_signals[0].match_type == "semantic"
    assert first.confidence_tier == "medium"
    assert first.needs_reverify is False

    practical_unit = response.primary_units[1]
    assert practical_unit.item_type == "practical_tip"
    assert practical_unit.needs_reverify is True
    assert practical_unit.structured_facts is not None
    assert "ticket_price" in practical_unit.structured_facts

    assert response.response_policy.must_caveat_timeliness is True
    assert response.response_policy.must_suggest_official_source is True


def test_no_internal_ids_leaked():
    """Ensure no raw database IDs appear in the serialized response."""
    units, evidence_map, entity_map, ki_map = _build_maps()

    response = build_rag_search_response(
        retrieval_units=units,
        evidence_map=evidence_map,
        entity_map=entity_map,
        knowledge_item_map=ki_map,
    )

    serialized = response.model_dump_json()
    assert "entity_poi_" not in serialized
    assert "evidence_33d" not in serialized
    assert "chunk_" not in serialized
    assert "ki_" not in serialized
    assert "import_run_id" not in serialized
    assert "source_ref_id" not in serialized
    assert "post_xhs_" not in serialized


def test_response_json_example():
    """Print an actual response example for review."""
    units, evidence_map, entity_map, ki_map = _build_maps()

    ranking_reasons = {
        units[1]["id"]: [
            {"match_type": "keyword", "reason": "票价/预约 keyword hit"},
        ],
        units[7]["id"]: [
            {"match_type": "entity", "reason": "午门 entity match"},
            {"match_type": "semantic", "reason": "Route to entrance"},
        ],
    }

    response = build_rag_search_response(
        retrieval_units=[units[1], units[6], units[7]],
        evidence_map=evidence_map,
        entity_map=entity_map,
        knowledge_item_map=ki_map,
        ranking_reasons=ranking_reasons,
    )

    output = json.loads(response.model_dump_json(indent=2, exclude_none=True))
    print("\n=== RAG Search Response Example (practical query) ===")
    print(json.dumps(output, indent=2, ensure_ascii=False))

    assert len(response.primary_units) == 3
    assert response.primary_units[0].structured_facts["ticket_price"] == "60 RMB / pp"
