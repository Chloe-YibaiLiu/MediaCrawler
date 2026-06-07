"""RAG search answer-safe DTO definitions.

These schemas define what the rag_search tool returns to the agent model.
They are designed to be answer-safe: no internal database IDs, no raw scores,
no source_ref pointers — only information the model needs to produce a
high-quality, traceable, controllable travel answer.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ClaimStatus(str, Enum):
    active = "active"
    disputed = "disputed"
    superseded = "superseded"
    retracted = "retracted"


class RiskLevel(str, Enum):
    none = "none"
    low = "low"
    medium = "medium"
    high = "high"


class ConflictLevel(str, Enum):
    none = "none"
    minor = "minor"
    major = "major"


class SourceModality(str, Enum):
    text = "text"
    image = "image"
    video = "video"
    audio = "audio"


class EvidenceSummary(BaseModel):
    """Answer-safe evidence summary — no raw text, no source IDs."""

    summary: str = Field(description="What the evidence says, in one sentence")
    source_modality: SourceModality = Field(description="text/image/video/audio")
    confidence: Optional[float] = Field(
        default=None, ge=0, le=1, description="Extraction confidence 0-1"
    )
    needs_reverify: bool = Field(default=False)


class EntityRef(BaseModel):
    """Answer-safe entity reference — name, type, location, verification."""

    canonical_name: str
    entity_type: str
    city: Optional[str] = None
    district: Optional[str] = None
    category: list[str] = Field(default_factory=list)
    verification_status: Optional[str] = None
    opening_hours: Optional[str] = Field(
        default=None, description="Human-readable opening hours if available"
    )
    geo: Optional[dict] = Field(
        default=None, description="lat/lng if available"
    )


class RankingSignal(BaseModel):
    """Why this unit was selected — lightweight, no raw score."""

    match_type: str = Field(description="e.g. semantic, keyword, entity, relation")
    reason: Optional[str] = Field(
        default=None, description="Human-readable match reason"
    )


class ResponsePolicy(BaseModel):
    """Controls how the model should frame its answer."""

    must_caveat_timeliness: bool = Field(default=False)
    must_suggest_official_source: bool = Field(default=False)
    max_confidence_language: Optional[str] = Field(
        default=None,
        description="e.g. 'likely', 'reportedly' — ceiling on certainty phrasing",
    )
    forbidden_claims: list[str] = Field(default_factory=list)


class RetrievalUnit(BaseModel):
    """A single answer-safe retrieval unit returned to the agent model."""

    title: str
    item_type: str = Field(description="story/practical_tip/route/poi_list/review/...")
    claim_type: str = Field(description="fact/story/recommendation/warning")
    city: Optional[str] = None
    district: Optional[str] = None
    vertical: Optional[str] = Field(
        default=None, description="culture/food/nature/shopping/..."
    )

    context_text: str = Field(description="Main knowledge content for the model")
    semantic_summary: Optional[str] = Field(
        default=None, description="One-line summary"
    )

    entities: list[EntityRef] = Field(
        default_factory=list,
        description="Entities directly related to this unit",
    )
    evidence_summaries: list[EvidenceSummary] = Field(
        default_factory=list,
        description="What evidence supports this claim (answer-safe)",
    )
    ranking_signals: list[RankingSignal] = Field(
        default_factory=list,
        description="Why this unit was selected",
    )

    tags: list[str] = Field(default_factory=list)
    claim_status: ClaimStatus = Field(default=ClaimStatus.active)
    conflict_level: ConflictLevel = Field(default=ConflictLevel.none)
    confidence_tier: Optional[str] = Field(
        default=None, description="high/medium/low — bucketed from raw score"
    )
    needs_reverify: bool = Field(default=False)

    structured_facts: Optional[dict] = Field(
        default=None,
        description="Structured data: price_hint, time_hint, route_steps, etc.",
    )


class NegativeSignal(BaseModel):
    """Something the model should NOT say or should warn about."""

    signal_type: str = Field(description="e.g. outdated, disputed, ad_suspected")
    description: str
    applies_to: Optional[str] = Field(
        default=None, description="Entity or topic this applies to"
    )


class RAGSearchResponse(BaseModel):
    """Top-level rag_search tool response to the agent model."""

    primary_units: list[RetrievalUnit]
    supporting_units: list[RetrievalUnit] = Field(default_factory=list)
    negative_signals: list[NegativeSignal] = Field(default_factory=list)
    related_entities: list[EntityRef] = Field(default_factory=list)
    response_policy: ResponsePolicy = Field(default_factory=ResponsePolicy)


class RAGSearchRequest(BaseModel):
    """Input schema for rag_search tool calls."""

    query: str = Field(description="Natural language query")
    city: Optional[str] = None
    district: Optional[str] = None
    item_types: list[str] = Field(default_factory=list)
    themes: list[str] = Field(default_factory=list)
    include_unverified: bool = Field(default=False)
    max_results: int = Field(default=5, ge=1, le=20)
