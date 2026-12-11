"""Shared LangGraph state definition for Campus Policy Helpdesk."""

from typing import Any, Dict, List, Optional, TypedDict


class HelpdeskState(TypedDict, total=False):
    question: str
    category_hint: Optional[str]

    # Agent 1: Query Classification Agent outputs
    category: str
    keywords: List[str]
    entities: List[str]
    intent: str
    search_query: str

    # Agent 2: Policy Research Agent outputs
    retrieved_evidence: List[Dict[str, Any]]
    draft_answer: str
    citations: List[Dict[str, Any]]
    conflicts: List[Dict[str, Any]]
    has_sufficient_evidence: bool
    research_mode: str

    # Agent 3: Review and Verification Agent outputs
    verification_status: str  # APPROVED | NEEDS HUMAN REVIEW | REJECTED
    verification_reason: str
    unsupported_claims: List[str]
    needs_human_review: bool

    # Execution trace across agents
    agent_trace: List[Dict[str, Any]]
