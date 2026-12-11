"""
LangGraph Multi-Agent Orchestration Graph.
Connects Agent 1 (Classification) -> Agent 2 (Policy Research) -> Agent 3 (Verification)
with conditional edges for Approved vs Human Review escalation.
"""

from typing import Optional

from langgraph.graph import END, StateGraph

from agents.classification_agent import QueryClassificationAgent
from agents.research_agent import PolicyResearchAgent
from agents.state import HelpdeskState
from agents.verification_agent import ReviewVerificationAgent
from rag.vector_store import VectorStoreManager


def route_after_verification(state: HelpdeskState) -> str:
    """Conditional edge routing based on Agent 3 verification status."""
    if state.get("verification_status") == "APPROVED" and not state.get("needs_human_review", False):
        return "finalize_approved"
    return "flag_for_human_review"


def finalize_approved_node(state: HelpdeskState) -> HelpdeskState:
    trace = list(state.get("agent_trace", []))
    trace.append(
        {
            "agent": "LangGraph Router",
            "status": "DONE",
            "summary": "Response approved and delivered to student.",
            "duration_ms": 0.1,
        }
    )
    return {**state, "needs_human_review": False, "agent_trace": trace}


def flag_for_human_review_node(state: HelpdeskState) -> HelpdeskState:
    trace = list(state.get("agent_trace", []))
    trace.append(
        {
            "agent": "LangGraph Router",
            "status": "FLAGGED",
            "summary": f"Routed to Human Review Queue ({state.get('verification_status')}).",
            "duration_ms": 0.1,
        }
    )
    return {**state, "needs_human_review": True, "agent_trace": trace}


class HelpdeskGraph:
    """Compiled LangGraph multi-agent workflow."""

    def __init__(self, vector_store: VectorStoreManager):
        self.vector_store = vector_store
        self.classifier = QueryClassificationAgent()
        self.researcher = PolicyResearchAgent(vector_store)
        self.verifier = ReviewVerificationAgent()
        self.graph = self._build_graph()
        self.review_graph = self._build_review_graph()

    def _build_graph(self):
        workflow = StateGraph(HelpdeskState)

        workflow.add_node("classify_query", self.classifier.run)
        workflow.add_node("research_policy", self.researcher.run)
        workflow.add_node("verify_response", self.verifier.run)
        workflow.add_node("finalize_approved", finalize_approved_node)
        workflow.add_node("flag_for_human_review", flag_for_human_review_node)

        workflow.set_entry_point("classify_query")
        workflow.add_edge("classify_query", "research_policy")
        workflow.add_edge("research_policy", "verify_response")

        workflow.add_conditional_edges(
            "verify_response",
            route_after_verification,
            {
                "finalize_approved": "finalize_approved",
                "flag_for_human_review": "flag_for_human_review",
            },
        )

        workflow.add_edge("finalize_approved", END)
        workflow.add_edge("flag_for_human_review", END)

        return workflow.compile()

    def _build_review_graph(self):
        workflow = StateGraph(HelpdeskState)
        workflow.add_node("verify_response", self.verifier.run)
        workflow.add_node("finalize_approved", finalize_approved_node)
        workflow.add_node("flag_for_human_review", flag_for_human_review_node)
        workflow.set_entry_point("verify_response")
        workflow.add_conditional_edges(
            "verify_response",
            route_after_verification,
            {
                "finalize_approved": "finalize_approved",
                "flag_for_human_review": "flag_for_human_review",
            },
        )
        workflow.add_edge("finalize_approved", END)
        workflow.add_edge("flag_for_human_review", END)
        return workflow.compile()

    def ask(self, question: str, category_hint: Optional[str] = None) -> HelpdeskState:
        initial_state: HelpdeskState = {
            "question": question,
            "category_hint": category_hint,
            "agent_trace": [],
        }
        return self.graph.invoke(initial_state)

    def review_draft(self, state: HelpdeskState) -> HelpdeskState:
        """Run the verification and routing nodes for a prepared answer."""
        return self.review_graph.invoke(state)
