"""
Agent 2: Policy Research Agent
Retrieves passages from ChromaDB via semantic search, generates an evidence-only
answer with document name, page number, and section, and flags conflicting policies.
"""

import re
import time
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from agents.llm_utils import get_gemini_llm, parse_json_response
from agents.state import HelpdeskState
from config import INSUFFICIENT_EVIDENCE_MSG
from rag.vector_store import VectorStoreManager


class PolicyResearchAgent:
    """Agent 2: Retrieves policy evidence and drafts grounded responses."""

    SYSTEM_PROMPT = """You are Agent 2 (Policy Research Agent) for a college policy helpdesk.
You MUST answer the student's question using ONLY the retrieved document passages below.

STRICT RULES:
1. NEVER invent, assume, or extrapolate rules not explicitly stated in the retrieved passages.
2. If the retrieved passages do NOT contain enough information to answer the question, set:
   "has_sufficient_evidence": false
   and set "answer" to:
   "The available college documents do not provide sufficient information to answer this question. This query requires administrative verification."
3. Cite exact document_name, page_number, section, and doc_date for every rule used.
4. Carefully check if multiple documents or circulars state DIFFERENT or CONFLICTING numbers, percentages, deadlines, or rules. If so, list them in "conflicts" with both document names and dates, and mention both in the answer.

Return ONLY valid JSON:
{
  "has_sufficient_evidence": true/false,
  "answer": "clear plain-language answer citing document name, page number, and section",
  "citations": [
    {"document_name": "...", "page_number": 1, "section": "...", "doc_date": "...", "quote": "short supporting quote"}
  ],
  "conflicts": [
    {"description": "conflict summary", "doc_a": "...", "date_a": "...", "doc_b": "...", "date_b": "..."}
  ]
}"""

    def __init__(self, vector_store: VectorStoreManager):
        self.vector_store = vector_store

    def _detect_numeric_conflicts(
        self, passages: List[Dict[str, Any]], keywords: List[str], question: str = ""
    ) -> List[Dict[str, Any]]:
        """Detect differing exam-attendance thresholds, not unrelated percentages."""
        doc_pcts: Dict[str, Dict[str, Any]] = {}
        query_text = " ".join([question, *keywords]).lower()
        exam_attendance_query = (
            "attendance" in query_text
            and any(term in query_text for term in ("exam", "examination", "appear"))
        )
        percentage_pattern = re.compile(r"\b\d{1,3}%")
        for p in passages:
            pcts = []
            for sentence in re.split(r"(?<=[.!?])\s+", p["text"]):
                sentence_lower = sentence.lower()
                if exam_attendance_query:
                    relevant_rule = (
                        "attendance" in sentence_lower
                        and any(term in sentence_lower for term in ("exam", "examination", "appear"))
                        and any(term in sentence_lower for term in ("minimum", "required", "revised", "eligible"))
                    )
                else:
                    relevant_rule = (
                        any(term in sentence_lower for term in keywords if len(term) > 3)
                        and any(term in sentence_lower for term in ("minimum", "required", "eligible", "must"))
                    )
                if relevant_rule:
                    pcts.extend(percentage_pattern.findall(sentence))
            if pcts:
                doc_name = p["document_name"]
                if doc_name not in doc_pcts:
                    doc_pcts[doc_name] = {
                        "pcts": set(pcts),
                        "date": p.get("doc_date", ""),
                        "page": p.get("page_number", 1),
                    }
                else:
                    doc_pcts[doc_name]["pcts"].update(pcts)

        conflicts = []
        docs = list(doc_pcts.items())
        if len(docs) >= 2:
            first_doc, first_info = docs[0]
            for other_doc, other_info in docs[1:]:
                if first_info["pcts"] != other_info["pcts"]:
                    conflicts.append(
                        {
                            "description": (
                                f"Conflicting percentage requirements found: {first_doc} specifies "
                                f"{', '.join(sorted(first_info['pcts']))} while {other_doc} specifies "
                                f"{', '.join(sorted(other_info['pcts']))}."
                            ),
                            "doc_a": first_doc,
                            "date_a": first_info["date"] or "Date not specified",
                            "doc_b": other_doc,
                            "date_b": other_info["date"] or "Date not specified",
                        }
                    )
        return conflicts

    def _fallback_research(self, question: str, keywords: List[str], passages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Deterministic evidence-only synthesis when LLM is unavailable."""
        if not passages:
            return {
                "has_sufficient_evidence": False,
                "answer": INSUFFICIENT_EVIDENCE_MSG,
                "citations": [],
                "conflicts": [],
            }

        top_sim = passages[0].get("similarity", 0.0)
        generic_words = {"policy", "handbook", "college", "document", "documents", "specified", "receive", "above", "below", "what", "will", "minimum", "required", "appear"}
        q_words = (set(keywords) | set(re.findall(r"[a-zA-Z]{4,}", question.lower()))) - generic_words
        specific_terms = [w for w in q_words if w in {"income", "family", "limit", "hostel", "hackathon", "refund", "transfer", "parking", "dress"}]
        matched_passages = []
        for p in passages:
            text_lower = p["text"].lower()
            overlap = sum(1 for w in q_words if w in text_lower)
            if overlap >= 2 or p.get("similarity", 0.0) >= 0.45:
                matched_passages.append(p)

        # If question asks about specific terms (e.g., family income limit) absent from all passages, insufficient evidence
        if specific_terms and not any(
            any(term in p["text"].lower() for term in specific_terms)
            for p in matched_passages
        ):
            return {
                "has_sufficient_evidence": False,
                "answer": INSUFFICIENT_EVIDENCE_MSG,
                "citations": [],
                "conflicts": [],
            }

        if not matched_passages or top_sim < 0.25:
            return {
                "has_sufficient_evidence": False,
                "answer": INSUFFICIENT_EVIDENCE_MSG,
                "citations": [],
                "conflicts": [],
            }

        conflicts = self._detect_numeric_conflicts(matched_passages, keywords, question)
        citations = []
        answer_parts = []
        seen_docs = set()

        for p in matched_passages[:4]:
            doc = p["document_name"]
            page = p["page_number"]
            sec = p["section"]
            date_str = f" (Date: {p['doc_date']})" if p.get("doc_date") else ""
            snippet = p["text"].strip().replace("\n", " ")
            if len(snippet) > 320:
                snippet = snippet[:317] + "..."
            citations.append(
                {
                    "document_name": doc,
                    "page_number": page,
                    "section": sec,
                    "doc_date": p.get("doc_date", ""),
                    "quote": snippet[:180],
                }
            )
            if doc not in seen_docs:
                seen_docs.add(doc)
                answer_parts.append(f"According to **{doc}**{date_str} (Page {page}, {sec}):\n> {snippet}")

        if conflicts:
            answer_parts.append(
                "\n⚠️ **Conflicting Policy Notice:** Multiple documents specify different requirements:\n"
                + "\n".join(f"- {c['description']} ({c['doc_a']} [{c['date_a']}] vs {c['doc_b']} [{c['date_b']}])" for c in conflicts)
            )

        return {
            "has_sufficient_evidence": True,
            "answer": "\n\n".join(answer_parts),
            "citations": citations,
            "conflicts": conflicts,
        }

    def run(self, state: HelpdeskState) -> HelpdeskState:
        t0 = time.perf_counter()
        question = state.get("question", "")
        search_query = state.get("search_query", question)
        keywords = state.get("keywords", [])
        category = state.get("category", "Other")

        passages = self.vector_store.search(search_query, top_k=6, category_hint=category)

        if not passages:
            duration_ms = round((time.perf_counter() - t0) * 1000, 1)
            trace = list(state.get("agent_trace", []))
            trace.append(
                {
                    "agent": "Agent 2: Policy Research",
                    "status": "WARN",
                    "summary": "No indexed documents found in ChromaDB.",
                    "duration_ms": duration_ms,
                }
            )
            return {
                **state,
                "retrieved_evidence": [],
                "draft_answer": INSUFFICIENT_EVIDENCE_MSG,
                "citations": [],
                "conflicts": [],
                "has_sufficient_evidence": False,
                "research_mode": "extractive",
                "agent_trace": trace,
            }

        llm = get_gemini_llm(temperature=0.0)
        parsed = None
        used_llm = False
        llm_error = ""

        if llm is not None:
            formatted_passages = "\n\n".join(
                f"[Passage {i+1}] Document: {p['document_name']} | Page: {p['page_number']} | "
                f"Section: {p['section']} | Date: {p.get('doc_date') or 'N/A'} | Similarity: {p['similarity']}\n"
                f"{p['text']}"
                for i, p in enumerate(passages)
            )
            try:
                resp = llm.invoke(
                    [
                        SystemMessage(content=self.SYSTEM_PROMPT),
                        HumanMessage(
                            content=(
                                f"Student Question: {question}\n"
                                f"Classified Category: {category}\n"
                                f"Intent: {state.get('intent', '')}\n\n"
                                f"Retrieved Passages:\n{formatted_passages}"
                            )
                        ),
                    ]
                )
                parsed = parse_json_response(str(resp.content))
                if not isinstance(parsed, dict):
                    parsed = None
                    llm_error = "InvalidStructuredResponse"
                    raise ValueError("Gemini returned a non-object research response.")
                used_llm = True
            except Exception as error:
                parsed = None
                llm_error = type(error).__name__

        if not parsed:
            parsed = self._fallback_research(question, keywords, passages)

        has_evidence = parsed.get("has_sufficient_evidence") is True
        draft_answer = parsed.get("answer", INSUFFICIENT_EVIDENCE_MSG)
        if not isinstance(draft_answer, str):
            draft_answer = INSUFFICIENT_EVIDENCE_MSG
        if not has_evidence:
            draft_answer = INSUFFICIENT_EVIDENCE_MSG

        conflicts = parsed.get("conflicts", [])
        if not isinstance(conflicts, list):
            conflicts = []
        conflicts = [conflict for conflict in conflicts if isinstance(conflict, dict)]
        if not conflicts and has_evidence:
            conflicts = self._detect_numeric_conflicts(passages, keywords, question)
        citations = parsed.get("citations", [])
        if not isinstance(citations, list):
            citations = []
        citations = [citation for citation in citations if isinstance(citation, dict)]

        duration_ms = round((time.perf_counter() - t0) * 1000, 1)
        trace = list(state.get("agent_trace", []))
        trace.append(
            {
                "agent": "Agent 2: Policy Research",
                "status": "DONE" if has_evidence else "WARN",
                "summary": (
                    f"Retrieved {len(passages)} passages; sufficient={has_evidence}; "
                    f"conflicts={len(conflicts)} ({'Gemini' if used_llm else 'Extractive'}"
                    f"{'; Gemini error: ' + llm_error if llm_error else ''})"
                ),
                "duration_ms": duration_ms,
            }
        )

        return {
            **state,
            "retrieved_evidence": passages,
            "draft_answer": draft_answer,
            "citations": citations,
            "conflicts": conflicts,
            "has_sufficient_evidence": has_evidence,
            "research_mode": "gemini" if used_llm else "extractive",
            "agent_trace": trace,
        }
