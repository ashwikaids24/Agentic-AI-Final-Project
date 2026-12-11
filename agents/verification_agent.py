"""
Agent 3: Review and Verification Agent
Verifies factual claims against retrieved passages, validates citations,
detects contradictions/circular date conflicts, and assigns approval status.
"""

import time
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from agents.llm_utils import get_gemini_llm, parse_json_response
from agents.state import HelpdeskState


class ReviewVerificationAgent:
    """Agent 3: Audits draft answers and decides APPROVED / NEEDS HUMAN REVIEW / REJECTED."""

    @staticmethod
    def _citation_issues(citations: List[Dict[str, Any]], evidence: List[Dict[str, Any]]) -> List[str]:
        """Check each citation's source, page, and quoted support against retrieved evidence."""
        issues = []
        for citation in citations:
            matching_passages = [
                passage for passage in evidence
                if passage.get("document_name") == citation.get("document_name")
                and str(passage.get("page_number")) == str(citation.get("page_number"))
            ]
            if not matching_passages:
                issues.append(
                    "{} page {} is not among the retrieved passages.".format(
                        citation.get("document_name", "Unknown"),
                        citation.get("page_number", "Unknown"),
                    )
                )
                continue
            quote = " ".join(str(citation.get("quote", "")).split()).casefold()
            if not quote:
                issues.append(
                    "{} page {} has no supporting quote.".format(
                        citation.get("document_name", "Unknown"),
                        citation.get("page_number", "Unknown"),
                    )
                )
                continue
            passage_text = " ".join(
                " ".join(str(passage.get("text", "")).split()).casefold()
                for passage in matching_passages
            )
            if quote not in passage_text:
                issues.append(
                    "{} page {} quote does not match retrieved evidence.".format(
                        citation.get("document_name", "Unknown"),
                        citation.get("page_number", "Unknown"),
                    )
                )
        return issues

    @staticmethod
    def _extractive_answer_issues(
        draft_answer: str,
        evidence: List[Dict[str, Any]],
        citations: List[Dict[str, Any]],
    ) -> List[str]:
        """Require extractive answers to contain only verbatim evidence and attribution lines."""
        evidence_text = [
            " ".join(str(passage.get("text", "")).split()).casefold()
            for passage in evidence
        ]
        quote_count = 0
        for line in draft_answer.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("> "):
                quote_text = line[2:].strip()
                if quote_text.endswith("..."):
                    quote_text = quote_text[:-3].rstrip()
                quote = " ".join(quote_text.split()).casefold()
                if not any(quote in passage for passage in evidence_text):
                    return ["The answer contains text that is not present in the retrieved evidence."]
                quote_count += 1
            elif line.startswith("According to **") and line.endswith(":"):
                cited_source = any(
                    line.startswith(f"According to **{citation.get('document_name')}**")
                    and f"(Page {citation.get('page_number')}, " in line
                    for citation in citations
                )
                if not cited_source:
                    return ["The answer contains an attribution that does not match its citations."]
            else:
                return ["The answer contains text outside the cited policy excerpts."]

        if not quote_count:
            return ["The answer contains no quoted policy excerpts."]
        return []

    SYSTEM_PROMPT = """You are Agent 3 (Review and Verification Agent) for a college policy helpdesk.
Your job is to audit Agent 2's draft answer against the retrieved passages.

Check:
1. Does every factual claim in the draft answer have direct support in the retrieved passages?
2. Do the citations (document_name, page_number) actually match the retrieved passages?
3. Are there any unsupported statements or hallucinations?
4. Are there contradictory policies or circulars with different dates?
5. Is the evidence sufficient? If insufficient, you MUST NOT approve.

Assign status:
- "APPROVED" ONLY if all claims are directly supported, citations match, no unresolved conflicts exist, and evidence is sufficient.
- "NEEDS HUMAN REVIEW" if there are conflicting circulars/policies, insufficient evidence, or minor unverified claims.
- "REJECTED" if the answer contains clearly fabricated or contradicted statements.

Return ONLY valid JSON:
{
  "verification_status": "APPROVED | NEEDS HUMAN REVIEW | REJECTED",
  "verification_reason": "clear explanation for the status",
  "unsupported_claims": ["list of unsupported statements if any"]
}"""

    def _deterministic_verify(self, state: HelpdeskState) -> Dict[str, Any]:
        has_evidence = state.get("has_sufficient_evidence", False)
        conflicts = state.get("conflicts", [])
        citations = state.get("citations", [])
        evidence = state.get("retrieved_evidence", [])

        if not has_evidence or not evidence:
            return {
                "verification_status": "NEEDS HUMAN REVIEW",
                "verification_reason": "Insufficient evidence in uploaded college documents. Escalated for administrative verification.",
                "unsupported_claims": [],
            }

        if conflicts:
            conflict_summary = "; ".join(
                f"{c.get('doc_a')} ({c.get('date_a', 'N/A')}) vs {c.get('doc_b')} ({c.get('date_b', 'N/A')})"
                for c in conflicts
            )
            return {
                "verification_status": "NEEDS HUMAN REVIEW",
                "verification_reason": f"Conflicting policies detected across circulars/documents: {conflict_summary}. Human verification required.",
                "unsupported_claims": [],
            }

        citation_issues = self._citation_issues(citations, evidence)
        if citation_issues or not citations:
            return {
                "verification_status": "NEEDS HUMAN REVIEW",
                "verification_reason": (
                    "Citations could not be fully verified against retrieved passages: "
                    + "; ".join(citation_issues)
                ) if citation_issues else "No citations were provided.",
                "unsupported_claims": citation_issues,
            }

        if state.get("research_mode") == "extractive":
            answer_issues = self._extractive_answer_issues(
                state.get("draft_answer", ""), evidence, citations
            )
            if answer_issues:
                return {
                    "verification_status": "NEEDS HUMAN REVIEW",
                    "verification_reason": (
                        "The extractive answer could not be verified against retrieved passages."
                    ),
                    "unsupported_claims": answer_issues,
                }

        return {
            "verification_status": "APPROVED",
            "verification_reason": "All claims and citations verified against retrieved policy documents.",
            "unsupported_claims": [],
        }

    def run(self, state: HelpdeskState) -> HelpdeskState:
        t0 = time.perf_counter()
        llm_error = ""
        has_evidence = state.get("has_sufficient_evidence", False)
        conflicts = state.get("conflicts", [])
        evidence = state.get("retrieved_evidence", [])
        draft_answer = state.get("draft_answer", "")
        citations = state.get("citations", [])

        # Hard guardrails: never approve unsupported answers or unresolved conflicts.
        if not has_evidence or conflicts:
            result = self._deterministic_verify(state)
            used_llm = False
        else:
            llm = get_gemini_llm(temperature=0.0)
            result = None
            used_llm = False
            if llm is not None:
                evidence_text = "\n\n".join(
                    f"[{p['document_name']} p.{p['page_number']} | Date: {p.get('doc_date') or 'N/A'}]\n{p['text']}"
                    for p in evidence
                )
                try:
                    resp = llm.invoke(
                        [
                            SystemMessage(content=self.SYSTEM_PROMPT),
                            HumanMessage(
                                content=(
                                    f"Question: {state.get('question', '')}\n\n"
                                    f"Draft Answer:\n{draft_answer}\n\n"
                                    f"Citations: {citations}\n\n"
                                    f"Retrieved Evidence:\n{evidence_text}"
                                )
                            ),
                        ]
                    )
                    result = parse_json_response(str(resp.content))
                    if not isinstance(result, dict):
                        result = None
                        llm_error = "InvalidStructuredResponse"
                        raise ValueError("Gemini returned a non-object verification response.")
                    used_llm = True
                except Exception as error:
                    result = None
                    llm_error = type(error).__name__

            if not result:
                result = self._deterministic_verify(state)
                if state.get("research_mode") == "gemini":
                    result = {
                        "verification_status": "NEEDS HUMAN REVIEW",
                        "verification_reason": (
                            "Gemini verification was unavailable for a model-generated answer"
                            + (" (" + llm_error + ")" if llm_error else "")
                            + ". A human must verify its claims."
                        ),
                        "unsupported_claims": [],
                    }

        raw_status = result.get("verification_status", "NEEDS HUMAN REVIEW")
        status = raw_status.upper() if isinstance(raw_status, str) else "NEEDS HUMAN REVIEW"
        if status not in ("APPROVED", "NEEDS HUMAN REVIEW", "REJECTED"):
            status = "NEEDS HUMAN REVIEW"

        citation_issues = self._citation_issues(citations, evidence)
        unsupported_claims = result.get("unsupported_claims", [])
        if isinstance(unsupported_claims, str):
            unsupported_claims = [unsupported_claims] if unsupported_claims else []
        elif not isinstance(unsupported_claims, list):
            unsupported_claims = []
        if state.get("research_mode") == "extractive":
            unsupported_claims.extend(
                self._extractive_answer_issues(draft_answer, evidence, citations)
            )
        if status == "APPROVED" and (citation_issues or unsupported_claims):
            status = "NEEDS HUMAN REVIEW"
            result["verification_reason"] = (
                "The draft contains unsupported claims or citations that do not match "
                "retrieved passages."
            )

        # Enforce guardrail even if LLM tried to approve without evidence.
        if (not has_evidence or conflicts) and status == "APPROVED":
            status = "NEEDS HUMAN REVIEW"

        needs_human_review = status != "APPROVED"
        duration_ms = round((time.perf_counter() - t0) * 1000, 1)
        reason = result.get("verification_reason", "")
        if not isinstance(reason, str):
            reason = "The response could not be verified reliably."
        trace = list(state.get("agent_trace", []))
        trace.append(
            {
                "agent": "Agent 3: Review & Verification",
                "status": "DONE" if status == "APPROVED" else "FLAGGED",
                "summary": (
                    f"Status={status} ({'Gemini' if used_llm else 'Rule-check'}"
                    f"{'; Gemini error: ' + llm_error if llm_error else ''}): "
                    f"{reason[:120]}"
                ),
                "duration_ms": duration_ms,
            }
        )

        return {
            **state,
            "verification_status": status,
            "verification_reason": reason,
            "unsupported_claims": unsupported_claims or citation_issues,
            "needs_human_review": needs_human_review,
            "agent_trace": trace,
        }
