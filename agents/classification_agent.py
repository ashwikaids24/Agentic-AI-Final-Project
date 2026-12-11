"""
Agent 1: Query Classification Agent
Identifies category, extracts keywords & entities, determines intent,
and prepares structured query metadata for Agent 2.
"""

import re
import time
from typing import Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from agents.llm_utils import get_gemini_llm, parse_json_response
from agents.state import HelpdeskState
from config import CATEGORIES

CATEGORY_KEYWORDS = {
    "Attendance": ["attendance", "absent", "present", "detained", "shortage", "medical leave", "condonation", "percentage", "75%", "80%"],
    "Examinations": ["exam", "examination", "midterm", "endsem", "revaluation", "supplementary", "backlog", "hall ticket", "grade", "cgpa", "malpractice"],
    "Library": ["library", "book", "borrow", "issue", "return", "overdue", "fine", "journal", "reading room", "reference"],
    "Scholarships": ["scholarship", "stipend", "fee waiver", "merit", "income", "financial aid", "freeship", "bursary", "grant"],
}

STOPWORDS = {
    "what", "is", "the", "a", "an", "in", "on", "at", "for", "of", "to", "from",
    "and", "or", "if", "my", "i", "will", "can", "do", "does", "are", "how",
    "much", "many", "when", "where", "who", "which", "required", "receive", "get",
    "specified", "handbook", "college", "policy", "rules", "about", "please",
}


class QueryClassificationAgent:
    """Agent 1: Classifies student query and extracts entities/intent."""

    SYSTEM_PROMPT = """You are Agent 1 (Query Classification Agent) for a college policy helpdesk.
Analyze the student's question and return ONLY valid JSON with:
{
  "category": "one of: Attendance, Examinations, Library, Scholarships, Other",
  "keywords": ["list", "of", "important", "keywords"],
  "entities": ["named policies, percentages, limits, or document types mentioned"],
  "intent": "concise description of what the student wants to know",
  "search_query": "optimized semantic search query for retrieving relevant policy passages"
}"""

    def _rule_based_classify(self, question: str, category_hint: str | None) -> Dict:
        q_lower = question.lower()
        scores = {cat: 0 for cat in CATEGORY_KEYWORDS}
        for cat, kws in CATEGORY_KEYWORDS.items():
            for kw in kws:
                if re.search(rf"\b{re.escape(kw)}\b", q_lower):
                    scores[cat] += 1

        # Tie-breaker: explicit primary topic phrases
        if "attendance" in q_lower and scores["Attendance"] >= scores["Examinations"]:
            scores["Attendance"] += 1

        best_cat = max(scores, key=scores.get)
        if scores[best_cat] == 0:
            best_cat = category_hint if category_hint in CATEGORIES else "Other"
        elif category_hint in CATEGORIES and category_hint != "Other" and scores[category_hint] > 0:
            best_cat = category_hint

        tokens = re.findall(r"[a-zA-Z0-9%]+", q_lower)
        keywords = [t for t in tokens if len(t) > 2 and t not in STOPWORDS]
        entities = re.findall(r"\b\d+%|\b(?:handbook|circular|scholarship|examination|library|attendance)\b", q_lower)

        return {
            "category": best_cat,
            "keywords": list(dict.fromkeys(keywords))[:10],
            "entities": list(dict.fromkeys(entities))[:6],
            "intent": f"Policy inquiry regarding {best_cat.lower()}",
            "search_query": f"{best_cat} {question}".strip(),
        }

    def run(self, state: HelpdeskState) -> HelpdeskState:
        t0 = time.perf_counter()
        question = state.get("question", "").strip()
        category_hint = state.get("category_hint")

        llm = get_gemini_llm(temperature=0.0)
        parsed = None
        used_llm = False
        llm_error = ""

        if llm is not None:
            try:
                resp = llm.invoke(
                    [
                        SystemMessage(content=self.SYSTEM_PROMPT),
                        HumanMessage(content=f"Category hint: {category_hint or 'None'}\nQuestion: {question}"),
                    ]
                )
                parsed = parse_json_response(str(resp.content))
                if not isinstance(parsed, dict):
                    parsed = None
                    llm_error = "InvalidStructuredResponse"
                    raise ValueError("Gemini returned a non-object classification response.")
                used_llm = True
            except Exception as error:
                parsed = None
                llm_error = type(error).__name__

        if not parsed:
            parsed = self._rule_based_classify(question, category_hint)

        category = parsed.get("category", "Other")
        if category not in CATEGORIES:
            category = "Other"
        keywords = parsed.get("keywords", [])
        entities = parsed.get("entities", [])
        keywords = [str(item) for item in keywords if item] if isinstance(keywords, list) else []
        entities = [str(item) for item in entities if item] if isinstance(entities, list) else []
        intent = parsed.get("intent", "")
        search_query = parsed.get("search_query", question)
        if not isinstance(intent, str):
            intent = ""
        if not isinstance(search_query, str) or not search_query.strip():
            search_query = question

        duration_ms = round((time.perf_counter() - t0) * 1000, 1)
        trace = list(state.get("agent_trace", []))
        trace.append(
            {
                "agent": "Agent 1: Query Classification",
                "status": "DONE",
                "summary": (
                    f"Category={category}, Intent='{intent}' "
                    f"({'Gemini' if used_llm else 'Rule-based'}"
                    f"{'; Gemini error: ' + llm_error if llm_error else ''})"
                ),
                "duration_ms": duration_ms,
            }
        )

        return {
            **state,
            "category": category,
            "keywords": keywords,
            "entities": entities,
            "intent": intent,
            "search_query": search_query,
            "agent_trace": trace,
        }
