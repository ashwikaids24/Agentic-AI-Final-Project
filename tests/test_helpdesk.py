"""
Integration & unit test suite for Campus Policy Helpdesk – Multi-Agent RAG System.
Covers PDF processing, ChromaDB add/delete/reindex, all 4 demonstration scenarios,
SQLite human review history, feedback, and analytics.
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.graph import HelpdeskGraph
from agents.research_agent import PolicyResearchAgent
from agents.verification_agent import ReviewVerificationAgent
from config import INSUFFICIENT_EVIDENCE_MSG
from database.db_manager import DatabaseManager
from rag.vector_store import VectorStoreManager
from scripts.generate_sample_pdfs import generate_all


class TestCampusPolicyHelpdesk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="helpdesk_test_"))
        cls.pdfs_dir = cls.tmp_dir / "pdfs"
        cls.files = {f.name: f for f in generate_all(cls.pdfs_dir)}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def setUp(self):
        self.work_dir = self.tmp_dir / f"run_{self._testMethodName}"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.db = DatabaseManager(self.work_dir / "test.db")
        self.vs = VectorStoreManager(persist_dir=self.work_dir / "chroma")

    def _index_core_docs(self):
        for fname, fpath in self.files.items():
            if fname != "Circular_Attendance_Mar2025.pdf":
                meta = self.vs.index_pdf(fpath, fname)
                self.db.upsert_document(
                    meta["doc_id"],
                    meta["filename"],
                    str(fpath),
                    meta["num_pages"],
                    meta["num_chunks"],
                    meta.get("doc_date", ""),
                )

    @staticmethod
    def _ask_without_gemini(graph, question):
        with (
            patch("agents.classification_agent.get_gemini_llm", return_value=None),
            patch("agents.research_agent.get_gemini_llm", return_value=None),
            patch("agents.verification_agent.get_gemini_llm", return_value=None),
        ):
            return graph.ask(question)

    def test_document_management_delete_and_reindex(self):
        self._index_core_docs()
        initial_chunks = self.vs.total_chunks()
        self.assertGreater(initial_chunks, 0)

        docs = self.db.list_documents()
        self.assertEqual(len(docs), 5)

        target = docs[0]
        self.vs.delete_document(target["doc_id"])
        self.db.delete_document(target["doc_id"])
        self.assertLess(self.vs.total_chunks(), initial_chunks)
        self.assertEqual(len(self.db.list_documents()), 4)

        reindexed = self.vs.reindex_all(self.db.list_documents())
        self.assertEqual(reindexed, 4)

    def test_scenario_1_normal_policy_query(self):
        self._index_core_docs()
        graph = HelpdeskGraph(self.vs)
        res = self._ask_without_gemini(graph, "What is the minimum attendance required to appear for examinations?")
        self.assertEqual(res["category"], "Attendance")
        self.assertEqual(res["verification_status"], "APPROVED")
        self.assertFalse(res["needs_human_review"])
        self.assertGreater(len(res["citations"]), 0)
        self.assertIn("75%", res["draft_answer"])

    def test_scenario_2_conflicting_circulars(self):
        self._index_core_docs()
        mar_path = self.files["Circular_Attendance_Mar2025.pdf"]
        meta = self.vs.index_pdf(mar_path, mar_path.name)
        self.db.upsert_document(
            meta["doc_id"],
            meta["filename"],
            str(mar_path),
            meta["num_pages"],
            meta["num_chunks"],
            meta.get("doc_date", ""),
        )

        graph = HelpdeskGraph(self.vs)
        res = self._ask_without_gemini(graph, "What is the minimum attendance required to appear for examinations?")
        self.assertEqual(res["verification_status"], "NEEDS HUMAN REVIEW")
        self.assertTrue(res["needs_human_review"])
        self.assertGreaterEqual(len(res["conflicts"]), 1)
        conflict_text = str(res["conflicts"])
        self.assertIn("Circular_Attendance_Mar2025.pdf", conflict_text)

    def test_scenario_3_missing_information(self):
        self._index_core_docs()
        graph = HelpdeskGraph(self.vs)
        res = self._ask_without_gemini(graph,
            "Will I receive a scholarship if my family income is above the limit specified in the handbook?"
        )
        self.assertEqual(res["category"], "Scholarships")
        self.assertEqual(res["draft_answer"], INSUFFICIENT_EVIDENCE_MSG)
        self.assertEqual(res["verification_status"], "NEEDS HUMAN REVIEW")
        self.assertTrue(res["needs_human_review"])

    def test_scenario_4_human_correction_and_analytics(self):
        self._index_core_docs()
        sim_state = {
            "question": "Can I get a 100% hostel fee waiver if I win a hackathon?",
            "category": "Scholarships",
            "keywords": ["hostel", "fee", "waiver", "hackathon"],
            "entities": ["100%"],
            "intent": "Check hostel fee waiver eligibility",
            "draft_answer": "Yes, hackathon winners get 100% hostel waiver.",
            "citations": [{"document_name": "Scholarship_Policy_2025.pdf", "page_number": 1}],
            "retrieved_evidence": [],
            "verification_status": "NEEDS HUMAN REVIEW",
            "verification_reason": "Unsupported claim detected.",
            "conflicts": [],
            "unsupported_claims": ["100% hostel waiver"],
            "agent_trace": [
                {"agent": "Agent 3: Review & Verification", "status": "FLAGGED", "summary": "Unsupported claim", "duration_ms": 5.0}
            ],
        }
        qid = self.db.save_query(sim_state)
        self.assertEqual(len(self.db.get_pending_reviews()), 1)

        corrected = "No, the Scholarship Policy only covers a 50% tuition waiver for top 5% merit students (CGPA >= 9.0)."
        final_status = self.db.submit_human_review(
            qid, "EDIT_AND_APPROVE", corrected, "Corrected unsupported claim."
        )
        self.assertEqual(final_status, "APPROVED")
        self.assertEqual(len(self.db.get_pending_reviews()), 0)

        history = self.db.get_review_history()
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["original_response"], sim_state["draft_answer"])
        self.assertEqual(history[0]["corrected_response"], corrected)
        self.assertEqual(history[0]["reviewer_comments"], "Corrected unsupported claim.")

        self.db.save_feedback(qid, "helpful")
        analytics = self.db.get_analytics()
        self.assertEqual(analytics["total_queries"], 1)
        self.assertEqual(analytics["feedback_distribution"][0]["student_feedback"], "helpful")

    def test_numeric_conflicts_ignore_unrelated_scholarship_attendance(self):
        agent = PolicyResearchAgent(vector_store=None)
        passages = [
            {
                "document_name": "Academic_Handbook_2025.pdf",
                "doc_date": "01 January 2025",
                "page_number": 1,
                "text": "Maintain a minimum of 75% attendance to be eligible to appear for End-Semester Examinations.",
            },
            {
                "document_name": "Circular_Attendance_Jan2025.pdf",
                "doc_date": "10 January 2025",
                "page_number": 1,
                "text": "The minimum attendance required to appear for End-Semester Examinations is 75%.",
            },
            {
                "document_name": "Circular_Attendance_Mar2025.pdf",
                "doc_date": "15 March 2025",
                "page_number": 1,
                "text": "The minimum attendance required to appear for End-Semester Examinations is revised to 80%.",
            },
            {
                "document_name": "Scholarship_Policy_2025.pdf",
                "doc_date": "20 January 2025",
                "page_number": 1,
                "text": "Scholarship holders must maintain at least 85% attendance during the award period.",
            },
        ]
        conflicts = agent._detect_numeric_conflicts(
            passages,
            ["attendance", "examinations", "appear"],
            "minimum attendance required to appear for examinations",
        )
        self.assertTrue(conflicts)
        self.assertNotIn("Scholarship_Policy_2025.pdf", str(conflicts))
        self.assertIn("Circular_Attendance_Mar2025.pdf", str(conflicts))

    def test_verifier_rejects_citation_with_wrong_page_or_quote(self):
        reviewer = ReviewVerificationAgent()
        state = {
            "has_sufficient_evidence": True,
            "research_mode": "extractive",
            "conflicts": [],
            "draft_answer": "The requirement is 75%.",
            "citations": [{
                "document_name": "Academic_Handbook_2025.pdf",
                "page_number": 2,
                "quote": "The requirement is 75%.",
            }],
            "retrieved_evidence": [{
                "document_name": "Academic_Handbook_2025.pdf",
                "page_number": 1,
                "text": "The minimum attendance is 75%.",
            }],
        }
        with patch("agents.verification_agent.get_gemini_llm", return_value=None):
            result = reviewer.run(state)
        self.assertEqual(result["verification_status"], "NEEDS HUMAN REVIEW")
        self.assertTrue(result["unsupported_claims"])

    def test_verifier_rejects_unsupported_text_with_valid_citation(self):
        reviewer = ReviewVerificationAgent()
        state = {
            "has_sufficient_evidence": True,
            "research_mode": "extractive",
            "conflicts": [],
            "draft_answer": (
                "According to **Academic_Handbook_2025.pdf** (Page 1, General Policy):\n"
                "> The minimum attendance is 99%."
            ),
            "citations": [{
                "document_name": "Academic_Handbook_2025.pdf",
                "page_number": 1,
                "quote": "The minimum attendance is 75%.",
            }],
            "retrieved_evidence": [{
                "document_name": "Academic_Handbook_2025.pdf",
                "page_number": 1,
                "text": "The minimum attendance is 75%.",
            }],
        }
        with patch("agents.verification_agent.get_gemini_llm", return_value=None):
            result = reviewer.run(state)
        self.assertEqual(result["verification_status"], "NEEDS HUMAN REVIEW")
        self.assertTrue(result["unsupported_claims"])

    def test_langgraph_review_route_flags_unsupported_demo_draft(self):
        self._index_core_docs()
        graph = HelpdeskGraph(self.vs)
        question = "Can I get a 100% hostel fee waiver if I win a hackathon?"
        with (
            patch("agents.classification_agent.get_gemini_llm", return_value=None),
            patch("agents.research_agent.get_gemini_llm", return_value=None),
            patch("agents.verification_agent.get_gemini_llm", return_value=None),
        ):
            classification = graph.classifier.run({
                "question": question,
                "agent_trace": [],
            })
            research = graph.researcher.run(classification)
            source = research["retrieved_evidence"][0]
            result = graph.review_draft({
                **research,
                "draft_answer": (
                    "Hackathon winners receive a 100% hostel fee waiver."
                ),
                "citations": [{
                    "document_name": source["document_name"],
                    "page_number": source["page_number"],
                    "section": source["section"],
                    "doc_date": source.get("doc_date", ""),
                    "quote": "Hackathon winners receive a 100% hostel fee waiver.",
                }],
                "has_sufficient_evidence": True,
                "research_mode": "extractive",
            })
        self.assertEqual(result["verification_status"], "NEEDS HUMAN REVIEW")
        self.assertTrue(result["needs_human_review"])
        self.assertEqual(result["agent_trace"][-1]["status"], "FLAGGED")

    def test_rejected_review_is_removed_from_pending_queue(self):
        state = {
            "question": "Can I receive a fee waiver for winning a hackathon?",
            "draft_answer": "Yes, winning a hackathon gives a full waiver.",
            "verification_status": "NEEDS HUMAN REVIEW",
        }
        query_id = self.db.save_query(state)
        self.assertEqual(len(self.db.get_pending_reviews()), 1)
        self.db.submit_human_review(
            query_id, "REJECT", state["draft_answer"], "The claim is unsupported."
        )
        self.assertEqual(self.db.get_pending_reviews(), [])

    def test_review_action_validation(self):
        query_id = self.db.save_query({"question": "test", "draft_answer": "answer"})
        with self.assertRaisesRegex(ValueError, "Unsupported review action"):
            self.db.submit_human_review(query_id, "INVALID", "answer", "")
        with self.assertRaisesRegex(ValueError, "was not found"):
            self.db.submit_human_review(9999, "APPROVE", "answer", "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
