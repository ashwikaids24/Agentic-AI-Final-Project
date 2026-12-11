"""
Campus Policy Helpdesk – Multi-Agent RAG System
Streamlit Application with 4 Dashboards:
1. Student Dashboard
2. Admin Dashboard
3. Human Review Dashboard
4. Analytics Dashboard
"""

import os
import re
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import plotly.express as px
import streamlit as st

from agents.graph import HelpdeskGraph
from config import CATEGORIES, SAMPLE_DOCS_DIR, UPLOAD_DIR, get_google_api_key
from database.db_manager import DatabaseManager
from rag.vector_store import VectorStoreManager
from scripts.generate_sample_pdfs import generate_all

st.set_page_config(
    page_title="Campus Policy Helpdesk – Multi-Agent RAG",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .status-approved {
        background-color: #e6f4ea; color: #137333; padding: 4px 10px;
        border-radius: 12px; font-weight: 600; font-size: 0.85rem;
    }
    .status-review {
        background-color: #fef7e0; color: #b06000; padding: 4px 10px;
        border-radius: 12px; font-weight: 600; font-size: 0.85rem;
    }
    .status-rejected {
        background-color: #fce8e6; color: #c5221f; padding: 4px 10px;
        border-radius: 12px; font-weight: 600; font-size: 0.85rem;
    }
    .status-escalated {
        background-color: #f3e8fd; color: #7627bb; padding: 4px 10px;
        border-radius: 12px; font-weight: 600; font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_services():
    db = DatabaseManager()
    vs = VectorStoreManager()
    graph = HelpdeskGraph(vs)
    return db, vs, graph


db, vs, helpdesk_graph = get_services()


def status_badge(status: str) -> str:
    s = (status or "").upper()
    if s == "APPROVED":
        return '<span class="status-approved">✅ APPROVED</span>'
    if s == "REJECTED":
        return '<span class="status-rejected">❌ REJECTED</span>'
    if s == "ESCALATED":
        return '<span class="status-escalated">🚨 ESCALATED</span>'
    return '<span class="status-review">⚠️ NEEDS HUMAN REVIEW</span>'


def index_pdf_file(file_path: Path, filename: str):
    doc_id = vs.processor.compute_doc_id(filename)
    previous = next(
        (doc for doc in db.list_documents() if doc["doc_id"] == doc_id),
        None,
    )
    meta = vs.index_pdf(file_path, filename)
    db.upsert_document(
        doc_id=meta["doc_id"],
        filename=meta["filename"],
        file_path=str(file_path),
        num_pages=meta["num_pages"],
        num_chunks=meta["num_chunks"],
        doc_date=meta.get("doc_date", ""),
        status="INDEXED",
    )
    if previous and Path(previous["file_path"]) != file_path:
        old_path = Path(previous["file_path"])
        if old_path.parent.resolve() == UPLOAD_DIR.resolve() and old_path.is_file():
            old_path.unlink()
    return meta


def delete_indexed_document(doc):
    vs.delete_document(doc["doc_id"])
    db.delete_document(doc["doc_id"])
    file_path = Path(doc["file_path"])
    if file_path.parent.resolve() == UPLOAD_DIR.resolve() and file_path.is_file():
        file_path.unlink()


def load_sample_documents(include_conflicts: bool):
    sample_files = generate_all(SAMPLE_DOCS_DIR)
    conflict_name = "Circular_Attendance_Mar2025.pdf"
    if not include_conflicts:
        conflicting = next(
            (doc for doc in db.list_documents() if doc["filename"] == conflict_name),
            None,
        )
        if conflicting:
            delete_indexed_document(conflicting)
    for file_path in sample_files:
        if include_conflicts or file_path.name != conflict_name:
            index_pdf_file(file_path, file_path.name)
    return len(sample_files) if include_conflicts else len(sample_files) - 1


def run_student_query(question: str, category_hint: str | None):
    hint = None if category_hint in (None, "Auto-detect") else category_hint
    try:
        result = helpdesk_graph.ask(question, hint)
    except Exception as error:
        result = {
            "question": question,
            "category": hint or "Other",
            "draft_answer": "The assistant could not complete this query. It has been sent for human review.",
            "verification_status": "NEEDS HUMAN REVIEW",
            "verification_reason": "The agent workflow failed: {}.".format(type(error).__name__),
            "needs_human_review": True,
            "agent_trace": [{
                "agent": "LangGraph Workflow",
                "status": "ERROR",
                "summary": str(error),
                "duration_ms": 0.0,
            }],
        }
    query_id = db.save_query(result)
    result["query_id"] = query_id
    return result


# ── Sidebar Navigation ───────────────────────────────────────────────────────
with st.sidebar:
    st.title("🎓 Campus Helpdesk")
    st.caption("Multi-Agent RAG · LangGraph + ChromaDB")

    page = st.radio(
        "Navigation",
        [
            "🎓 Student Dashboard",
            "🛠️ Admin Dashboard",
            "🧑‍⚖️ Human Review Dashboard",
            "📊 Analytics Dashboard",
        ],
    )

    st.divider()
    api_key_input = st.text_input(
        "Google Gemini API Key (optional override)",
        type="password",
        value="",
        placeholder="Uses GOOGLE_API_KEY from .env",
    )
    if api_key_input.strip():
        os.environ["GOOGLE_API_KEY"] = api_key_input.strip()

    if get_google_api_key():
        st.success("Gemini API: Configured")
    else:
        st.info("Gemini API key not set — running in extractive fallback mode. Set GOOGLE_API_KEY in .env for full LLM reasoning.")

    st.divider()
    docs_count = len(db.list_documents())
    chunks_count = vs.total_chunks()
    pending_count = len(db.get_pending_reviews())
    st.metric("Indexed PDFs", docs_count)
    st.metric("Vector Chunks", chunks_count)
    st.metric("Pending Human Reviews", pending_count)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: STUDENT DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "🎓 Student Dashboard":
    st.title("🎓 Student Policy Helpdesk")
    st.markdown(
        "Ask questions about **Attendance, Examinations, Library, Scholarships, or Campus Policies**. "
        "Every answer is researched from official PDFs and audited by our Verification Agent."
    )

    if vs.total_chunks() == 0:
        st.warning("No policy PDFs are indexed yet. Load the built-in sample documents or upload PDFs in the Admin Dashboard.")
        if st.button("📚 Load Sample Policy PDFs Now", type="primary"):
            try:
                with st.spinner("Generating and indexing sample policy PDFs..."):
                    load_sample_documents(include_conflicts=False)
                st.success("Loaded five core sample PDFs. Add the March circular in Admin to test policy conflicts.")
                st.rerun()
            except Exception as error:
                st.error("Could not index sample PDFs: {}".format(error))

    col_cat, col_info = st.columns([1, 2])
    with col_cat:
        selected_cat = st.selectbox("Category Selection", ["Auto-detect"] + CATEGORIES)

    st.markdown("**💡 Suggested Questions:**")
    suggested = [
        "What is the minimum attendance required to appear for examinations?",
        "How many books can an undergraduate borrow and what is the overdue fine?",
        "What is the fee and deadline for examination revaluation?",
        "Will I receive a scholarship if my family income is above the limit specified in the handbook?",
    ]
    s_cols = st.columns(2)
    triggered_q = None
    for idx, sq in enumerate(suggested):
        with s_cols[idx % 2]:
            if st.button(sq, key=f"sug_{idx}", use_container_width=True):
                triggered_q = sq

    if "student_messages" not in st.session_state:
        st.session_state.student_messages = []

    user_q = st.chat_input("Ask a question about college policies...")
    active_q = triggered_q or user_q

    if active_q:
        st.session_state.student_messages.append({"role": "user", "content": active_q})
        with st.spinner("🤖 Running 3-Agent LangGraph Pipeline (Classify → Research → Verify)..."):
            res = run_student_query(active_q, selected_cat)
        if res.get("verification_status") == "NEEDS HUMAN REVIEW" and res.get("agent_trace", [{}])[0].get("status") == "ERROR":
            st.error(res.get("verification_reason", "The query could not be processed."))
        st.session_state.student_messages.append({"role": "assistant", "result": res})

    for i, msg in enumerate(st.session_state.student_messages):
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(msg["content"])
        else:
            res = msg["result"]
            with st.chat_message("assistant"):
                st.markdown(status_badge(res.get("verification_status", "")), unsafe_allow_html=True)
                st.caption(
                    f"**Category:** {res.get('category')} | **Intent:** {res.get('intent')} | "
                    f"**Keywords:** {', '.join(res.get('keywords', []))}"
                )
                st.markdown(res.get("draft_answer", ""))

                if res.get("conflicts"):
                    st.error("⚠️ **Conflicting Policies Detected:**")
                    for c in res["conflicts"]:
                        st.markdown(
                            f"- {c.get('description')}  \n"
                            f"  • **{c.get('doc_a')}** (Date: {c.get('date_a', 'N/A')})  \n"
                            f"  • **{c.get('doc_b')}** (Date: {c.get('date_b', 'N/A')})"
                        )

                if res.get("needs_human_review"):
                    st.warning(f"🧑‍⚖️ **Verification Note:** {res.get('verification_reason', '')}")

                citations = res.get("citations", [])
                if citations:
                    with st.expander(f"📎 Citations ({len(citations)})"):
                        for c in citations:
                            st.markdown(
                                f"- **{c.get('document_name')}** | Page {c.get('page_number')} | "
                                f"{c.get('section', 'General')} | Date: {c.get('doc_date') or 'N/A'}"
                            )

                evidence = res.get("retrieved_evidence", [])
                if evidence:
                    with st.expander(f"🔍 Evidence Viewer ({len(evidence)} retrieved passages)"):
                        for idx_e, ev in enumerate(evidence, 1):
                            st.markdown(
                                f"**[{idx_e}] {ev['document_name']} (Page {ev['page_number']}, "
                                f"Date: {ev.get('doc_date') or 'N/A'}, Similarity: {ev['similarity']})**"
                            )
                            st.text(ev["text"])

                with st.expander("⚙️ Multi-Agent Execution Trace"):
                    for step in res.get("agent_trace", []):
                        st.markdown(f"- **{step['agent']}** [{step['status']}] ({step['duration_ms']} ms): {step['summary']}")

                qid = res.get("query_id")
                if qid:
                    fb1, fb2, _ = st.columns([1, 1, 5])
                    with fb1:
                        if st.button("👍 Helpful", key=f"fb_up_{qid}_{i}"):
                            db.save_feedback(qid, "helpful")
                            st.toast("Thanks for your feedback!")
                    with fb2:
                        if st.button("👎 Not Helpful", key=f"fb_down_{qid}_{i}"):
                            db.save_feedback(qid, "not_helpful")
                            st.toast("Feedback recorded.")

    st.divider()
    with st.expander("📜 Recent Query History (including Human-Reviewed Answers)"):
        history = db.get_queries(limit=15)
        if not history:
            st.info("No queries asked yet.")
        else:
            for h in history:
                st.markdown(
                    f"**Q#{h['id']} [{h['category']}]:** {h['question']} — "
                    f"{status_badge(h['verification_status'])}",
                    unsafe_allow_html=True,
                )
                st.markdown(f"> {h['final_answer'][:300]}{'...' if len(h['final_answer']) > 300 else ''}")
                if h.get("reviewer_comments"):
                    st.caption(f"🧑‍⚖️ Reviewer comment: {h['reviewer_comments']}")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: ADMIN DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🛠️ Admin Dashboard":
    st.title("🛠️ Admin Document & System Dashboard")

    analytics = db.get_analytics()
    status_counts = {r["verification_status"]: r["cnt"] for r in analytics["status_distribution"]}
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Student Queries", analytics["total_queries"])
    k2.metric("Approved Responses", status_counts.get("APPROVED", 0))
    k3.metric("Needs Human Review", status_counts.get("NEEDS HUMAN REVIEW", 0))
    k4.metric("Escalated / Rejected", status_counts.get("ESCALATED", 0) + status_counts.get("REJECTED", 0))

    st.divider()
    col_up, col_sample = st.columns([2, 1])

    with col_up:
        st.subheader("📤 Upload College Policy PDFs")
        uploaded_pdfs = st.file_uploader(
            "Select one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if uploaded_pdfs and st.button("Index Uploaded PDFs", type="primary"):
            indexed_count = 0
            with st.spinner("Extracting text, chunking, and embedding into ChromaDB..."):
                for uploaded_file in uploaded_pdfs:
                    filename = re.sub(
                        r"[^A-Za-z0-9._ -]", "_", Path(uploaded_file.name).name
                    ).strip(" .")
                    if not filename or not filename.lower().endswith(".pdf"):
                        st.error("Skipped an upload with an invalid PDF filename.")
                        continue
                    dest = UPLOAD_DIR / "{}_{}".format(uuid.uuid4().hex, filename)
                    try:
                        dest.write_bytes(uploaded_file.getvalue())
                        meta = index_pdf_file(dest, filename)
                        indexed_count += 1
                        st.success(
                            "Indexed **{}** ({} pages, {} chunks)".format(
                                meta["filename"], meta["num_pages"], meta["num_chunks"]
                            )
                        )
                    except Exception as error:
                        if dest.is_file():
                            dest.unlink()
                        st.error("Could not index {}: {}".format(filename, error))
            if indexed_count:
                st.rerun()

    with col_sample:
        st.subheader("🧪 Sample Policy PDFs")
        st.caption("Quickly load test documents for Scenarios 1–4.")
        if st.button("Load Core Sample PDFs (No Conflict)", use_container_width=True):
            try:
                load_sample_documents(include_conflicts=False)
                st.success("Core sample PDFs indexed; the conflicting March circular is removed.")
                st.rerun()
            except Exception as error:
                st.error("Could not index core sample PDFs: {}".format(error))

        if st.button("Load ALL Sample PDFs (With Conflicting Circulars)", use_container_width=True):
            try:
                load_sample_documents(include_conflicts=True)
                st.success("All six sample PDFs indexed, including both conflicting circulars.")
                st.rerun()
            except Exception as error:
                st.error("Could not index all sample PDFs: {}".format(error))

    st.divider()
    st.subheader("📚 Indexed Documents")
    docs = db.list_documents()
    if not docs:
        st.info("No documents indexed yet.")
    else:
        if st.button("🔄 Re-index All Documents"):
            try:
                with st.spinner("Re-indexing all documents in ChromaDB..."):
                    count = vs.reindex_all(docs)
                st.success(f"Re-indexed {count} documents ({vs.total_chunks()} total chunks).")
            except Exception as error:
                st.error("Could not re-index documents: {}".format(error))

        for doc in docs:
            c1, c2, c3, c4, c5 = st.columns([3, 1, 1, 2, 1])
            c1.markdown(f"**{doc['filename']}**")
            c2.caption(f"{doc['num_pages']} pages")
            c3.caption(f"{doc['num_chunks']} chunks")
            c4.caption(f"Date: {doc['doc_date'] or 'N/A'}")
            if c5.button("🗑️ Delete", key=f"del_{doc['doc_id']}"):
                try:
                    delete_indexed_document(doc)
                    st.success(f"Deleted {doc['filename']}")
                    st.rerun()
                except Exception as error:
                    st.error("Could not delete {}: {}".format(doc["filename"], error))

    st.divider()
    st.subheader("🤖 Recent Agent Activity")
    logs = db.get_agent_logs(limit=40)
    if logs:
        st.dataframe(pd.DataFrame(logs)[["query_id", "agent_name", "status", "duration_ms", "summary", "created_at"]], use_container_width=True)
    else:
        st.info("No agent activity recorded yet.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: HUMAN REVIEW DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🧑‍⚖️ Human Review Dashboard":
    st.title("🧑‍⚖️ Human-in-the-Loop Review Dashboard")
    st.markdown("Inspect flagged, contradictory, or unsupported AI responses and approve, edit, reject, or escalate them.")

    with st.expander("🧪 Demo Scenario 4: Simulate Unsupported AI Answer for Human Correction"):
        if st.button("Create Flagged Unsupported Query"):
            demo_question = "Can I get a 100% hostel fee waiver if I win a hackathon?"
            try:
                classification = helpdesk_graph.classifier.run({
                    "question": demo_question,
                    "agent_trace": [],
                })
                research = helpdesk_graph.researcher.run(classification)
                evidence = research.get("retrieved_evidence", [])
                if not evidence:
                    st.error("Index the sample scholarship PDF before running this demonstration.")
                else:
                    source = evidence[0]
                    demo_state = {
                        **research,
                        "draft_answer": (
                            "Yes, students winning national hackathons receive a "
                            "100% hostel fee waiver for two semesters."
                        ),
                        "citations": [{
                            "document_name": source["document_name"],
                            "page_number": source["page_number"],
                            "section": source["section"],
                            "doc_date": source.get("doc_date", ""),
                            "quote": (
                                "National hackathon winners receive a 100% hostel fee waiver."
                            ),
                        }],
                        "has_sufficient_evidence": True,
                        "research_mode": "extractive",
                    }
                    reviewed = helpdesk_graph.review_draft(demo_state)
                    qid = db.save_query(reviewed)
                    st.success(
                        f"Review Agent flagged the unsupported draft. Query #{qid} is in the queue."
                    )
                    st.rerun()
            except Exception as error:
                st.error("Could not run the unsupported-answer demonstration: {}".format(error))

    pending = db.get_pending_reviews()
    st.subheader(f"⏳ Pending Review Requests ({len(pending)})")

    if not pending:
        st.success("🎉 All flagged queries have been reviewed!")
    else:
        for item in pending:
            qid = item["id"]
            with st.container(border=True):
                st.markdown(
                    f"### Query #{qid} — {item['category']} "
                    f"{status_badge(item['verification_status'])}",
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Student Question:** {item['question']}")
                st.error(f"**Review Agent Flag Reason:** {item.get('verification_reason', 'N/A')}")

                if item.get("unsupported_claims"):
                    st.warning(f"**Unsupported Claims:** {', '.join(item['unsupported_claims'])}")

                if item.get("conflicts"):
                    st.warning("**Conflicting Circulars:**")
                    for c in item["conflicts"]:
                        st.markdown(f"- {c.get('description')} ({c.get('doc_a')} [{c.get('date_a')}] vs {c.get('doc_b')} [{c.get('date_b')}])")

                st.markdown("**Original AI-Generated Answer:**")
                st.info(item.get("original_answer", ""))

                with st.expander("📄 Supporting Passages & Citations"):
                    if item.get("citations"):
                        st.markdown("**Citations:**")
                        for cit in item["citations"]:
                            st.markdown(f"- {cit.get('document_name')} (Page {cit.get('page_number')}, Date: {cit.get('doc_date') or 'N/A'})")
                    if item.get("evidence"):
                        st.markdown("**Retrieved Passages:**")
                        for ev in item["evidence"]:
                            st.markdown(f"- **{ev.get('document_name')} p.{ev.get('page_number')}** (Date: {ev.get('doc_date') or 'N/A'})")
                            st.text(ev.get("text", ""))

                corrected_text = st.text_area(
                    "Edit / Correct Answer",
                    value=item.get("final_answer", ""),
                    key=f"edit_{qid}",
                    height=130,
                )
                comments = st.text_input(
                    "Reviewer Comments",
                    value=item.get("reviewer_comments", ""),
                    placeholder="Explain policy correction, circular precedence, or escalation note...",
                    key=f"comm_{qid}",
                )

                b1, b2, b3, b4 = st.columns(4)
                if b1.button("✅ Approve", key=f"app_{qid}", use_container_width=True):
                    db.submit_human_review(qid, "APPROVE", item.get("original_answer", ""), comments)
                    st.success(f"Query #{qid} approved!")
                    st.rerun()
                if b2.button("✏️ Edit & Approve", key=f"edapp_{qid}", type="primary", use_container_width=True):
                    db.submit_human_review(qid, "EDIT_AND_APPROVE", corrected_text, comments)
                    st.success(f"Query #{qid} corrected and approved!")
                    st.rerun()
                if b3.button("❌ Reject", key=f"rej_{qid}", use_container_width=True):
                    db.submit_human_review(qid, "REJECT", corrected_text, comments)
                    st.warning(f"Query #{qid} rejected.")
                    st.rerun()
                if b4.button("🚨 Escalate to Admin", key=f"esc_{qid}", use_container_width=True):
                    db.submit_human_review(qid, "ESCALATE", corrected_text, comments)
                    st.info(f"Query #{qid} escalated to college administration.")
                    st.rerun()

    st.divider()
    st.subheader("📚 Human Review & Correction History")
    rev_hist = db.get_review_history(limit=30)
    if rev_hist:
        st.dataframe(
            pd.DataFrame(rev_hist)[
                ["query_id", "question", "action", "final_status", "original_response", "corrected_response", "reviewer_comments", "reviewed_at"]
            ],
            use_container_width=True,
        )
    else:
        st.info("No human reviews recorded yet.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: ANALYTICS DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Analytics Dashboard":
    st.title("📊 Helpdesk Analytics Dashboard")
    analytics = db.get_analytics()
    status_map = {r["verification_status"]: r["cnt"] for r in analytics["status_distribution"]}

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Queries", analytics["total_queries"])
    m2.metric("Approved", status_map.get("APPROVED", 0))
    m3.metric("Needs Human Review", status_map.get("NEEDS HUMAN REVIEW", 0))
    m4.metric("Escalated / Rejected", status_map.get("ESCALATED", 0) + status_map.get("REJECTED", 0))

    if analytics["total_queries"] == 0:
        st.info("Ask a few questions in the Student Dashboard to populate analytics.")
    else:
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Category-wise Query Distribution")
            cat_df = pd.DataFrame(analytics["category_distribution"])
            if not cat_df.empty:
                fig_cat = px.bar(cat_df, x="category", y="cnt", color="category", labels={"cnt": "Queries", "category": "Category"})
                st.plotly_chart(fig_cat, use_container_width=True)

        with c_right:
            st.subheader("Approved vs Flagged / Escalated")
            st_df = pd.DataFrame(analytics["status_distribution"])
            if not st_df.empty:
                fig_st = px.pie(st_df, names="verification_status", values="cnt", hole=0.4)
                st.plotly_chart(fig_st, use_container_width=True)

        st.subheader("🔝 Most Frequently Asked Questions")
        faq_df = pd.DataFrame(analytics["top_faqs"])
        if not faq_df.empty:
            st.dataframe(faq_df.rename(columns={"question": "Question", "category": "Category", "cnt": "Count"}), use_container_width=True)

        st.subheader("⚡ Agent Performance Statistics")
        ag_df = pd.DataFrame(analytics["agent_stats"])
        if not ag_df.empty:
            st.dataframe(
                ag_df.rename(columns={"agent_name": "Agent", "runs": "Total Runs", "avg_ms": "Avg Latency (ms)", "flagged_count": "Flagged Count"}),
                use_container_width=True,
            )
