# 🎓 Campus Policy Helpdesk – Multi-Agent RAG System

An intelligent college helpdesk built with **LangGraph**, **LangChain**, **Google Gemini**, **ChromaDB**, **Sentence Transformers**, **PyPDF**, **SQLite**, and **Streamlit**.

## 🏗️ Architecture

```
Student Question
   │
   ▼
[Agent 1: Query Classification Agent]  ──▶ Category, Keywords, Entities, Intent
   │
   ▼
[Agent 2: Policy Research Agent]       ──▶ ChromaDB Semantic Search + Grounded Answer + Citations + Conflict Detection
   │
   ▼
[Agent 3: Review & Verification Agent] ──▶ Claim & Citation Audit + Contradiction Check
   │
   ├── (APPROVED) ───────────────▶ Delivered to Student
   └── (NEEDS HUMAN REVIEW / REJECTED) ─▶ Human Review Dashboard (Approve / Edit / Reject / Escalate)
```

## 📁 Project Structure

```
campus_policy_helpdesk/
├── app.py                        # 4-page Streamlit UI (Student, Admin, Human Review, Analytics)
├── config.py                     # Environment & path configuration
├── requirements.txt              # Python dependencies
├── .env.example                  # Template for GOOGLE_API_KEY
├── database/
│   └── db_manager.py             # SQLite persistence (queries, reviews, feedback, documents, agent_logs)
├── rag/
│   ├── pdf_processor.py          # PyPDF page-aware text & date extraction + chunking
│   └── vector_store.py           # ChromaDB + SentenceTransformers vector store
├── agents/
│   ├── state.py                  # Shared LangGraph TypedDict state
│   ├── llm_utils.py              # Gemini LLM wrapper via environment variable
│   ├── classification_agent.py   # Agent 1
│   ├── research_agent.py         # Agent 2
│   ├── verification_agent.py     # Agent 3
│   └── graph.py                  # LangGraph StateGraph with conditional edges
├── scripts/
│   └── generate_sample_pdfs.py   # Generates 6 sample college policy PDFs
└── sample_docs/                  # Generated sample PDFs for testing
```

## ⚙️ Setup Instructions

1. **Navigate to the project directory:**
   ```bash
   cd campus_policy_helpdesk
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```bash
   copy .env.example .env
   ```
   Edit `.env` and set your `GOOGLE_API_KEY` (get one from [Google AI Studio](https://aistudio.google.com/app/apikey)).

4. **Generate sample PDFs (optional — also available via UI button):**
   ```bash
   python scripts/generate_sample_pdfs.py
   ```

5. **Run the application:**
   ```bash
   streamlit run app.py
   ```

## 🚀 Push to GitHub

Create an empty repository on GitHub (do not initialize it with a README, license, or .gitignore), then run these commands from the project directory:

```powershell
git init -b main
git add .
git commit -m "Initial project import"
git remote add origin https://github.com/<USERNAME>/<REPOSITORY>.git
git push -u origin main
```

`.env`, local databases, and ChromaDB data are excluded by `.gitignore`. Keep API keys out of commits; configure `GOOGLE_API_KEY` locally after cloning.

## 🧪 Demonstration Scenarios

1. **Normal Policy Query:** Load core sample PDFs and ask *"What is the minimum attendance required to appear for examinations?"* → Approved with handbook & circular citations.
2. **Conflicting Circulars:** Click *"Load ALL Sample PDFs (With Conflicting Circulars)"* in Admin Dashboard and ask the attendance question → Retrieves both Jan 2025 (75%) and Mar 2025 (80%) circulars, detects the conflict, and escalates to Human Review.
3. **Missing Information:** Ask *"Will I receive a scholarship if my family income is above the limit specified in the handbook?"* → Responds with the required insufficient-information message and escalates to Human Review.
4. **Human Correction:** Use the Human Review Dashboard (or *"Demo Scenario 4"* button) to edit an unsupported answer, add reviewer comments, and approve it; both original and corrected responses are stored in SQLite.
