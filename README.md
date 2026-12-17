# StudyBuddy – Hybrid Search & Ranked RAG Study Assistant 📚

### A Multi-Question, Document-Grounded Study Buddy with BM25 + Vector Retrieval (RRF) and 2nd-Stage Reranking

**StudyBuddy** is an AI-powered study assistant built with **FastAPI**, **ChromaDB**, **Okapi BM25**, and **2nd-Stage Reranking** that answers questions strictly from your own uploaded study notes with `[filename, p. X]` citations.

Unlike basic single-question RAG chatbots, StudyBuddy combines **Hybrid Search (Dense Vectors + Sparse BM25 via Reciprocal Rank Fusion)**, a **2nd-Stage Cross-Encoder / Multi-Signal Reranker**, **Multi-Question Decomposition**, an interactive **Ranking Score Inspector**, and **Study Modes** (Quizzes, Flashcards, Topic Summaries) inside a zero-build Web UI supporting both **Local Ollama (offline)** and **Google Gemini API**.

---

## 📌 Project Overview

Students working with lengthy lecture notes, textbooks, and study PDFs often face two problems:
1. **Keyword search misses paraphrased concepts**, while **vector-only search can miss exact syntax, acronyms, or definitions** (such as `BCNF`, `ACID`, or `struct` syntax).
2. **Standard RAG pipelines are opaque and single-query**: they silently inject chunks without showing why a source ranked #1, and fail when a student pastes multiple exam questions at once.

StudyBuddy solves this with an end-to-end transparent retrieval and study pipeline:

- Multi-format document ingestion (`.pdf`, `.docx`, `.txt`, `.md`).
- Boundary-aware overlapping chunking with page/section tracking.
- Dual retrieval: **Dense Vector Search (ChromaDB)** + **Sparse Lexical Search (Okapi BM25)**.
- **Weighted Reciprocal Rank Fusion (RRF)** combining semantic and keyword ranks.
- **2nd-Stage Reranking** (Neural Cross-Encoder, LLM-as-Reranker, or Multi-Signal Cross-Scorer) + **Jaccard near-duplicate suppression**.
- **Multi-Question Decomposition** running independent Hybrid Search + Reranking per sub-question.
- **Interactive Ranking Score Inspector** & **Hybrid Search Lab** (works even without calling an LLM).
- **Grounded Study Modes**: Multiple-Choice Quiz Generator, Flip Flashcards, and Topic Summaries.
- **Dual AI Provider Support**: Local **Ollama** (offline/free) and **Google Gemini API**, configurable directly from the Web UI.

---

## 🎯 Objectives

- Build a strictly note-grounded Question & Answering system that cites `[filename, p. X]` and refuses to hallucinate outside uploaded notes.
- Support multiple study document formats grouped by **Subject**.
- Combine semantic **Dense Vector Search** and lexical **BM25 Search** using **Reciprocal Rank Fusion (RRF)**.
- Apply a **2nd-Stage Reranker** to re-score `(question, chunk)` relevance, filter low-confidence hits, and deduplicate overlapping chunks.
- Support **asking multiple questions at once** (numbered lists, inline multi-question prompts, or separate question boxes) with independent retrieval per question.
- Expose every retrieval and ranking score (`Dense`, `BM25`, `RRF`, `Rerank`, and matched terms) directly in the Web UI.
- Provide interactive **Quiz**, **Flashcards**, and **Topic Summary** generators grounded in the indexed notes.

---

## 📄 Supported Document Formats

| **Format** | **Extractor** | **Page / Section Tracking** |
|---|---|---|
| **PDF** (`.pdf`) | `pypdf` | Preserves actual PDF page numbers (`p. 1`, `p. 2`, ...) |
| **Word** (`.docx`) | `python-docx` | Extracts paragraphs and tables into logical sections |
| **Markdown** (`.md`, `.markdown`) | Built-in section splitter | Splits on Markdown headings (`#`–`######`) and size bounds |
| **Plain Text** (`.txt`) | Built-in section splitter | Splits long text into ~2,400-char logical sections |

---

## 🏗️ System Architecture

StudyBuddy separates **Offline Document Indexing** from **Online Multi-Question Retrieval, Reranking & Generation**.

### 1. Document Ingestion & Dual-Index Construction

1. **Upload:** User uploads one or more files tagged with a **Subject** via the Web UI (`POST /api/upload`).
2. **Extract:** Text is extracted page-by-page (or section-by-section for `.txt`/`.md`/`.docx`). Scanned image-only PDFs without embedded text are rejected cleanly with a clear message.
3. **Chunk:** Boundary-aware sliding-window chunker splits text into overlapping chunks (`CHUNK_SIZE=1200`, `CHUNK_OVERLAP=200`), preferring sentence/word boundaries.
4. **Embed:** Generates 768-dimensional vectors using **Gemini (`gemini-embedding-001`)**, **Ollama (`nomic-embed-text`)**, or the built-in **768-dim local n-gram hash fallback** (`local-hash-768`).
5. **Persist:**
   - Vectors + metadata (`doc_id`, `subject`, `filename`, `page`, `part`) are saved in **ChromaDB** (`data/chroma/`).
   - Document metadata, raw chunk text (for BM25), and saved UI settings are persisted in **SQLite** (`data/studybuddy.db`).

### 2. Online Multi-Question Retrieval, Ranking & Answering

When a student submits 1 or multiple questions (`POST /api/chat`):

1. **Decompose:** `query_decomposer.py` splits numbered lists, multi-line prompts, multiple `?` sentences, or compound clauses into individual sub-questions (up to 8 per turn).
2. **Dual Retrieval (Stage 1 — per sub-question):**
   - **Dense Vector Search:** Embeds the sub-question and fetches `CANDIDATE_K=15` nearest chunks from ChromaDB (filtered by `subject` if selected).
   - **Sparse Keyword Search:** `BM25Index` scores all subject chunks using Okapi BM25 and fetches the top `CANDIDATE_K=15` keyword matches along with `matched_terms`.
3. **Rank Fusion (Stage 2):** `fuse_rrf()` merges dense and sparse candidate lists using **Weighted Reciprocal Rank Fusion** (`RRF_K=60`).
4. **Reranking & Filtering (Stage 3):** `rerank_candidates()` re-scores the fused candidates, drops chunks below `MIN_RERANK_SCORE=0.15`, suppresses near-duplicate overlapping chunks (`Jaccard > 0.78`), and selects the final `TOP_K=5` chunks.
5. **Grounded Generation:** Formats the ranked excerpts with `[filename, p. X]` labels and recent conversation history, then calls the active LLM (**Ollama** or **Gemini**) with strict grounding instructions.
6. **UI Inspection:** Returns per-question answers alongside the full **Ranking Score Inspector** breakdown.

---

## 🧠 Retrieval & Ranking Pipeline

### 1. Embedding Layer (`app/embeddings.py`)

StudyBuddy supports three embedding backends seamlessly:

| **Backend** | **Model / Method** | **Dimension** | **When Used** |
|---|---|---|---|
| **Google Gemini** | `gemini-embedding-001` (batched, 50/call) | `768` | When `LLM_PROVIDER=gemini` |
| **Local Ollama** | `nomic-embed-text` via `/api/embed` | Model-dependent | When `LLM_PROVIDER=ollama` and model is pulled |
| **Offline Hash Fallback** | Signed `blake2b` feature hashing (unigrams, bigrams, char 3-grams) | `768` | Automatic fallback when offline or no embedding model is pulled |

### 2. Sparse Lexical Retrieval — Okapi BM25 (`app/bm25.py`)

Pure-Python Okapi BM25 (`k1 = 1.5`, `b = 0.75`) over SQLite-backed chunks with stopword removal and smoothed IDF:

$$\text{IDF}(t) = \ln\left(1 + \frac{N - n(t) + 0.5}{n(t) + 0.5}\right)$$

$$\text{BM25}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{f(t, D) \cdot (k_1 + 1)}{f(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

BM25 excels at exact technical terms, function names, keywords, and definitions, and records `matched_terms` for display in the Ranking Inspector.

### 3. Hybrid Search — Weighted Reciprocal Rank Fusion (`app/hybrid_search.py`)

Dense cosine similarities and BM25 scores live on different scales. **Reciprocal Rank Fusion (RRF)** combines their *ranks* rather than raw scores:

$$\text{RRF}(d) = \frac{w_{\text{dense}}}{k + r_{\text{dense}}(d)} + \frac{w_{\text{bm25}}}{k + r_{\text{bm25}}(d)}$$

Where:
- $k = 60$ (`RRF_K`, tunable in UI Settings).
- $w_{\text{dense}}, w_{\text{bm25}}$ default to `1.0` (tunable in UI Settings).
- $r_{\text{dense}}(d)$ and $r_{\text{bm25}}(d)$ are 1-based ranks from ChromaDB and BM25 (missing terms contribute `0`).

### 4. 2nd-Stage Reranking & MMR Deduplication (`app/reranker.py`)

StudyBuddy supports four reranker modes selectable in the UI:

| **Mode** | **Mechanism** |
|---|---|
| `auto` *(default)* | Uses `cross-encoder/ms-marco-MiniLM-L-6-v2` if `sentence-transformers` is installed; otherwise uses `feature` |
| `feature` | Deterministic multi-signal cross-scorer combining RRF, Dense, BM25, term coverage, bigram proximity, exact phrase match, and dual-retriever agreement |
| `llm` | Prompts the active LLM (Ollama or Gemini) to score each `(query, chunk)` pair `0–10` in a single batch |
| `cross-encoder` | Local neural `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")` blended with RRF prior |

**Offline Multi-Signal Cross-Score Formula (`hybrid-cross-feature`):**

$$\text{Score} = 0.34\,\text{RRF}_{\text{norm}} + 0.20\,\text{Dense} + 0.16\,\text{BM25}_{\text{norm}} + 0.16\,\text{Coverage} + 0.08\,\text{Bigram} + 0.03\,\text{Phrase} + 0.03\,\text{DualSource}$$

Candidates below `MIN_RERANK_SCORE` (`0.15`) are filtered out, and overlapping chunks with token Jaccard similarity $> 0.78$ are suppressed so diverse pages reach the prompt.

---

## 💡 Key Features Beyond Basic RAG

1. **Multi-Question Decomposition (`app/query_decomposer.py`, `app/rag.py`)**
   - Handles single questions, pasted numbered/bulleted exam questions, multiple `?` sentences, or the UI's **Separate Question Boxes** builder.
   - Each sub-question executes its own retrieval + reranking pass so evidence stays focused.
2. **Ranking Score Inspector & Hybrid Search Lab (`static/app.js`)**
   - Expandable **Ranking Inspector** beneath every answer shows Final Rank, Rerank score, RRF score/rank, Dense score/rank, BM25 score/rank, retrieval provenance (`dense + bm25`), and matched terms.
   - **Hybrid Search Lab** tab tests retrieval and ranking live without spending LLM tokens.
3. **Grounded Study Modes (`app/study_modes.py`)**
   - **Interactive Quiz:** Generates 4-option MCQs with instant grading, explanations, and `[filename, p. X]` citations.
   - **Flip Flashcards:** Click-to-flip concept/definition cards grounded in your notes.
   - **Topic Summary:** Structured Core Overview, Key Concepts, and Exam/Interview Takeaways with citations.
4. **UI-First Configuration (`app/db.py`, `app/main.py`)**
   - Switch between **Local Ollama** and **Google Gemini API**, tune `Top-K`, `Candidate K`, `RRF k`, weights, reranker mode, and re-index documents right from the **Settings** modal.

---

## ✂️ Document Chunking Configuration

| **Parameter** | **Default** | **Behavior** |
|---|---|---|
| `CHUNK_SIZE` | `1200` chars | Maximum chunk length |
| `CHUNK_OVERLAP` | `200` chars | Sliding overlap between consecutive chunks |
| Boundary Strategy | Sentence / Word aware | Searches `[65%, 100%]` window for `. `, `? `, `! `, `; `, `\n`, or space |
| Metadata Stored | `doc_id`, `subject`, `filename`, `page`, `part` | Enables subject filtering and exact page citations |

---

## 🛠️ Technology Stack

| **Category** | **Technologies** |
|---|---|
| Language | Python 3.11+ |
| Web Framework | FastAPI, Uvicorn |
| Vector Database | ChromaDB (`0.5.23`, cosine HNSW) |
| Sparse Retrieval | Custom Okapi BM25 (`app/bm25.py`) |
| Relational Storage | SQLite (`documents`, `chunks`, `app_settings`) |
| AI Providers | Google Gemini (`google-genai`), Local Ollama (`httpx`) |
| Optional Neural Reranker | `sentence-transformers` (`ms-marco-MiniLM-L-6-v2`) |
| Document Parsing | `pypdf`, `python-docx` |
| Frontend | Vanilla HTML, CSS, JavaScript (Dark/Light theme, zero build step) |
| Testing | `pytest` (11 offline unit & route integration tests) |

---

## 📁 Project Structure

```text
studybuddy/
├── run.py                      # Uvicorn launcher (http://127.0.0.1:8000)
├── requirements.txt            # Core dependencies
├── requirements-reranker.txt   # Optional neural Cross-Encoder support
├── .env.example                # Environment variable template
├── .gitignore                  # Excludes .venv, .env, data/, caches
├── README.md
│
├── app/
│   ├── __init__.py
│   ├── config.py               # Env + runtime UI settings loader
│   ├── retry.py                # Exponential backoff for transient 429/5xx/network errors
│   ├── document_extractor.py   # Multi-format text extraction (.pdf, .docx, .txt, .md)
│   ├── pdf_extractor.py        # Backwards-compatible extractor wrapper
│   ├── chunker.py              # Boundary-aware overlapping chunker
│   ├── embeddings.py           # Gemini, Ollama, and local-hash-768 embedder
│   ├── store.py                # ChromaDB vector store (dimension-partitioned)
│   ├── bm25.py                 # Pure-Python Okapi BM25 sparse retriever
│   ├── hybrid_search.py        # Dense + BM25 retrieval + Weighted RRF fusion
│   ├── reranker.py             # Cross-Encoder / LLM / Feature reranker + MMR dedup
│   ├── query_decomposer.py     # Multi-question splitting & smart decomposition
│   ├── llm.py                  # Unified Gemini + Ollama chat client + 404 model fallback
│   ├── rag.py                  # Single & multi-question grounded RAG orchestrator
│   ├── study_modes.py          # Grounded Quiz, Flashcards, and Summary generators
│   ├── db.py                   # SQLite persistence for docs, chunks, and settings
│   └── main.py                 # FastAPI application and routes
│
├── static/
│   ├── index.html              # Multi-tab StudyBuddy Web UI
│   ├── styles.css              # Responsive light/dark UI styling
│   └── app.js                  # Interactive upload, multi-Q chat, lab, study modes
│
└── tests/
    ├── test_basic.py           # Extraction, chunking, ChromaDB, SQLite, retry tests
    ├── test_hybrid_and_multiq.py # BM25, RRF, reranker, decomposer, multi-Q RAG tests
    └── test_api.py             # End-to-end FastAPI route & study mode tests
```

---

## 🚀 Running the Project

### Prerequisites

- **Python 3.11+**
- **Git**
- Either **Ollama** installed locally (for free offline mode) **or** a **Google Gemini API key**

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/studybuddy.git
cd studybuddy
```

### Step 2: Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```powershell
pip install -r requirements.txt
```

*(Optional — only if you want local neural Cross-Encoder reranking via `sentence-transformers`):*
```powershell
pip install -r requirements-reranker.txt
```

### Step 4: Configure Environment Variables (Optional)

```powershell
Copy-Item .env.example .env
```

You can edit `.env` **or** configure everything directly inside the Web UI **Settings** modal:
- **Ollama Mode (Default, Free & Local):**
  ```powershell
  ollama pull llama3.2
  ollama pull nomic-embed-text
  ```
- **Google Gemini Mode:** Select **Google Gemini API** in UI **Settings**, paste your `GEMINI_API_KEY`, and click **Save Settings**.

### Step 5: Start the Application

```powershell
python run.py
```

Open **http://127.0.0.1:8000** in your browser. Interactive FastAPI docs are also available at **http://127.0.0.1:8000/docs**.

---

## 🔌 API Endpoints

| **Method** | **Endpoint** | **Description** |
|---|---|---|
| `GET` | `/` | Serves the StudyBuddy Web UI |
| `GET` | `/health` | System status, indexed document/chunk counts, active provider & Ollama status |
| `GET` | `/api/settings` | Returns current retrieval, reranker, and provider settings (API key masked) |
| `POST` | `/api/settings` | Saves runtime settings from the UI Settings modal |
| `POST` | `/api/upload` | Uploads and indexes one or multiple `.pdf`, `.txt`, `.md`, or `.docx` files |
| `POST` | `/api/reindex` | Re-embeds all stored chunks using the currently active embedding provider |
| `GET` | `/api/documents` | Lists indexed documents (optional `?subject=` filter) |
| `GET` | `/api/subjects` | Lists distinct uploaded subjects |
| `DELETE` | `/api/documents/{doc_id}` | Deletes a document from disk, SQLite, and ChromaDB |
| `POST` | `/api/search` | Runs Hybrid Search + Reranking without LLM generation (Hybrid Search Lab) |
| `POST` | `/api/chat` | Decomposes 1 or multiple questions, retrieves & reranks per question, and answers |
| `POST` | `/api/study/quiz` | Generates grounded multiple-choice questions |
| `POST` | `/api/study/flashcards` | Generates grounded flip flashcards |
| `POST` | `/api/study/summary` | Generates a structured Markdown study summary with citations |

---

## 🧪 Running Offline Tests

All 11 unit and integration tests run offline without requiring a Gemini API key or a running Ollama server:

```powershell
python -m pytest tests -v
```

Test coverage includes:
- Boundary-aware chunking & multi-format extraction ([test_basic.py](tests/test_basic.py))
- Okapi BM25 ranking, Weighted RRF fusion, Reranker deduplication, Multi-Question decomposition, and independent per-question RAG retrieval ([test_hybrid_and_multiq.py](tests/test_hybrid_and_multiq.py))
- End-to-end upload, search, multi-question chat, quiz/flashcard/summary routes, and deletion ([test_api.py](tests/test_api.py))

---

## ⚠️ Limitations

- **Scanned PDFs:** Image-only scanned PDFs require OCR before indexing (not included in this version).
- **No Automated Benchmark Dataset Yet:** Retrieval quality is inspectable live via the **Hybrid Search Lab** and **Ranking Score Inspector**, while a formal `Hit@K` / `MRR@K` benchmark suite is planned for future work.
- **LLM Dependency for Answer Generation:** While retrieval, BM25, local hash embeddings, and the Hybrid Search Lab work completely offline, natural-language answer, quiz, and summary generation require either a running **Ollama** model or a valid **Gemini API** key.

---

## 🔐 Security Considerations

- `.env` and `data/` (containing `studybuddy.db` and uploaded notes) are excluded in `.gitignore` so API keys and personal study files are never committed to GitHub.
- `GET /api/settings` returns `has_gemini_api_key: true/false` and never exposes the saved API key back to the browser.
- Uploaded files are stored with a unique UUID prefix so files with identical names cannot silently overwrite each other.

---

## 🔮 Future Enhancements

- OCR support (`pytesseract` / PaddleOCR) for scanned handwritten notes and image-based PDFs.
- Automated retrieval evaluation suite (`Hit@1`, `Hit@3`, `MRR@K`) comparing Vector-only vs. BM25 vs. Hybrid + Reranker.
- Claim-level citation verification to score faithfulness of every generated sentence against its cited excerpt.
- User authentication and per-user study progress / quiz history tracking.

---

*Built with Python, FastAPI, ChromaDB, Okapi BM25, SQLite, Gemini / Ollama, and vanilla HTML/CSS/JS.*
