# RetrievalX AI — Experimental Advanced & Corrective RAG (CRAG)

A learning-friendly research repository for building, understanding, and evaluating **Baseline RAG → Hybrid + Reranked RAG → Corrective RAG (CRAG) → Agentic LangGraph RAG**.

## Philosophy

> **Research → Prototype → Evaluate → Optimize → Productize**

All initial experimentation lives in clean, step-by-step Jupyter Notebooks with minimal abstractions so you can inspect every chunk, score, grade, and decision before moving reusable components into `src/`.

## Directory Structure

```text
retrievalx-ai/
├── data/
│   ├── raw/          # Raw research paper PDFs
│   ├── processed/    # Cleaned text / JSON / chunk artifacts
│   └── evaluation/   # Evaluation Q&A datasets & experiment results
├── notebooks/
│   ├── 01_data_exploration.ipynb   # PDF parsing (PyMuPDF), noise audit & stats
│   ├── 02_baseline_rag.ipynb       # Chunking + SentenceTransformers + FAISS + Gemini
│   ├── 03_advanced_rag.ipynb       # Hybrid Search (FAISS + BM25 RRF) + Cross-Encoder
│   ├── 04_corrective_rag.ipynb     # Pure Python CRAG (Grader, Query Rewrite, Fallback)
│   ├── 05_agentic_rag.ipynb        # Migrating CRAG to LangGraph StateGraph
│   └── 06_evaluation.ipynb         # Reproducible evaluation with Datasets + RAGAS
└── src/
    ├── ingestion/
    ├── chunking/
    ├── embeddings/
    ├── retrieval/
    ├── reranking/
    ├── generation/
    └── evaluation/
```

## Environment Setup

This project reuses the workspace environment (`myenv`) and root `.env` (for `GEMINI_API_KEY`, optional `GROQ_API_KEY`, etc.).

```bash
pip install -r requirements.txt
```


Action2:
Shivam, I want you to approach RetrievalX like an AI engineer building an actual research prototype, not a student completing a GitHub project.

The biggest mistake would be trying to implement Advanced RAG, CRAG, LangGraph, GraphRAG, MCP and everything else simultaneously.

**Our strategy: Build one working system, measure its weaknesses, and progressively make it smarter.**

# **1. The complete development strategy**

## **RetrievalX development lifecycle**

1. **Research and dataset preparation**

   Collect papers, extract text, prepare evaluation questions.

   Foundation
2. **Baseline RAG**

   PDF → Chunking → Embeddings → FAISS → Retrieval → LLM.
3. **Advanced RAG**

   Hybrid search, query rewriting, semantic chunking and reranking.
4. **Corrective RAG**

   Grade retrieval quality and dynamically correct poor retrieval.
5. **Agentic RAG**

   Implement LangGraph orchestration and conditional workflows.
6. **Evaluation and optimization**

   Benchmark all approaches, analyze failures and improve.
7. **Productization**

   FastAPI, React, PostgreSQL, Docker, deployment and monitoring.

# **2. Exactly what you should implement in each phase**

## **Phase 1 — Dataset and document intelligence**

Start here

First, collect around 20–30 research papers.

Suggested papers:

- Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
- Corrective Retrieval Augmented Generation
- Self-RAG
- From Local to Global: A Graph RAG Approach to Query-Focused Summarization
- Lost in the Middle

Your implementation tasks:

| Task                  | What you learn       |
| --------------------- | -------------------- |
| Load PDFs             | Document processing  |
| Extract text          | PyMuPDF              |
| Clean text            | Text preprocessing   |
| Extract metadata      | Data engineering     |
| Detect empty pages    | Data quality         |
| Preserve page numbers | Citation engineering |

**Deliverable:** A clean corpus of research documents with document IDs, page numbers and extracted text.

Don't start embedding yet. First verify extraction quality.

## **Phase 2 — Build baseline RAG from scratch**

This is where the real engineering begins.

[Build a Mini RAG App in 2 Hours (LangChain + LangSmith + Chroma)](https://images.openai.com/static-rsc-4/mTLoJkHxLZUpnQb3iL4HOkbsh22E_vQ8yuzlEgLUV1f_1Wjn7E10j9NbihL8JwQD10pVM5pnlvSPcG_0ls4axcD5H9dy-unzQysOTwh7wwZ_YiwNtHx9Qw3Lw4hxFBjkUsA9s7TT5s0Q-LQX4PtLuhxVanucglQrjGpOKxTqf3s?purpose=inline)

[itversity.substack.com](https://itversity.substack.com/p/build-a-mini-rag-app-in-2-hours-langchain?utm_source=chatgpt.com)

Implement in this order:

1. Fixed-size chunking.
2. Overlapping chunking.
3. Embedding generation.
4. FAISS index creation.
5. Similarity search.
6. Top-K retrieval.
7. Context construction.
8. LLM answer generation.
9. Source citations.

**Your first working milestone:**

Ask:

"How does Corrective RAG differ from traditional RAG?"

The system should retrieve relevant research-paper passages and answer using those passages with page-level citations.

At this stage, don't worry about agents.

## **Phase 3 — Advanced RAG**

Now we start improving retrieval quality.

**Four experiments**

**Experiment A: Chunking strategies**

- Fixed-size chunking
- Overlapping chunking
- Semantic chunking

**Experiment B: Retrieval strategies**

- Dense vector retrieval
- BM25 sparse retrieval
- Hybrid retrieval
- Reciprocal Rank Fusion

**Experiment C: Query optimization**

- Query rewriting
- Query expansion
- Query decomposition
- Multi-query retrieval

**Experiment D: Reranking**

- Cross-encoder reranking
- Compare initial ranking with reranked results
- Evaluate top-K relevance

The objective is not to implement every technique just to increase the feature count.

For every experiment, answer:

- What problem are we solving?
- Why should this technique help?
- What changed in the metrics?
- What are the trade-offs?

## **Phase 4 — Corrective RAG (the flagship feature)**

This should be the most important part of RetrievalX.

[\[LLM 101 - Paper reading\] Tìm hiểu Corrective Retrieval Augmented Generation (CRAG)](https://images.openai.com/static-rsc-4/j50mvHV4KiCwsowmbrww9FWRBd8gT9EDHDnv9IBOvLv7JWZoNiSamCce6YmA6fmQP951pdEnG-2Ww3g6hanJASfQ0EU2BgeQYkDg1wEvOJJkujDbNxnPN3K1-EJGn49tSNSUGLPYy_slA-gPg2lnhI1ljvTdBSfDHt7EjQBuVEs?purpose=inline)

[viblo.asia](https://viblo.asia/p/llm-101-paper-reading-tim-hieu-corrective-retrieval-augmented-generation-crag-Yym40KnoV91?utm_source=chatgpt.com)

Build the following functions independently:

```
def retrieve_documents(query):    passdef grade_documents(query, documents):    passdef classify_retrieval_quality(scores):    passdef rewrite_query(query):    passdef corrective_retrieval(query):    passdef generate_answer(query, documents):    passdef verify_answer(answer, documents):    pass
```

The complete workflow:

```
USER QUERY
    |
    v
INITIAL RETRIEVAL
    |
    v
RELEVANCE GRADING
    |
    v
QUALITY CLASSIFICATION
    |
    +------ CORRECT ------> Generate Answer
    |
    +------ AMBIGUOUS ----> Rewrite Query
    |                           |
    |                           v
    |                      Re-retrieve
    |
    +------ INCORRECT ----> Fallback Search
                                |
                                v
                         Retrieve New Evidence
                                |
                                v
                         Generate Answer
                                |
                                v
                         Verify Grounding
```

Important: Implement bounded retries and an explicit insufficient-evidence response. Never let the system invent an answer simply because retrieval failed.

## **Phase 5 — Agentic RAG with LangGraph**

Only after your custom CRAG pipeline works.

Learn and implement:

- StateGraph
- Typed state
- Nodes and edges
- Conditional edges
- Checkpointing
- Retry logic
- Human-in-the-loop

The important interview question you'll eventually be able to answer:

"Why did you use LangGraph instead of a simple chain of LLM calls?"

You should be able to explain state management, branching, retries and workflow control with examples from your implementation.

## **Phase 6 — Evaluation**

This is what will separate your project from tutorial-level RAG implementations.

We'll compare five configurations:

| System | Retrieval              |
| ------ | ---------------------- |
| A      | Baseline vector RAG    |
| B      | Hybrid RAG             |
| C      | Hybrid + reranking     |
| D      | Corrective RAG         |
| E      | Agentic Corrective RAG |

Build a benchmark dataset of approximately 100–150 questions once your corpus is ready.

Track these metrics:

| Metric           | What it measures                  |
| ---------------- | --------------------------------- |
| Recall\@K        | Relevant documents retrieved      |
| Precision\@K     | Relevance of retrieved documents  |
| MRR              | Position of first relevant result |
| NDCG\@K          | Ranking quality                   |
| Faithfulness     | Whether answers are grounded      |
| Answer relevancy | Whether answers address questions |
| Latency          | System response time              |
| Cost             | LLM and embedding expenditure     |

We need to distinguish retrieval improvements from generation improvements. Better answers don't automatically prove better retrieval.

# **3. How to organize your actual work**

I recommend a six-week target, assuming consistent daily work. This is a planning estimate, not a guaranteed completion time.

## **Six-week execution plan**

**Week 1 — Foundation**

Dataset + baseline

PDF extraction, cleaning, chunking, embeddings and first RAG response.

**Week 2 — Retrieval**

Advanced RAG

BM25, hybrid retrieval, RRF and reranking.

**Week 3 — Query intelligence**

Optimization

Query rewriting, decomposition and semantic chunking experiments.

**Week 4 — CRAG**

Core innovation

Retrieval grader, decision thresholds, corrective retrieval and fallback.

**Week 5 — Agentic RAG + evaluation**

LangGraph

Orchestration, benchmark dataset and comparative evaluation.

**Week 6 — Productization**

Deployment

FastAPI, frontend, Docker, documentation and deployment.

# **4. How you should use Antigravity and me**

This distinction is important.

| Responsibility               | Who                |
| ---------------------------- | ------------------ |
| Repository scaffolding       | Antigravity        |
| Notebook boilerplate         | Antigravity        |
| Writing implementation code  | You + Antigravity  |
| Understanding algorithms     | Me + you           |
| Code review                  | Me                 |
| Debugging                    | You first, then me |
| Experiment design            | Me + you           |
| Evaluation interpretation    | Me + you           |
| Final architecture decisions | You                |

Don't ask Antigravity to implement the entire CRAG pipeline in one prompt.

Give it one specific notebook task at a time.

For example:

> Implement fixed-size chunking with overlap in Notebook 02. Preserve document IDs and page numbers in metadata. Include visualization of chunk lengths, boundary inspection, and unit tests. Explain the implementation and do not proceed to embeddings.

That is how we maintain engineering ownership.

# **5. Your daily routine**

Since you are simultaneously preparing for product-company opportunities, don't let the project consume all your DSA and core-subject preparation.

| Activity                            | Daily time |
| ----------------------------------- | ---------- |
| RetrievalX implementation           | 2 hours    |
| AI/ML concepts and research         | 45 minutes |
| DSA maintenance                     | 1 hour     |
| Core subjects/interview preparation | 45 minutes |

Total: approximately 4.5 hours.

# **6. Project completion checklist**

**RetrievalX completion tracker**

# **0%**

0 of 16 milestones completed

PDF ingestion and extraction working

Document metadata and page-level provenance

Baseline RAG deployed in notebook

Hybrid retrieval implemented

Query rewriting implemented

Cross-encoder reranking implemented

Custom CRAG evaluator working

Corrective retrieval and fallback working

LangGraph workflow implemented

100+ question benchmark prepared

Comparative evaluation completed

Unit tests and failure cases documented

FastAPI backend implemented

Frontend and document explorer implemented

Dockerized and deployed

GitHub README, architecture and demo completed

&#x20;Copy progress

# **7. My most important advice**

Don't measure project progress by the number of technologies you've integrated.

Measure it by the number of engineering problems you've solved and validated.

For example, a strong interview discussion would be:

- Why did vector search fail on a particular query?
- How did BM25 improve retrieval?
- Why did you choose a cross-encoder?
- How did you determine the CRAG relevance threshold?
- What happens when all retrieval attempts fail?
- How did you prevent hallucinations?
- What was the latency and cost trade-off?

These are the conversations that demonstrate engineering maturity.

**Our immediate next milestone is simple: Complete Notebook 01 and Notebook 02, and get a reliable baseline RAG system running before touching CRAG.**

Once we have that baseline, we'll have something measurable to improve.