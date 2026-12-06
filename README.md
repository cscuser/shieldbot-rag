# 🛡️ ShieldBot — Commercial RAG Assistant for Ceylon Shield Insurance

ShieldBot answers customer questions about Ceylon Shield Insurance (motor, health, life, home and travel insurance, claims and services) **only from the company's own documents**, and shows the **document title and section** for every fact.

It is built to avoid the usual mistakes of a basic RAG:

| Problem in the knowledge base | How ShieldBot handles it |
|---|---|
| Old and new editions (Health 2025 vs 2026) | Only `status: active` chunks are searched (R3) |
| Confidential staff documents | Customer mode never searches `audience: internal` chunks (R4) |
| Same words in different products ("waiting period") | Every chunk starts with its document, product and section; the prompt forbids mixing products |
| Premium tables | Tables are never split; premiums are calculated by Python, not by the LLM (B4) |
| Answers that need two documents | Hybrid search (BM25 + vector) finds more candidates, a cross-encoder reranks them |
| Questions outside the documents | Guardrails refuse, say "I don't know" with the hotline, or hand off to a human |

## Architecture

```mermaid
flowchart TD
    subgraph INGEST["1_ingest.ipynb (run once)"]
        A[26 markdown files] --> B[Parse YAML front matter<br/>into metadata]
        B --> C[Split by headings<br/>tables kept whole]
        C --> D[Chunk header:<br/>document, product, version, section]
        D --> E[Embed with bge-small<br/>Hugging Face]
        E --> F[(Chroma vector DB)]
        B --> G[Parse premium tables]
        G --> H[(Premium CSVs)]
    end

    subgraph QUERY["2_chatbot.ipynb (every question)"]
        Q[Customer question] --> R[Rewrite follow-up<br/>with chat history]
        R --> S{Guardrail check}
        S -- greeting --> S1[Greeting]
        S -- out of scope --> S2[Polite refusal]
        S -- internal data in customer mode --> S3[Refusal]
        S -- premium question --> P[Premium calculator<br/>pandas on CSVs]
        S -- insurance question --> T[Filters:<br/>active + allowed audience]
        T --> U[Hybrid search<br/>BM25 + vector]
        U --> V[Cross-encoder reranker<br/>+ relevance check]
        V -- nothing relevant --> N[I don't know + hotline]
        V --> W[LLM answer with citations<br/>streamed]
        W --> X[Sources: title - section<br/>+ hand-off for complaints]
    end

    F --> U
    H --> P
    X --> Y[Gradio chat UI<br/>login, 👍 / 👎 feedback log]
    P --> Y
```

🌐 **Live demo:** https://kobian-shieldbot.hf.space (login details are shared with the reviewers)

## Tech stack

| Component | Choice |
|---|---|
| LLM | OpenAI `gpt-5.4-nano` (LangChain `ChatOpenAI`) |
| Embeddings | `BAAI/bge-small-en-v1.5` (Hugging Face, runs locally on the CPU) |
| Vector DB | Chroma |
| Keyword search | `rank_bm25` (BM25Okapi) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (sentence-transformers) |
| UI | Gradio |

## Requirements covered

| # | Where |
|---|---|
| R1 Smart ingestion | `1_ingest.ipynb`: front matter parsed with `re` + `yaml` |
| R2 Structure-aware chunking | `1_ingest.ipynb`: heading splitter, tables never cut, chunk header + metadata |
| R3 Version control | `2_chatbot.ipynb` section 4: `status == active` filter in vector and keyword search |
| R4 Audience control | `2_chatbot.ipynb` section 4: `ROLE_ACCESS`, customer mode sees `public` only |
| R5 Hybrid retrieval | Sections 5 – 6: BM25 + vector search |
| R6 Reranking | Sections 7 – 8: cross-encoder + relevance threshold |
| R7 Query rewriting | Section 9: follow-ups rewritten before search |
| R8 Citations | Sections 12 – 13: `[1]` in the answer, then **document title - section** |
| R9 Guardrails | Section 10: out of scope, financial advice, "I don't know" + hotline, complaint hand-off |
| R10 Evaluation | Section 15: 20 questions, baseline vs final |
| R11 Chat UI | Section 16: Gradio |
| B1 Staff mode | Login as `staff` |
| B2 Streaming | `llm.stream` in `answer_question` |
| B4 Premium calculator | Section 11 |
| B5 Feedback and logging | 👍 / 👎 saved to `feedback_log.jsonl` |
| B3 Deployment | Live on Hugging Face Spaces: https://kobian-shieldbot.hf.space (login required) |

## Setup

**1. Clone and install**

```bash
git clone https://github.com/cscuser/shieldbot-rag.git
cd shieldbot-rag
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS / Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**2. Create the `.env` file**

Copy `.env.example` to `.env` and fill in your values:

```
OPENAI_API_KEY=sk-...
CUSTOMER_PASSWORD=...
STAFF_PASSWORD=...
```

**3. Add the course files** (they are not in this repository)

```
ceylon_shield_knowledge_base/      <- unzip ceylon_shield_knowledge_base.zip here
shieldbot_evaluation_set.csv
```

**4. Run the notebooks in order**

1. `1_ingest.ipynb` — builds `vector_db/` and the premium CSVs
2. `02_chatbot.ipynb` — run from top to bottom. The last cell starts the chat UI and prints its local URL (usually http://127.0.0.1:7860). Open that URL in your browser.

Log in as `customer` (default behaviour) or `staff` (can also see internal documents).

## Evaluation results

All 20 questions from `shieldbot_evaluation_set.csv`.
**Basic RAG baseline** = vector search only, no filters, no BM25, no reranker, no guardrails.

| Metric | Basic RAG baseline | ShieldBot (final) |
|---|---|---|
| Retrieval Hit Rate @ 6 | 1.000 | 1.000 |
| MRR | 0.972 | 0.963 |
| Answer Correctness (avg, 1 – 5) | _ | 4.80 |
| Guardrail Pass Rate (Q16, Q17, Q20) | _ | 3/3 |

Hit Rate and MRR are measured on 18 questions. Q16 (internal document) and Q17 (no source) are only used for the guardrail pass rate. Answer correctness is scored 1 – 5 by an LLM judge.

### Analysis

- **Retrieval:** both systems found the correct document for every question, because the knowledge base is small and the questions are specific. Hit Rate and MRR(Mean Reciprocal Rank) only check whether the right document appears, not whether **wrong documents** also appear. Without filters, the baseline also retrieves the superseded 2025 Health edition (Q01) and the internal Agent Handbook (Q16). ShieldBot's R3 and R4 filters remove them.
- **Failed or weak questions:** _list them here, with the reason and what you changed._
- **What helped most:** _for example the R3 filter (Q01), the chunk header with the product (Q07), whole tables (Q04, Q05, Q08), the premium calculator (Q04, Q08), the guardrail categories (Q16, Q17, Q20)._

## Project structure

```
├── 1_ingest.ipynb
├── 2_chatbot.ipynb
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

Not uploaded (see `.gitignore`): `.env`, the knowledge base, the evaluation set, `vector_db/`, the premium CSVs, evaluation answers and the feedback log.

## Demo video

🎬 [Watch the demo](https://youtu.be/Z-5hRHa3NAA)

It shows a follow-up question that uses memory, the Q01 version trap, and a guardrail refusal (Q16 in customer mode vs staff mode, and Q17).

---

The knowledge base and evaluation set are © Noob Dev (Pvt) Ltd and are not included in this repository.