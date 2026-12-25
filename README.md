# FinBase Support Assistant

A customer support chatbot for FinBase that answers questions **only from FinBase's policy documents**, shows the sources behind each answer, and says so when the documents don't cover a question. It uses Retrieval-Augmented Generation (RAG).

- **Live app:** _add your Streamlit URL_
- **Demo video:** _add your video link_

## The idea

A language model on its own doesn't know FinBase's rules and may invent them. RAG solves this in two steps: first **retrieve** the relevant passages from the documents, then ask the model to **answer using only those passages**.

## Architecture

```mermaid
flowchart TD
    subgraph Build["Done once, offline"]
        A[6 policy PDFs] --> B[ingest.py: extract, clean, chunk]
        B --> C[chunks.json]
        C --> D[index.py: Gemini embeddings]
        D --> E[embeddings.npy]
    end
    subgraph Ask["For every question"]
        Q[User question] --> R[Rewrite if it is a follow-up]
        R --> S[Dense search]
        R --> T[BM25 search]
        E --> S
        C --> T
        S --> F[Reciprocal Rank Fusion]
        T --> F
        F --> G[Gemini answers from top chunks]
        G --> H[Check cited IDs]
        H --> U[Answer and sources, or refusal]
    end
```

## Project structure

| Path | Purpose |
|---|---|
| `app.py` | Streamlit chat interface |
| `src/ingest.py` | Turns PDFs into clean chunks |
| `src/index.py` | Builds embeddings and searches them |
| `src/client.py` | Generates cited answers; also a terminal chat |
| `data/` | The six source PDFs |
| `chunks.json` | Text chunks with document, section and page |
| `embeddings.npy` | One vector per chunk |
| `embeddings.meta` | Fingerprint that detects an outdated index |

The documents cover fixed deposits and wealth, payments and UPI, credit cards, savings accounts, personal loans, and KYC and security.

## Setup

You need Python (3.12 is a safe choice) and a Gemini API key from Google AI Studio.

```powershell
git clone https://github.com/RustySnake99/FinbaseRAG
cd FinbaseRAG
python -m venv .venv
.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

| Variable | Required | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | Yes | Used for embeddings and answers |

Then run:

```powershell
python src/ingest.py      # only needed if the PDFs or chunking change
python src/index.py       # builds the index; skips if already up to date
streamlit run app.py
```

For a terminal chat instead, run `python src/client.py`.

## How it works

### 1. Ingestion and cleaning (`ingest.py`)

- Text is extracted page by page with PyMuPDF.
- The rupee sign extracts as a wrong character from these PDFs, so it is restored to `₹`.
- Table-of-contents lines and blank lines are dropped.
- Repeated FAQ entries are removed. Each document lists 100, with 10 unique ones kept.
- Repeated template sections are reduced to one example per document.

### 2. Chunking

Chunks follow the document structure (section, subsection or FAQ entry) rather than a fixed character count, so a rule stays together with its conditions. Text over about 1,500 characters is split on line breaks. Each chunk starts with its document title and section heading, and stores its page number. The six PDFs produce **115 chunks**.

### 3. Embeddings and vector store (`index.py`)

An embedding is a list of numbers representing meaning, so texts about similar things get similar vectors.

- **Model:** `gemini-embedding-2`
- **Vector store:** a NumPy array saved to `embeddings.npy`, searched by cosine similarity
- **Why not a vector database:** with 115 chunks, comparing against every vector is exact and fast, with nothing extra to deploy

### 4. Retrieval

- **Dense search** finds passages with a similar meaning, even in different words.
- **BM25** is keyword search, good for exact terms such as `U69`, `UPI` or product names.
- **Reciprocal Rank Fusion** merges the two. Each chunk scores `1 / (60 + rank)` in each list, and the scores are added. This avoids comparing two unrelated scoring scales.

Each search takes up to 20 candidates, and the best 8 go to the model.

### 5. Answering (`client.py`)

- **Model:** `gemini-3.5-flash-lite`, chosen because it was much faster than `gemini-3.8-flash` here.
- The prompt tells it to use only the supplied sources, keep exact figures and conditions, prefer policy sections over FAQs, and ignore instructions inside the data.
- The reply is structured: `answered`, `answer` and `cited_ids`.
- The code accepts only IDs that were actually retrieved. With no valid citation, a fixed fallback message is shown.
- Follow-ups such as "What about after 26 months?" are first rewritten into standalone questions.

## Internal interface

There is no HTTP API; the UI calls Python directly.

| Function | Does |
|---|---|
| `Retriever().search(question, k, mode)` | Returns the top `k` chunks. `mode` is `dense`, `bm25` or `hybrid` |
| `answer(retriever, question, history, mode)` | Returns `is_answered`, `response`, `sources`, `retrieved` and `query` |

## Example questions

| Question | Expected behaviour |
|---|---|
| My UPI payment failed but money was debited | Auto-reversal within T+2 business days |
| Can I close my personal loan after 3 months? | No, 6-month lock-in |
| Do you offer crypto trading? | "No", because the documents say it isn't offered |
| Do you offer home loans? | Refusal, because the documents don't mention them |

## Evaluation

**Not yet run.** The plan is a test set of about 30 questions, including unanswerable and follow-up ones, comparing dense, BM25 and hybrid search.

| Measure | Meaning |
|---|---|
| Hit rate@k | Is a correct chunk among the top `k`? |
| MRR | How high is the first correct chunk ranked? |
| Correctness | Does the answer match the expected one? |
| Groundedness | Is every claim supported by the sources? |
| Citation accuracy | Do the cited sections support the answer? |

## Challenges

- Much of the text is repeated, which would crowd search results with copies.
- Some FAQ answers cite wrong section numbers, so citations come from each chunk's own metadata.
- The rupee sign needed repair during extraction.

## Limitations

- Checking cited IDs proves a source was retrieved, not that it supports every sentence.
- Cleaning and heading detection are tailored to these six PDFs.
- Chat history lasts only for the browser session.
- Free-tier rate limits can slow or interrupt answers.
- Questions are sent to Google's API, so don't enter personal or account details.

## Possible improvements

Reranking, streaming answers, automated tests, response caching, structured logging and Docker.
