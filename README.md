# MowMate Assistant

A domain-specific **Retrieval-Augmented Generation (RAG)** chatbot for a
landscaping/mowing business. Built for CS 3390R NLP Final Project.

## Architecture

1. Business documents in `docs/` are chunked and embedded with
   `sentence-transformers/all-MiniLM-L6-v2`.
2. Embeddings are persisted in a local **ChromaDB** store.
3. At query time, the top-k relevant chunks are retrieved and passed as
   context to **gpt-4o-mini**, which generates a grounded answer with
   source citations.
4. A **Streamlit** UI provides the chat interface.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows
# source .venv/bin/activate         # Mac/Linux
pip install -r requirements.txt
cp .env.example .env                # then add your OPENAI_API_KEY
python ingest.py                    # one-time: build the vector store
```

## Usage

```bash
streamlit run app.py                # chat UI
python generator.py                 # CLI chat
python eval.py                      # run test suite
```

## Files

| File | Purpose |
|---|---|
| `ingest.py`    | Load docs, chunk, embed, persist to ChromaDB |
| `retriever.py` | Query the vector store for relevant chunks |
| `generator.py` | Call gpt-4o-mini with retrieved context |
| `app.py`       | Streamlit chat UI |
| `eval.py`      | Fixed test set for regression checks |
| `docs/`        | Business corpus (services, pricing, policies, FAQ) |

## Dependencies

See `requirements.txt`. Requires Python 3.10+ and an OpenAI API key.
