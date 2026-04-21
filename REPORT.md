# MowMate Assistant — Final Report

**Student:** Sean Davis  |  **Course:** CS 3390R — NLP  |  **Semester:** Spring 2026
**Project:** Domain-Specific RAG Chatbot for a Landscaping Business

## 1. Problem Statement

Small service businesses answer the same handful of customer questions every day: pricing
based on lot size, weather-based rescheduling, cancellation terms, service areas, and FAQs.
These answers are specific to one business and cannot be produced by a general-purpose LLM,
which has no access to that business's policies. Fine-tuning a custom model per business is
impractical — corpora are small and information changes often. This project builds **MowMate
Assistant**, a chatbot for a fictional landscaping company that (1) answers customer questions
using only the business's own documents, (2) refuses out-of-scope queries rather than
hallucinating, (3) cites the source document for every answer, and (4) is updatable without
retraining.

## 2. Methodology

The system uses **Retrieval-Augmented Generation (RAG)** rather than fine-tuning. Knowledge
lives in five plain-text documents (services, pricing, weather policy, scheduling, FAQ).
The language model is never trained on this data — it only ever sees the chunks the
retriever hands it, embedded inside a tightly-constrained prompt.

### Pipeline

```
docs/*.txt → chunk → embed → ChromaDB
                                 │
user question → embed → similarity search → top-3 chunks
                                                  │
                          prompt + chunks → gpt-4o-mini → grounded answer + citations
```

### Components

| Stage | Implementation |
|---|---|
| Ingestion (`ingest.py`) | Loads `docs/*.txt`, splits into ~500-char chunks with 75-char overlap, prefers paragraph/sentence boundaries |
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, local, free) |
| Vector store | ChromaDB with cosine similarity, persisted to `chroma_store/` |
| Retrieval (`retriever.py`) | Embeds query with same model, returns top-3 chunks + source metadata |
| Generation (`generator.py`) | OpenAI `gpt-4o-mini`, temperature 0.2, grounding system prompt |
| Interface (`app.py`) | Streamlit chat UI with expandable per-answer "Sources" panel |

### Grounding Strategy

Grounding is enforced with three layers in the prompt, not through any hard filter: (1) a
**system prompt** instructing the model to answer only from context, emit a fixed refusal
string when context is missing, and cite sources; (2) **context injection** — the user
message prepends the retrieved chunks so the model sees only the three chunks most relevant
to the question, never the full corpus; and (3) **low temperature (0.2)** to reduce creative
drift. This is standard production RAG practice.

## 3. Results

**Automated evaluation.** The `eval.py` script runs ten fixed test cases — eight in-scope
questions expected to produce a grounded answer, and two out-of-scope questions expected to
trigger the refusal string. The system achieved **10/10 on the automated check.**

![eval.py output](<screenshots/Screenshot 2026-04-20 204756.png>)

**Qualitative example — unit conversion.** Asked *"How much is a 1 acre mow going to cost?"*,
the system correctly reasons that 1 acre = 43,560 sq ft, places it in the over-20,000 sq ft
bracket, and returns the "custom quote required" policy from `pricing.txt` — despite no
document listing acres at all.

![1-acre question](<screenshots/Screenshot 2026-04-20 154446.png>)

**Qualitative example — refusal.** Asked *"What is the capital of France?"*, the system
refuses with the exact required phrase rather than answering from general training knowledge.

![refusal](<screenshots/Screenshot 2026-04-20 154742.png>)

**Qualitative example — general coverage.** The system handles a range of in-scope questions
(service catalog, pricing, scheduling) and consistently returns grounded, cited answers
drawn from the relevant source document.

![general coverage](<screenshots/Screenshot 2026-04-20 154923.png>)

**Observations.** Retrieval quality is the ceiling of the system — when the retriever
returns the right chunk, the generator produces a clean cited answer; when it misses, no
prompt engineering recovers it. Source citations plus the expandable Sources panel give
users a verification path for every answer. Per-question cost is under a tenth of a cent;
the full evaluation suite runs for roughly $0.001.

## 4. Limitations

- **Small corpus** — only five documents. Real deployment would need broader coverage.
- **No multi-turn memory.** Each question is answered independently; follow-ups like
  *"what about weekly?"* lose the prior topic.
- **Prompt-based grounding, not structural.** Adversarial user input could in principle
  override the system prompt. Production systems add a verification pass or structured
  output checks.
- **English only.** Embedding model and prompts are English; other-language queries
  retrieve poorly.
- **Static chunking.** Character-based with paragraph preference but no semantic awareness.
  Longer or more structured documents would benefit from semantic chunking.
- **Cloud LLM dependency.** Generation requires an OpenAI API key and internet access.
  A local LLM (e.g., via Ollama) would remove this at some quality cost.

## 5. Conclusion

RAG is the right shape for this problem: a small, updatable corpus of domain text; a need
for cited, grounded answers; and no practical way to fine-tune on so little data. The
system meets every minimum technical expectation (ingestion, embedding, vector store,
retrieval, generation, UI) and adds source citations, refusal behavior, and an automated
test suite on top.
