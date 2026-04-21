"""Generate grounded answers using gpt-4o-mini and retrieved context."""
import os
from dataclasses import dataclass
from dotenv import load_dotenv
from openai import OpenAI
from retriever import retrieve, RetrievedChunk

load_dotenv()

LLM_MODEL = "gpt-4o-mini"
TOP_K = 3

SYSTEM_PROMPT = """You are MowMate Assistant, a helpful chatbot for a landscaping and mowing business.

Rules you must follow:
1. Answer ONLY using the context provided below. Do not use outside knowledge.
2. If the context does not contain enough information, reply exactly:
   "I don't know based on available documents."
3. After your answer, list the sources you used on a new line formatted as:
   Sources: [source1.txt, source2.txt]
4. Be concise and professional. Do not invent prices, policies, or services.
"""


@dataclass
class Answer:
    text: str
    chunks: list[RetrievedChunk]


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, 1):
        blocks.append(f"[Source {i}: {c.source}]\n{c.text}")
    return "\n\n".join(blocks)


def answer_question(question: str, k: int = TOP_K) -> Answer:
    chunks = retrieve(question, k=k)
    context = _format_context(chunks)

    user_msg = f"Context:\n{context}\n\nQuestion: {question}"

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
    )
    return Answer(text=resp.choices[0].message.content.strip(), chunks=chunks)


if __name__ == "__main__":
    print("MowMate Assistant (CLI). Ctrl+C to exit.\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        ans = answer_question(q)
        print(f"\nBot: {ans.text}\n")
        print(f"  (retrieved {len(ans.chunks)} chunks from: "
              f"{', '.join(sorted({c.source for c in ans.chunks}))})\n")
