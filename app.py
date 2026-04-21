"""Streamlit chat UI for MowMate Assistant."""
import streamlit as st
from generator import answer_question

st.set_page_config(page_title="MowMate Assistant", page_icon=":seedling:")

st.title("MowMate Assistant")
st.caption("Ask me about our lawn care services, pricing, scheduling, and policies.")

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn["role"] == "assistant" and turn.get("chunks"):
            with st.expander("Sources"):
                for c in turn["chunks"]:
                    st.markdown(f"**{c.source}** (chunk {c.chunk_index}, dist={c.distance:.3f})")
                    st.text(c.text)

question = st.chat_input("Ask a question about MowMate...")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            ans = answer_question(question)
        st.markdown(ans.text)
        with st.expander("Sources"):
            for c in ans.chunks:
                st.markdown(f"**{c.source}** (chunk {c.chunk_index}, dist={c.distance:.3f})")
                st.text(c.text)

    st.session_state.history.append({
        "role": "assistant",
        "content": ans.text,
        "chunks": ans.chunks,
    })
