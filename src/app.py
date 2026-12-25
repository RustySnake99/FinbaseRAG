from sys import path
from pathlib import Path
import streamlit

path.insert(0, str(Path(__file__).parent / "src"))

from client import answer
from index import Retriever

streamlit.set_page_config(page_title="FinBase Support RAG", page_icon="💬")

@streamlit.cache_resource(show_spinner="Loading the knowledge base....")
def load_retriever():
    return Retriever()

def show_sources(sources):
    if not sources:
        return
    with streamlit.expander(f"Sources ({len(sources)})"):
        for i in sources:
            streamlit.markdown(f"**{i['document']}**, Page {i['page']}\nSection{i['section']}")
            streamlit.text(i["text"].split("\n", 1)[-1])

def as_markdown(txt):
    return txt.replace("$", "\\$")

streamlit.title("FinBase Support RAG")
streamlit.caption("Answers only come from the company's policy documents and manuals, please do not enter any personal credentials like OTP, PIN, CVV as these can lead to fraud.")

messages = streamlit.session_state.setdefault("messages", [])
with streamlit.sidebar:
    if streamlit.button("New Chat"):
        messages.clear()

for i in messages:
    with streamlit.chat_message(i["role"]):
        streamlit.markdown(as_markdown(i["content"]))
        show_sources(i.get("sources"))

if q := streamlit.chat_input("Ask about accounts, cards, UPI, loans", max_chars=500):
    with streamlit.chat_message("user"):
        streamlit.markdown(as_markdown(q))
    with streamlit.chat_message("assistant"):
        try:
            with streamlit.spinner("Searching in Documents...."):
                result = answer(load_retriever(), q, history=messages)
        except Exception as err:
            print(f"[ERROR]: {err!r}")
            streamlit.error("Sorry, something went wrong while answering your query. Please try again in a minute.")
        else:
            streamlit.markdown(as_markdown(result["response"]))
            show_sources(result["sources"])
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": result["response"], "sources": result["sources"]})