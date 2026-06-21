"""
app.py
======
A very simple Streamlit chat interface for a RAG (Retrieval Augmented
Generation) chatbot.

For every question, the app:
  1. Finds the most relevant chunks from the FAISS index built by ingest.py.
  2. Sends those chunks (the "context") plus the question to Claude.
  3. Asks Claude to answer using ONLY that context.

If the answer is not in the documents, the bot replies with a fixed message.

Run with:

    streamlit run app.py
"""

import os

from dotenv import load_dotenv
import streamlit as st

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# Read the API settings (and any other variables) from the .env file.
load_dotenv()

# --- Configuration -----------------------------------------------------------
VECTOR_STORE_DIR = "vector_store"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")  # must match ingest.py

# Your company's LLM API settings, read from the .env file.
# These work with any OpenAI-compatible endpoint (most internal company
# gateways, plus OpenAI itself). Fill in the values in .env — examples there.
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")          # model / deployment name
LLM_API_KEY = os.getenv("OPENAI_API_KEY")                  # your API key / token
LLM_BASE_URL = os.getenv("OPENAI_BASE_URL")                # e.g. https://llm.mycompany.com/v1

# How many relevant chunks to retrieve for each question.
TOP_K = 4

# The exact sentence the bot must return when the answer is not in the PDFs.
NOT_FOUND_MESSAGE = "I could not find this information in the provided documents."

# Instructions for Claude. The {context} placeholder is filled automatically
# with the retrieved chunks. NOTE: this is plain concatenation (not an
# f-string) so that "{context}" stays a literal template variable.
SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the "
    "context provided below.\n"
    "Rules:\n"
    "- Use only the information in the context to answer the question.\n"
    "- Do not use any outside or prior knowledge.\n"
    '- If the answer is not contained in the context, reply with EXACTLY '
    'this sentence and nothing else: "' + NOT_FOUND_MESSAGE + '"\n\n'
    "Context:\n{context}"
)


@st.cache_resource(show_spinner="Loading knowledge base ...")
def load_rag_chain():
    """Load the FAISS index and build the retrieval + answer chain once.

    @st.cache_resource means this runs a single time and is reused across
    chat turns, so the model and index are not reloaded on every message.
    """
    # Re-create the SAME embedding model that was used during ingestion
    # (also served by your company's API — nothing is downloaded).
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
    )

    # Load the local FAISS index produced by ingest.py.
    # allow_dangerous_deserialization=True is safe here because we created
    # this file ourselves with ingest.py.
    vector_store = FAISS.load_local(
        VECTOR_STORE_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    # A retriever returns the top-k most relevant chunks for a question.
    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})

    # The LLM that writes the final answer. ChatOpenAI works with any
    # OpenAI-compatible API — just point base_url at your company's endpoint.
    # (If base_url is None it falls back to OpenAI's official endpoint.)
    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        temperature=0,        # 0 = focused, consistent answers
        max_tokens=1024,
    )

    # Build the prompt and wire the two chains together.
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", "{input}")]
    )
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, combine_docs_chain)
    return rag_chain


# --- Streamlit page ----------------------------------------------------------
st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄")
st.title("📄 PDF Knowledge Base Chatbot")
st.caption("Ask questions about the PDFs in the documents/ folder.")

# Guard 1: make sure the vector store has been built.
if not os.path.exists(VECTOR_STORE_DIR):
    st.warning("Knowledge base not found. Please run `python ingest.py` first.")
    st.stop()

# Guard 2: make sure the API key is available.
if not LLM_API_KEY:
    st.error("OPENAI_API_KEY is not set. Add it to your .env file and restart.")
    st.stop()

rag_chain = load_rag_chain()

# Keep the chat history in Streamlit's per-session memory.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Re-draw the whole conversation so far.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# The chat input box pinned to the bottom of the page.
user_question = st.chat_input("Type your question here ...")

if user_question:
    # Show and store the user's message.
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    # Retrieve context, ask Claude, and show the answer.
    with st.chat_message("assistant"):
        with st.spinner("Thinking ..."):
            response = rag_chain.invoke({"input": user_question})
            answer = response["answer"]
            st.markdown(answer)

    # Store the answer so it stays visible on the next rerun.
    st.session_state.messages.append({"role": "assistant", "content": answer})
