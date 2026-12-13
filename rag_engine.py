"""Retrieval-augmented answering over the Chroma index with a local Ollama model."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever

if TYPE_CHECKING:
    from collections.abc import Iterable

    from langchain_core.documents import Document
    from langchain_core.messages import BaseMessage
    from langchain_core.runnables import Runnable
    from langchain_core.vectorstores import VectorStore


load_dotenv()

MODEL_NAME = "gemma3:4b"
TEMPERATURE = 0.1
NUM_CTX = 16384
KEEP_ALIVE = "5m"
RETRIEVER_K = 5

NO_INDEX_MESSAGE = "Please build the index first (button in the sidebar)."

CONTEXTUALIZE_Q_SYSTEM_PROMPT = (
    "Given a chat history and the latest user question, "
    "which might refer to the chat history: "
    "Formulate a standalone question that can be understood without the chat history. "
    "Do NOT answer the question; only reformulate it, or return it unchanged."
)

CONTEXTUALIZE_Q_PROMPT = ChatPromptTemplate.from_messages([
    ("system", CONTEXTUALIZE_Q_SYSTEM_PROMPT),
    ("placeholder", "{chat_history}"),
    ("human", "{input}"),
])

QA_SYSTEM_PROMPT = (
    "You are a research assistant. "
    "Answer the question ONLY based on the following context. "
    "Summarize the information concisely. "
    "Answer in English."
    "\n\n"
    "Context:\n{context}"
)

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", QA_SYSTEM_PROMPT),
    ("placeholder", "{chat_history}"),
    ("human", "{input}"),
])


def build_chat_history(messages: list[dict], window: int) -> list[BaseMessage]:
    """Convert the last `window` UI messages into LangChain chat messages."""
    chat_history = []
    for msg in messages[-window:]:
        if msg["role"] == "user":
            chat_history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            chat_history.append(AIMessage(content=msg["content"]))
    return chat_history


def collect_sources(docs: Iterable[Document]) -> list[dict]:
    """Return the unique (file name, 1-based page) pairs of the retrieved chunks, in order."""
    unique_sources = []
    seen_sources = set()

    for doc in docs:
        file_name = os.path.basename(doc.metadata.get("source", "unknown"))
        page_num = doc.metadata.get("page", 0) + 1

        source_id = f"{file_name}-{page_num}"

        if source_id not in seen_sources:
            unique_sources.append({"file": file_name, "page": page_num})
            seen_sources.add(source_id)

    return unique_sources


def build_rag_chain(vector_db: VectorStore) -> Runnable:
    """Build the history-aware retrieval chain plus the stuff-documents answer chain."""
    llm = ChatOllama(
        model=MODEL_NAME,
        temperature=TEMPERATURE,
        num_ctx=NUM_CTX,
        keep_alive=KEEP_ALIVE,
    )

    retriever = vector_db.as_retriever(search_kwargs={"k": RETRIEVER_K})

    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, CONTEXTUALIZE_Q_PROMPT
    )

    question_answer_chain = create_stuff_documents_chain(llm, QA_PROMPT)

    return create_retrieval_chain(history_aware_retriever, question_answer_chain)


def get_llm_response(query: str, vector_db: VectorStore | None, chat_history: list[BaseMessage]):
    """Answer `query` from the top-k chunks of `vector_db`.

    Returns the chain output dict with "answer" and "context" (the retrieved documents).
    Without an index, "answer" is a hint and "context" is empty.
    """
    if not vector_db:
        return {"answer": NO_INDEX_MESSAGE, "context": []}

    rag_chain = build_rag_chain(vector_db)

    response = rag_chain.invoke({
        "input": query,
        "chat_history": chat_history
    })

    return response
