import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever


load_dotenv()

MODEL_NAME = "gemma3:4b"
TEMPERATURE = 0.1
NUM_CTX = 16384
KEEP_ALIVE = "5m"
RETRIEVER_K = 5

CONTEXTUALIZE_Q_SYSTEM_PROMPT = (
    "Gegeben ein Chatverlauf und die neueste Nutzerfrage, "
    "die sich auf den Verlauf beziehen könnte: "
    "Formuliere eine eigenständige Frage, die auch ohne den Verlauf verständlich ist. "
    "Beantworte die Frage NICHT, sondern formuliere sie nur um oder gib sie unverändert zurück."
)

CONTEXTUALIZE_Q_PROMPT = ChatPromptTemplate.from_messages([
    ("system", CONTEXTUALIZE_Q_SYSTEM_PROMPT),
    ("placeholder", "{chat_history}"),
    ("human", "{input}"),
])

QA_SYSTEM_PROMPT = (
    "Du bist ein Research Assistant. "
    "Beantworte die Frage NUR basierend auf dem folgenden Kontext. "
    "Fasse die Informationen präzise zusammen. "
    "Antworte auf Deutsch."
    "\n\n"
    "Kontext:\n{context}"
)

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", QA_SYSTEM_PROMPT),
    ("placeholder", "{chat_history}"),
    ("human", "{input}"),
])


def build_chat_history(messages, window):
    chat_history = []
    for msg in messages[-window:]:
        if msg["role"] == "user":
            chat_history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            chat_history.append(AIMessage(content=msg["content"]))
    return chat_history


def collect_sources(docs):
    unique_sources = []
    seen_sources = set()

    for doc in docs:
        file_name = os.path.basename(doc.metadata.get("source", "Unbekannt"))
        page_num = doc.metadata.get("page", 0) + 1

        source_id = f"{file_name}-{page_num}"

        if source_id not in seen_sources:
            unique_sources.append({"file": file_name, "page": page_num})
            seen_sources.add(source_id)

    return unique_sources


def build_rag_chain(vector_db):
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


def get_llm_response(query, vector_db, chat_history):
    if not vector_db:
        return "Bitte zuerst die Datenbank initialisieren (Button in der Sidebar)."

    rag_chain = build_rag_chain(vector_db)

    response = rag_chain.invoke({
        "input": query,
        "chat_history": chat_history
    })

    return response
