from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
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
