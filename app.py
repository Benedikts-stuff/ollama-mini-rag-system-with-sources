# Streamlit chat UI: build the index from ./Files and ask questions about the PDFs.
import streamlit as st
import vector_store
import rag_engine

HISTORY_WINDOW = 6


def render_sources(sources: list[dict]) -> None:
    # Expander listing the file and page of each retrieved chunk.
    with st.expander("Quellen anzeigen"):
        for source in sources:
            st.markdown(f"- 📄 **{source['file']}** (Seite {source['page']})")


st.set_page_config(page_title="Internal Research Bot")
st.title("Internal Research Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_db" not in st.session_state:
    st.session_state.vector_db = vector_store.load_vector_db()

with st.sidebar:
    st.write("### Knowledge Base")
    if st.button("Datenbank aktualisieren/neu bauen"):
        with st.spinner("Lese PDFs und erstelle Index..."):
            db, msg = vector_store.create_or_update_vector_db()
            st.session_state.vector_db = db
            st.success(msg)

    if st.session_state.vector_db:
        st.success("Datenbank geladen")
    else:
        st.warning("Keine Datenbank gefunden. Bitte 'Aktualisieren' klicken.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # Falls Quellen gespeichert wurden (nur bei assistant messages)
        if "sources" in message:
            render_sources(message["sources"])

if prompt := st.chat_input("Was möchtest du wissen?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analysiere Reports..."):
            chat_history_for_chain = rag_engine.build_chat_history(
                st.session_state.messages, HISTORY_WINDOW
            )

            response_payload = rag_engine.get_llm_response(
                prompt,
                st.session_state.vector_db,
                chat_history_for_chain
            )

            answer_text = response_payload["answer"]
            source_docs = response_payload["context"]

            st.markdown(answer_text)

            unique_sources = rag_engine.collect_sources(source_docs)

            if unique_sources:
                render_sources(unique_sources)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer_text,
        "sources": unique_sources
    })