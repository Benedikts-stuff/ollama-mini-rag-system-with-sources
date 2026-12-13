<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
    <img src=".github/assets/banner-light.svg" alt="ollama-mini-rag — Chat with your PDFs locally, with page-level sources" width="100%">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit UI">
  <img src="https://img.shields.io/badge/LangChain-RAG-1C3C3C?style=flat-square&logo=langchain&logoColor=white" alt="LangChain RAG">
  <img src="https://img.shields.io/badge/Ollama-gemma3:4b-000000?style=flat-square&logo=ollama&logoColor=white" alt="Ollama gemma3:4b">
  <img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square" alt="License Apache 2.0">
</p>

<p align="center"><b>Chat with a local folder of PDFs through Ollama, with the file and page of every retrieved passage.</b></p>

Finding one number in a folder of reports means opening PDF after PDF, and uploading the files to a hosted chatbot is often not an option. This app indexes a local folder of PDFs into a Chroma vector store and answers questions with a local Ollama model (`gemma3:4b` by default) through a history-aware LangChain retrieval chain. Below each answer it lists the files and pages of the passages that were retrieved for it, so the user can open those passages in the original documents.

## Highlights

- **Local inference.** Answers come from a local Ollama model (`gemma3:4b`, temperature 0.1, 16k context window). Chroma telemetry and Streamlit usage statistics are switched off. At runtime, the only download is the embedding model, which is fetched from Hugging Face on first use.
- **History-aware retrieval.** A follow-up question is first rewritten into a standalone question, using the last 6 chat messages, and then the top 5 chunks are retrieved. The first question of a chat goes straight to retrieval.
- **Grounding by prompt, sources by retrieval.** The system prompt tells the model to answer only from the retrieved chunks. Under each answer, the app lists each distinct file and 1-based page among the retrieved chunks, in retrieval order. This list shows what the model was given; it does not prove which passages the model actually used.
- **Persistent, rebuildable index.** PDFs are split into 1000-character chunks with 200 characters of overlap, embedded with `all-MiniLM-L6-v2` and stored in Chroma under `./db`. The sidebar button replaces all indexed chunks, so chunks are not duplicated, removed PDFs drop out, and other open browser tabs keep working with the new index. If the rebuild fails or finds no PDFs or no extractable text, the previous index is kept.
- **Offline test suite.** `unittest` cases with a fake chat model, deterministic fake embeddings and a Streamlit call recorder cover indexing, retrieval, prompts and the chat UI flow. They run without Ollama and without downloading a model.

## Quickstart

Requires [Ollama](https://ollama.com) and Python 3.10+.

```bash
# 1. Pull the local model
ollama pull gemma3:4b

# 2. Install the dependencies
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Add your PDFs to the knowledge base
cp /path/to/your/*.pdf Files/

# 4. Start the app from the repository root
streamlit run app.py
```

Click **Rebuild index** in the sidebar before you ask the first question. Add or remove PDFs at any time and click it again. The paths `./Files` and `./db` are relative to the working directory, so start the app from the repository root. On the first build, the embedding model is downloaded from Hugging Face. After that, `HF_HUB_OFFLINE=1` stops Hugging Face from checking for model updates.

To use another model, pull it with `ollama pull <model>` and set `MODEL_NAME` in `rag_engine.py`. The retrieval depth (`RETRIEVER_K`) and the chunking settings (`CHUNK_SIZE`, `CHUNK_OVERLAP`) are constants in `rag_engine.py` and `vector_store.py`. Change the chunking only together with an index rebuild.

Run the tests (no Ollama needed):

```bash
python -m unittest
```

Text is extracted with `pypdf`, so scanned or image-only PDFs produce no text and cannot be searched.

## How it works

```mermaid
flowchart LR
    F["PDFs in Files/"] --> L["PyPDFDirectoryLoader<br/>(one document per page)"]
    L --> S["Text splitter<br/>1000 chars, 200 overlap"]
    S --> E["all-MiniLM-L6-v2<br/>embeddings"]
    E --> DB[("Chroma index<br/>./db")]
    Q["Question +<br/>last 6 messages"] -->|"follow-up"| R["Rewrite as standalone<br/>question (gemma3:4b)"]
    Q -.->|"first question"| DB
    R --> DB
    DB --> K["Top-5 chunks"]
    K --> A["Answer chain<br/>(gemma3:4b)"]
    Q --> A
    A --> O["Answer + file/page list<br/>of the retrieved chunks"]
```

Indexing (`vector_store.py`) loads every PDF in `Files/` page by page, splits the pages into overlapping chunks, embeds them and persists them in a Chroma collection under `db/`. At question time (`rag_engine.py`), a LangChain history-aware retriever has the model rewrite a follow-up into a standalone question, then fetches the five nearest chunks. A stuff-documents chain puts those chunks into the system prompt and passes the chat history and the question as messages. `app.py` shows the answer and collects the unique file/page pairs of the retrieved chunks for the **Retrieved sources** expander.

## Project structure

```text
.
├── app.py                  # Streamlit chat UI: index rebuild, chat, retrieved sources
├── rag_engine.py           # model settings, prompts, history-aware retrieval and answer chain
├── vector_store.py         # PDF loading, chunking, embeddings, Chroma index
├── tests/                  # offline unit tests (fake model, embeddings and Streamlit)
├── Files/                  # your PDFs (git-ignored)
├── db/                     # generated Chroma index (git-ignored, created by the first build)
├── .streamlit/config.toml  # turns off Streamlit usage statistics
└── requirements.txt
```

## Background

Built in December 2025 to explore local retrieval-augmented generation with source attribution: a small, readable pipeline from a PDF folder to answers with retrieved-source lists, without a hosted LLM API.

## License

Released under the Apache-2.0 license — see [LICENSE](LICENSE).

<p align="center"><sub>Built by <a href="https://github.com/Benedikts-stuff">Benedikt Engel</a></sub></p>
