
import streamlit as st
from pathlib import Path
import requests

from retrieval.document_loader import load_file, split_text
from retrieval.vector_store import add_chunks, get_collection, collection_url
from retrieval.strategies import (
    similarity_search,
    similarity_with_score,
    mmr_search,
    keyword_search
)

st.set_page_config(
    page_title="RAG Data Retrieval Pipeline",
    page_icon="🔎",
    layout="wide"
)

st.title("🔎 RAG Data Retrieval Pipeline")
st.write(
    "Upload documents, store their chunks in ChromaDB, "
    "and compare retrieval strategies."
)

with st.sidebar:
    st.header("1. Add documents")

    uploads = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if st.button("Ingest uploaded documents", disabled=not uploads):
        added = 0

        for uploaded in uploads:
            temp_path = Path("_upload_" + uploaded.name)
            temp_path.write_bytes(uploaded.getvalue())

            try:
                text = load_file(str(temp_path))
                chunks = split_text(text)
                added += add_chunks(chunks, uploaded.name)
            finally:
                temp_path.unlink(missing_ok=True)

        st.success(f"Added {added} chunks to ChromaDB.")

    st.header("2. Database")

    try:
        collection_id = get_collection()

        response = requests.get(
            f"{collection_url(collection_id)}/count",
            timeout=30
        )

        response.raise_for_status()

        st.metric("Stored chunks", response.json())

    except Exception as exc:
        st.error(f"Database connection failed: {exc}")


st.subheader("Search your documents")

query = st.text_input("Enter a question or search phrase")

strategy = st.selectbox(
    "Choose retrieval strategy",
    [
        "Similarity Search",
        "Similarity Search with Score",
        "MMR Search",
        "Metadata-filtered Search",
        "Keyword Search"
    ]
)

k = st.slider(
    "Number of results",
    min_value=1,
    max_value=10,
    value=3
)

source = None
keyword = None

if strategy == "Metadata-filtered Search":
    source = st.text_input(
        "Source filename (must match an uploaded filename)"
    )

if strategy == "Keyword Search":
    keyword = st.text_input("Keyword to find")


if st.button("Retrieve", type="primary"):

    if not query.strip():
        st.warning("Enter a search query first.")

    elif strategy == "Metadata-filtered Search" and not source.strip():
        st.warning("Enter a source filename.")

    elif strategy == "Keyword Search" and not keyword.strip():
        st.warning("Enter a keyword.")

    else:
        try:
            if strategy == "Similarity Search":
                results = similarity_search(query, k)

            elif strategy == "Similarity Search with Score":
                results = similarity_with_score(query, k)

            elif strategy == "MMR Search":
                results = mmr_search(query, k)

            elif strategy == "Metadata-filtered Search":
                results = similarity_search(
                    query,
                    k,
                    source=source.strip()
                )

            else:
                results = keyword_search(keyword, k)

            st.write(f"Retrieved **{len(results)}** result(s).")

            if not results:
                st.info(
                    "No results. Upload documents and ingest them first."
                )

            for i, item in enumerate(results, 1):

                with st.expander(
                    f"Result {i} — {item['source']}"
                ):
                    st.write(item["text"])

                    st.caption(
                        f"Chunk ID: {item['id']} | "
                        f"ChromaDB distance: {item['distance']}"
                    )

        except Exception as exc:
            st.error(f"Retrieval failed: {exc}")


st.divider()

st.caption(
    "Similarity and MMR use vector embeddings. "
    "Keyword search uses document-content matching. "
    "Distance is not a probability."
)
