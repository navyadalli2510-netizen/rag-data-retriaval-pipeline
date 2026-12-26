
import uuid
import requests
from retrieval.embeddings import embed_texts

BASE_URL = "http://localhost:8000/api/v2"
TENANT = "default_tenant"
DATABASE = "default_database"
COLLECTION_NAME = "retrieval_documents"

COLLECTIONS_URL = (
    f"{BASE_URL}/tenants/{TENANT}/databases/"
    f"{DATABASE}/collections"
)


def get_collection():
    response = requests.post(
        COLLECTIONS_URL,
        json={
            "name": COLLECTION_NAME,
            "get_or_create": True
        },
        timeout=30
    )
    response.raise_for_status()

    return response.json()["id"]


def collection_url(collection_id):
    return f"{COLLECTIONS_URL}/{collection_id}"


def add_chunks(chunks: list[str], source: str) -> int:
    if not chunks:
        return 0

    collection_id = get_collection()
    url = collection_url(collection_id)

    count_response = requests.get(
        f"{url}/count",
        timeout=30
    )
    count_response.raise_for_status()
    start_id = count_response.json()

    embeddings = embed_texts(chunks)

    ids = [
        f"chunk_{start_id + i}_{uuid.uuid4().hex[:8]}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {"source": source, "chunk_index": i}
        for i in range(len(chunks))
    ]

    response = requests.post(
        f"{url}/add",
        json={
            "ids": ids,
            "documents": chunks,
            "embeddings": embeddings,
            "metadatas": metadatas
        },
        timeout=120
    )

    response.raise_for_status()

    return len(chunks)
