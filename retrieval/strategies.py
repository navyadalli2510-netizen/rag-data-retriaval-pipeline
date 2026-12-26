
import requests
import numpy as np

from retrieval.embeddings import embed_texts
from retrieval.vector_store import get_collection, collection_url


def _format_results(result: dict) -> list[dict]:
    rows = []

    docs = (result.get("documents") or [[]])[0]
    ids = (result.get("ids") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    for i, doc in enumerate(docs):
        rows.append({
            "id": ids[i],
            "text": doc,
            "source": (metas[i] or {}).get("source", "unknown"),
            "distance": distances[i] if i < len(distances) else None,
        })

    return rows


def _get_count(url):
    response = requests.get(f"{url}/count", timeout=30)
    response.raise_for_status()
    return response.json()


def similarity_search(query: str, k: int = 3, source: str | None = None) -> list[dict]:
    collection_id = get_collection()
    url = collection_url(collection_id)

    count = _get_count(url)

    if count == 0:
        return []

    payload = {
        "query_embeddings": embed_texts([query]),
        "n_results": min(k, count),
        "include": ["documents", "metadatas", "distances"]
    }

    if source:
        payload["where"] = {"source": source}

    response = requests.post(
        f"{url}/query",
        json=payload,
        timeout=60
    )

    response.raise_for_status()

    return _format_results(response.json())


def similarity_with_score(query: str, k: int = 3) -> list[dict]:
    return similarity_search(query, k)


def mmr_search(
    query: str,
    k: int = 3,
    fetch_k: int = 10,
    lambda_mult: float = 0.7
) -> list[dict]:

    collection_id = get_collection()
    url = collection_url(collection_id)

    count = _get_count(url)

    if count == 0:
        return []

    candidate_count = min(max(fetch_k, k), count)

    query_vector = np.asarray(
        embed_texts([query])[0],
        dtype=np.float32
    )

    response = requests.post(
        f"{url}/query",
        json={
            "query_embeddings": [query_vector.tolist()],
            "n_results": candidate_count,
            "include": [
                "documents",
                "metadatas",
                "distances",
                "embeddings"
            ]
        },
        timeout=60
    )

    response.raise_for_status()

    result = response.json()

    docs = (result.get("documents") or [[]])[0]

    if not docs:
        return []

    vectors = np.asarray(
        result["embeddings"][0],
        dtype=np.float32
    )

    metas = (result.get("metadatas") or [[]])[0]
    ids = (result.get("ids") or [[]])[0]

    def cosine(a, b):
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom else 0.0

    selected = []
    remaining = list(range(len(docs)))

    while remaining and len(selected) < min(k, len(docs)):
        best_index = None
        best_score = -float("inf")

        for idx in remaining:
            relevance = cosine(query_vector, vectors[idx])

            redundancy = max(
                (cosine(vectors[idx], vectors[s]) for s in selected),
                default=0.0
            )

            score = (
                lambda_mult * relevance
                - (1 - lambda_mult) * redundancy
            )

            if score > best_score:
                best_score = score
                best_index = idx

        selected.append(best_index)
        remaining.remove(best_index)

    return [
        {
            "id": ids[i],
            "text": docs[i],
            "source": (metas[i] or {}).get("source", "unknown"),
            "distance": None
        }
        for i in selected
    ]


def keyword_search(keyword: str, k: int = 5) -> list[dict]:
    collection_id = get_collection()
    url = collection_url(collection_id)

    if not keyword.strip() or _get_count(url) == 0:
        return []

    response = requests.post(
        f"{url}/get",
        json={
            "where_document": {"$contains": keyword},
            "limit": k,
            "include": ["documents", "metadatas"]
        },
        timeout=60
    )

    response.raise_for_status()

    result = response.json()
    rows = []

    for i, doc in enumerate(result.get("documents") or []):
        rows.append({
            "id": result["ids"][i],
            "text": doc,
            "source": (result.get("metadatas") or [{}])[i].get(
                "source", "unknown"
            ),
            "distance": None
        })

    return rows
