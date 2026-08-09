import pickle
import re
import threading
from pathlib import Path
from chromadb.api.models.Collection import Collection
import chromadb
from rank_bm25 import BM25Okapi

from rag.embeddings import generate_embedding

BM25_PATH = Path("rag/indexes/bm25.pkl")
CHROMA_DIR = Path("rag/indexes/chroma")

COLLECTION_NAME = "intent_corpus"

TOP_K_BM25 = 10
TOP_K_DENSE = 10
TOP_K_RESULTS = 5

RRF_K = 60


def tokenize(
    text: str,
) -> list[str]:
    """
    Normalize and tokenize text.
    """

    text = text.lower()
    text = text.strip()

    text = re.sub(
        r"[^\w\s]",
        " ",
        text,
    )

    return text.split()

def load_bm25() -> tuple[BM25Okapi, list[dict]]:
    """
    Load the persisted BM25 index.
    """

    with open(
        BM25_PATH,
        "rb",
    ) as file:

        data = pickle.load(
            file
        )

    return (
        data["bm25"],
        data["documents"],
    )

def load_chroma() -> Collection:
    """
    Load the persisted Chroma collection.
    """

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
    )

    return client.get_collection(
        COLLECTION_NAME
    )

BM25_INDEX = None
DOCUMENTS = None
CHROMA_COLLECTION = None

# Guards the one-time lazy load below. Without it, concurrent first requests
# (live ASGI server, cold start) race in load_chroma(): chromadb's
# PersistentClient, created concurrently on the same path, intermittently
# raises "Could not connect to tenant default_tenant", failing the turn until
# a retry finds the collection warm. See tests / the P1 investigation.
_INIT_LOCK = threading.Lock()

def initialize() -> None:
    """
    Load all retrieval indexes. Thread-safe: only the first caller builds;
    concurrent callers block until the indexes are ready.
    """

    global BM25_INDEX
    global DOCUMENTS
    global CHROMA_COLLECTION

    # Fast path — already warm, no lock needed.
    if BM25_INDEX is not None and CHROMA_COLLECTION is not None:
        return

    with _INIT_LOCK:
        if BM25_INDEX is None:
            BM25_INDEX, DOCUMENTS = load_bm25()

        if CHROMA_COLLECTION is None:
            CHROMA_COLLECTION = load_chroma()

def bm25_search(
    query: str,
    bm25: BM25Okapi,
    documents: list[dict],
    top_k: int = TOP_K_BM25,
) -> list[dict]:
    """
    Retrieve the top matching documents using BM25.
    """

    query_tokens = tokenize(
        query
    )

    scores = bm25.get_scores(
        query_tokens
    )

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )[:top_k]

    results = []

    for index in ranked_indices:

        document = documents[index]
        
        if scores[index] <= 0:
            continue

        results.append(
            {
                "id": document["id"],
                "text": document["text"],
                "intent": document["intent"],
                "category": document["category"],
                "description": document["description"],
                "score": float(
                    scores[index]
                ),
            }
        )

    return results

def dense_search(
    query: str,
    collection: Collection,
    top_k: int = TOP_K_DENSE,
) -> list[dict]:
    """
    Retrieve the top matching documents using dense vector search.
    """

    embedding = generate_embedding(
        query
    )

    response = collection.query(
        query_embeddings=[
            embedding
        ],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    results = []

    documents = response["documents"][0]
    metadatas = response["metadatas"][0]
    ids = response["ids"][0]
    distances = response["distances"][0]

    for doc_id, text, metadata, distance in zip(
        ids,
        documents,
        metadatas,
        distances,
    ):

        results.append(
            {
                "id": doc_id,
                "text": text,
                "intent": metadata["intent"],
                "category": metadata["category"],
                "description": metadata["description"],
                "score": float(
                    1 / (1 + distance)
                ),
            }
        )

    return results

def reciprocal_rank_fusion(
    bm25_results: list[dict],
    dense_results: list[dict],
    top_k: int = TOP_K_RESULTS,
) -> list[dict]:
    """
    Combine BM25 and dense retrieval results using
    Reciprocal Rank Fusion (RRF).
    """

    fused_results = {}

    for rank, document in enumerate(
        bm25_results,
        start=1,
    ):

        doc_id = document["id"]

        if doc_id not in fused_results:

            fused_results[doc_id] = document.copy()

            fused_results[doc_id]["rrf_score"] = 0.0

        fused_results[doc_id]["rrf_score"] += (
            1 / (RRF_K + rank)
        )

    for rank, document in enumerate(
        dense_results,
        start=1,
    ):

        doc_id = document["id"]

        if doc_id not in fused_results:

            fused_results[doc_id] = document.copy()

            fused_results[doc_id]["rrf_score"] = 0.0

        fused_results[doc_id]["rrf_score"] += (
            1 / (RRF_K + rank)
        )

    ranked_results = sorted(
        fused_results.values(),
        key=lambda document: document["rrf_score"],
        reverse=True,
    )

    return ranked_results[:top_k]

def retrieve(
    query: str,
    top_k: int = TOP_K_RESULTS,
) -> list[dict]:
    """
    Retrieve the most relevant intent examples using
    hybrid retrieval.
    """
    initialize()

    bm25_results = bm25_search(
        query=query,
        bm25=BM25_INDEX,
        documents=DOCUMENTS,
        top_k=TOP_K_BM25,
    )

    dense_results = dense_search(
        query=query,
        collection=CHROMA_COLLECTION,
        top_k=TOP_K_DENSE,
    )

    return reciprocal_rank_fusion(
        bm25_results=bm25_results,
        dense_results=dense_results,
        top_k=top_k,
    )

def print_results(
    results: list[dict],
) -> None:
    """
    Pretty-print retrieval results.
    """

    for index, result in enumerate(
        results,
        start=1,
    ):

        print(
            f"{index}. "
            f"[{result['intent']}] "
            f"{result['category']} "
            f"(RRF={result['rrf_score']:.4f}, Score={result['score']:.4f})"
        )
        print(
            f"   {result['text']}"
        )

if __name__ == "__main__":

    query = input(
        "Query: "
    )

    results = retrieve(
        query,
    )

    print_results(
        results,
    )