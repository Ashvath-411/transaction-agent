import json
import pickle
from pathlib import Path
import hashlib
import re

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from rag.embeddings import generate_embeddings


CORPUS_PATH = Path("rag/intent_corpus.json")
INDEX_DIR = Path("rag/indexes")
CHROMA_DIR = INDEX_DIR / "chroma"
BM25_PATH = INDEX_DIR / "bm25.pkl"

COLLECTION_NAME = "intent_corpus"


def load_corpus() -> list[dict]:
    """
    Load the intent corpus from JSON.
    """

    with open(
        CORPUS_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)

def validate_corpus(
    documents: list[dict],
) -> None:
    """
    Validate the flattened corpus before indexing.
    """

    seen_ids = set()
    seen_texts = set()

    for document in documents:

        if not document["text"].strip():
            raise ValueError(
                "Empty example found in corpus."
            )

        if document["id"] in seen_ids:
            raise ValueError(
                f"Duplicate document id: {document['id']}"
            )

        if document["text"].lower() in seen_texts:
            raise ValueError(
                f"Duplicate example: {document['text']}"
            )

        seen_ids.add(
            document["id"]
        )

        seen_texts.add(
            document["text"].lower()
        )

def flatten_examples(
    corpus: list[dict],
) -> list[dict]:
    """
    Flatten the nested corpus into individual documents.
    """

    documents = []

    for intent_data in corpus:

        intent = intent_data["intent"]

        description = intent_data["description"]

        examples = intent_data["examples"]

        for category, sentences in examples.items():

            for index, sentence in enumerate(
                sentences,
                start=1,
            ):

                documents.append(
                    {
                        "id": hashlib.sha256(
                            f"{intent}:{category}:{sentence}".encode()
                        ).hexdigest(),
                        "text": sentence,
                        "intent": intent,
                        "category": category,
                        "description": description,
                    }
                )

    return documents


def build_chroma_index(
    documents: list[dict],
) -> None:
    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(
            anonymized_telemetry=False,
        ),
    )

    try:
        client.delete_collection(
            COLLECTION_NAME,
        )
    except Exception:
        pass

    collection = client.create_collection(
        COLLECTION_NAME,
    )

    texts = [
        document["text"]
        for document in documents
    ]

    embeddings = generate_embeddings(
        texts,
    )

    collection.add(
        ids=[
            document["id"]
            for document in documents
        ],
        embeddings=embeddings,
        documents=texts,
        metadatas=[
            {
                "intent": document["intent"],
                "category": document["category"],
                "description": document["description"],
            }
            for document in documents
        ],
    )           

def tokenize(
    text: str,
) -> list[str]:
    """
    Normalize and tokenize text for BM25.
    """

    text = text.lower()

    text = re.sub(
        r"[^\w\s]",
        " ",
        text,
    )

    return text.split()

def build_bm25_index(
    documents: list[dict],
) -> None:
    """
    Build and persist the BM25 index.
    """

    tokenized_corpus = [
        tokenize(
            document["text"]
        )
        for document in documents
    ]

    bm25 = BM25Okapi(
        tokenized_corpus
    )

    with open(
        BM25_PATH,
        "wb",
    ) as file:

        pickle.dump(
            {
                "bm25": bm25,
                "documents": documents,
            },
            file,
        )


def main() -> None:
    """
    Build all retrieval indexes.
    """

    print(
        "Loading corpus..."
    )

    corpus = load_corpus()

    print(
        "Flattening examples..."
    )

    documents = flatten_examples(
        corpus
    )

    validate_corpus(
        documents
    )

    print(
        "Building Chroma index..."
    )

    build_chroma_index(
        documents
    )

    print(
        "Building BM25 index..."
    )

    build_bm25_index(
        documents
    )

    print(
        f"Indexed {len(documents)} examples successfully."
    )


if __name__ == "__main__":
    main()