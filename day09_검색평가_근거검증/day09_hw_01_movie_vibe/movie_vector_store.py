from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from movie_documents import load_movie_documents

if TYPE_CHECKING:
    from movie_metadata_filter import MovieFilterSpec

COLLECTION_NAME = "movies_2026"
CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    embeddings = HuggingFaceEmbeddings(
        model_name="hotchpotch/bekko-embedding-v1-a25m",
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def ingest_movies() -> int:
    documents = load_movie_documents()
    ids = [str(document.metadata["id"]) for document in documents]
    get_vector_store().add_documents(documents=documents, ids=ids)
    return len(documents)


def search_movies(query: str, k: int = 3) -> list[tuple[Document, float]]:
    return get_vector_store().similarity_search_with_relevance_scores(query, k=k)


def search_movies_with_metadata_filter(
    question: str,
    k: int = 3,
    filter_spec: MovieFilterSpec | None = None,
) -> tuple[list[tuple[Document, float]], dict]:
    from movie_metadata_filter import build_chroma_filter, extract_movie_filter

    spec = filter_spec or extract_movie_filter(question)
    where, filter_reason = build_chroma_filter(spec)
    if where is None:
        return search_movies(question, k=k), {
            "spec": spec.model_dump(),
            "requested_where": None,
            "applied_where": None,
            "fallback_reason": filter_reason,
        }

    results = get_vector_store().similarity_search_with_relevance_scores(
        question, k=k, filter=where
    )
    if not results:
        return search_movies(question, k=k), {
            "spec": spec.model_dump(),
            "requested_where": where,
            "applied_where": None,
            "fallback_reason": "no_movies_matched_filter",
        }
    return results, {
        "spec": spec.model_dump(),
        "requested_where": where,
        "applied_where": where,
        "fallback_reason": None,
    }


if __name__ == "__main__":
    document_count = ingest_movies()
    vector_store = get_vector_store()
    stored_count = vector_store._collection.count()
    print(f"Document 수: {document_count}")
    print(f"벡터 DB 영화 수: {stored_count}")
    print(f"개수 일치: {document_count == stored_count}")

    query = "트로이 전쟁 후 가족에게 돌아가려는 영웅의 귀향 여정은?"
    print(f"질문: {query}")
    for document, similarity in search_movies(query, k=3):
        print(f"- {document.metadata['title']} (유사도: {similarity:.4f})")
