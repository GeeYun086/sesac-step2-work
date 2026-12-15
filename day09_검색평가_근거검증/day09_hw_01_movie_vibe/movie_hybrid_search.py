from functools import lru_cache

from kiwipiepy import Kiwi
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from movie_documents import load_movie_documents
from movie_metadata_filter import (
    MovieFilterSpec,
    build_chroma_filter,
    extract_movie_filter,
)
from movie_vector_store import get_vector_store


@lru_cache(maxsize=1)
def _kiwi() -> Kiwi:
    return Kiwi()


def _kiwi_terms(text: str) -> list[str]:
    return [
        token.form
        for token in _kiwi().tokenize(text)
        if token.tag.startswith("N") or token.tag in ("SL", "SN")
    ]


@lru_cache(maxsize=1)
def _movie_documents() -> list[Document]:
    return load_movie_documents()


def hybrid_search_movies(
    question: str,
    k: int = 3,
    filter_spec: MovieFilterSpec | None = None,
) -> tuple[list[Document], dict]:
    """Return top-k movies by RRF of Kiwi BM25 and Chroma semantic search."""
    spec = filter_spec or extract_movie_filter(question)
    requested_where, filter_reason = build_chroma_filter(spec)
    applied_where = requested_where
    documents = _movie_documents()

    if applied_where is not None:
        filtered_ids = set(
            get_vector_store()
            ._collection.get(where=applied_where, include=["metadatas"])["ids"]
        )
        candidates = [
            document
            for document in documents
            if str(document.metadata["id"]) in filtered_ids
        ]
        if not candidates:
            applied_where = None
            filter_reason = "no_movies_matched_filter"
            candidates = documents
    else:
        candidates = documents

    keyword_retriever = BM25Retriever.from_documents(
        candidates,
        preprocess_func=_kiwi_terms,
        k=k,
    )
    search_kwargs = {"k": k}
    if applied_where is not None:
        search_kwargs["filter"] = applied_where
    semantic_retriever = get_vector_store().as_retriever(
        search_kwargs=search_kwargs
    )
    hybrid_retriever = EnsembleRetriever(
        retrievers=[keyword_retriever, semantic_retriever],
        weights=[0.5, 0.5],
        id_key="id",
    )
    results = hybrid_retriever.invoke(question)[:k]

    return results, {
        "filter_spec": spec.model_dump(),
        "requested_where": requested_where,
        "applied_where": applied_where,
        "fallback_reason": filter_reason,
    }
