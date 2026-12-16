"""The four filtered retrieval configurations used in stage 9."""

from langchain_core.documents import Document

from movie_hybrid_search import hybrid_search_movies
from movie_metadata_filter import MovieFilterSpec
from movie_reranker import rerank_movies
from movie_vector_store import search_movies_with_metadata_filter

SETTINGS = ("기법 없음", "하이브리드만", "리랭킹만", "둘 다")


def search_with_setting(
    setting: str,
    question: str,
    filter_spec: MovieFilterSpec,
) -> list[tuple[Document, float | None]]:
    """Search with one named configuration, reusing the supplied metadata filter."""
    if setting not in SETTINGS:
        raise ValueError(f"알 수 없는 검색 설정: {setting}")

    if setting in ("기법 없음", "리랭킹만"):
        k = 10 if setting == "리랭킹만" else 3
        retrieved, _ = search_movies_with_metadata_filter(
            question, k=k, filter_spec=filter_spec
        )
        if setting == "리랭킹만":
            return rerank_movies(question, [doc for doc, _ in retrieved], k=3)
        return [(doc, float(score)) for doc, score in retrieved]

    k = 10 if setting == "둘 다" else 3
    documents, _ = hybrid_search_movies(question, k=k, filter_spec=filter_spec)
    if setting == "둘 다":
        return rerank_movies(question, documents, k=3)
    return [(doc, None) for doc in documents]
