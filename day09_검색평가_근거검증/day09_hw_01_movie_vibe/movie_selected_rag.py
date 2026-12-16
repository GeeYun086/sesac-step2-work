"""RAG answer function using the selected stage 9 search configuration."""

from movie_metadata_filter import extract_movie_filter
from movie_rag import answer_with_evidence
from movie_search_settings import search_with_setting

SELECTED_SEARCH_SETTING = "둘 다"


def answer_movie_question_with_selected_setting(question: str) -> str:
    """Apply the selected metadata-filtered search, then answer from its evidence."""
    filter_spec = extract_movie_filter(question)
    retrieved = search_with_setting(
        SELECTED_SEARCH_SETTING,
        question,
        filter_spec,
    )
    documents = [document for document, _score in retrieved]
    return answer_with_evidence(question, documents)
