"""RAG answer function using the selected stage 9 search configuration."""

from movie_metadata_filter import extract_movie_filter
from movie_rag import UNKNOWN_ANSWER, answer_with_evidence
from movie_search_settings import search_with_setting

SELECTED_SEARCH_SETTING = "둘 다"


def answer_movie_question_with_selected_setting(question: str) -> dict:
    """Return the grounded answer and the same ordered documents for its evidence cards."""
    filter_spec = extract_movie_filter(question)
    retrieved = search_with_setting(
        SELECTED_SEARCH_SETTING,
        question,
        filter_spec,
    )
    documents = [document for document, _score in retrieved]
    answer = answer_with_evidence(question, documents)
    sources = [
        {
            "evidence_number": number,
            "title": document.metadata.get("title", "제목 정보 없음"),
            "original_title": document.metadata.get("original_title", ""),
            "release_date": document.metadata.get("release_date", ""),
            "genres": document.metadata.get("genres", []),
            "directors": document.metadata.get("directors", []),
            "vote_average": document.metadata.get("vote_average"),
            "overview": next(
                (
                    line.removeprefix("줄거리: ")
                    for line in document.page_content.splitlines()
                    if line.startswith("줄거리: ")
                ),
                "",
            ),
        }
        for number, document in enumerate(documents, start=1)
    ]
    if answer.strip() == UNKNOWN_ANSWER:
        sources = []
    return {"answer": answer, "sources": sources}
