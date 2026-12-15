import json
from pathlib import Path

from langchain_core.documents import Document


def movie_to_document(movie: dict) -> Document:
    page_content = "\n".join(
        [
            f"제목: {movie['title']}",
            f"원제: {movie['original_title']}",
            f"장르: {', '.join(movie['genres'])}",
            f"감독: {', '.join(movie['directors'])}",
            f"감독 원어: {', '.join(movie['directors_original'])}",
            f"출연: {', '.join(movie['cast'])}",
            f"출연 원어: {', '.join(movie['cast_original'])}",
            f"줄거리: {movie['overview']}",
        ]
    )
    metadata = {
        key: movie[key]
        for key in (
            "id",
            "title",
            "original_title",
            "release_date",
            "genres",
            "runtime",
            "vote_average",
            "vote_count",
            "original_language",
            "directors",
            "directors_original",
            "cast",
            "cast_original",
            "poster_path",
        )
    }
    return Document(page_content=page_content, metadata=metadata)


def load_movie_documents() -> list[Document]:
    data_path = Path(__file__).resolve().parent / "data" / "movies_2026.jsonl"
    with data_path.open(encoding="utf-8") as file:
        return [movie_to_document(json.loads(line)) for line in file if line.strip()]


if __name__ == "__main__":
    documents = load_movie_documents()
    print(f"Document 수: {len(documents)}")
