import json
from pathlib import Path

from langchain_core.documents import Document


def create_movie_documents():
    folder = Path(__file__).parent
    movies_path = folder / "outputs" / "movies_2026.json"
    output_path = folder / "outputs" / "movie_documents.json"
    movies = json.loads(movies_path.read_text(encoding="utf-8"))

    documents = []
    for movie in movies:
        release_date = movie["release_date"]
        document = Document(
            page_content=f"제목: {movie['title']}\n줄거리: {movie['overview']}",
            metadata={
                "movie_id": int(movie["id"]),
                "title": movie["title"],
                "release_date": release_date,
                "release_month": int(release_date[5:7]),
                "genre_ids": [int(genre_id) for genre_id in movie["genre_ids"]],
                "vote_average": float(movie["vote_average"]),
            },
        )
        documents.append(document)

    saved_documents = [
        {"page_content": document.page_content, "metadata": document.metadata}
        for document in documents
    ]
    output_path.write_text(
        json.dumps(saved_documents, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    first_metadata = documents[0].metadata
    metadata_types_match = all(
        isinstance(document.metadata["movie_id"], int)
        and isinstance(document.metadata["title"], str)
        and isinstance(document.metadata["release_date"], str)
        and isinstance(document.metadata["release_month"], int)
        and isinstance(document.metadata["genre_ids"], list)
        and all(isinstance(genre_id, int) for genre_id in document.metadata["genre_ids"])
        and isinstance(document.metadata["vote_average"], float)
        for document in documents
    )

    print(f"영화 수: {len(movies)}")
    print(f"Document 수: {len(documents)}")
    print(f"Document 수와 영화 수가 같음: {len(documents) == len(movies)}")
    print("첫 Document:")
    print(documents[0])
    print(
        "metadata 값 종류: movie_id=int, title=str, release_date=str, "
        "release_month=int, genre_ids=list[int], vote_average=float"
    )
    print(f"metadata 값 종류가 모두 정한 대로임: {metadata_types_match}")
    print(f"저장 파일: {output_path.relative_to(folder)}")


if __name__ == "__main__":
    create_movie_documents()
