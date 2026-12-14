import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_upstage import UpstageEmbeddings


def search_movies(vector_store, query, filters=None, k=3):
    matches = vector_store.similarity_search_with_score(
        query,
        k=k,
        filter=filters,
    )
    results = []
    for document, distance in matches:
        metadata = document.metadata
        results.append(
            {
                "title": metadata["title"],
                "release_date": metadata["release_date"],
                "release_month": metadata["release_month"],
                "genre_ids": metadata["genre_ids"],
                "vote_average": metadata["vote_average"],
                "similarity": round(float(1.0 - distance), 4),
                "page_content": document.page_content,
            }
        )
    return results


def run_missions():
    load_dotenv()
    if not os.getenv("UPSTAGE_API_KEY"):
        raise ValueError("UPSTAGE_API_KEY가 설정되지 않았습니다.")

    folder = Path(__file__).parent
    vector_store = Chroma(
        collection_name="movie_vibe_2026",
        embedding_function=UpstageEmbeddings(model="solar-embedding-2"),
        persist_directory=str(folder / "chroma_db"),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )

    mission_c_filters = {
        "$and": [
            {"release_month": {"$in": [10, 11, 12]}},
            {"vote_average": {"$gte": 7.0}},
            {
                "$or": [
                    {"genre_ids": {"$contains": 10751}},
                    {"genre_ids": {"$contains": 16}},
                ]
            },
        ]
    }
    missions = [
        {
            "mission": "A",
            "query": "우주를 배경으로 한 영화",
            "filters": None,
        },
        {
            "mission": "B",
            "query": "가족이 함께 볼 영화",
            "filters": {"release_month": {"$eq": 11}},
        },
        {
            "mission": "C",
            "query": "가족이 함께 볼 영화",
            "filters": mission_c_filters,
        },
    ]

    mission_results = []
    for mission in missions:
        mission_results.append(
            {
                **mission,
                "results": search_movies(
                    vector_store,
                    mission["query"],
                    mission["filters"],
                    k=3,
                ),
            }
        )

    spring_filters = {
        "$and": [
            {"release_month": {"$in": [3, 4, 5]}},
            {"vote_average": {"$gte": 7.0}},
        ]
    }
    spring_query = "봄에 개봉한 평점 7점 이상 영화"
    spring_unfiltered = search_movies(vector_store, spring_query, k=3)
    spring_filtered = search_movies(vector_store, spring_query, spring_filters, k=3)
    filtered_results_match = all(
        result["release_month"] in [3, 4, 5] and result["vote_average"] >= 7.0
        for result in spring_filtered
    )

    output = {
        "missions": mission_results,
        "spring_rating_comparison": {
            "query": spring_query,
            "filters": spring_filters,
            "unfiltered_results": spring_unfiltered,
            "filtered_results": spring_filtered,
            "all_filtered_results_match": filtered_results_match,
        },
    }
    output_path = folder / "outputs" / "mission_results.json"
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"저장 파일: {output_path.relative_to(folder)}")


if __name__ == "__main__":
    run_missions()
