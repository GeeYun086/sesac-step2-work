import json
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage, UpstageEmbeddings
from pydantic import BaseModel, Field

from search_movies import search_movies


class QuestionConditions(BaseModel):
    search_query: str = Field(description="질문의 의미 검색에 사용할 짧은 검색어")
    genre_names: list[str] = Field(
        default_factory=list,
        description="질문에 나온 장르 이름. 제공된 장르 목록의 이름을 그대로 사용",
    )
    genre_match: Literal["any", "all"] = Field(
        default="any",
        description="여러 장르가 있으면 하나라도 포함할지(any), 모두 포함할지(all)",
    )
    release_months: list[int] = Field(
        default_factory=list,
        description="개봉 시기에 해당하는 월 목록. 봄은 3, 4, 5월",
    )
    min_vote_average: float | None = Field(
        default=None,
        description="질문에 나온 최소 평점. 최소 평점 조건이 없으면 null",
    )


def conditions_to_filter(conditions, genre_name_to_id):
    filter_groups = []

    if conditions.release_months:
        months = list(dict.fromkeys(conditions.release_months))
        if any(month < 1 or month > 12 for month in months):
            raise ValueError("개봉 월은 1부터 12 사이여야 합니다.")
        if len(months) == 1:
            filter_groups.append({"release_month": {"$eq": months[0]}})
        else:
            filter_groups.append({"release_month": {"$in": months}})

    if conditions.min_vote_average is not None:
        filter_groups.append(
            {"vote_average": {"$gte": conditions.min_vote_average}}
        )

    if conditions.genre_names:
        genre_ids = [genre_name_to_id[name] for name in conditions.genre_names]
        genre_filters = [
            {"genre_ids": {"$contains": genre_id}}
            for genre_id in genre_ids
        ]
        if len(genre_filters) == 1:
            filter_groups.append(genre_filters[0])
        elif conditions.genre_match == "all":
            filter_groups.append({"$and": genre_filters})
        else:
            filter_groups.append({"$or": genre_filters})

    if not filter_groups:
        return None
    if len(filter_groups) == 1:
        return filter_groups[0]
    return {"$and": filter_groups}


def movie_matches_conditions(movie, conditions, genre_name_to_id):
    if conditions.release_months and movie["release_month"] not in conditions.release_months:
        return False
    if (
        conditions.min_vote_average is not None
        and movie["vote_average"] < conditions.min_vote_average
    ):
        return False

    genre_ids = [genre_name_to_id[name] for name in conditions.genre_names]
    if genre_ids:
        movie_genre_ids = movie["genre_ids"]
        if conditions.genre_match == "all":
            if not all(genre_id in movie_genre_ids for genre_id in genre_ids):
                return False
        elif not any(genre_id in movie_genre_ids for genre_id in genre_ids):
            return False

    return True


def recommend_movie_report(question, chat_model=None, vector_store=None):
    load_dotenv()
    if not os.getenv("UPSTAGE_API_KEY"):
        raise ValueError("UPSTAGE_API_KEY가 설정되지 않았습니다.")

    folder = Path(__file__).parent
    genre_data = json.loads(
        (folder / "outputs" / "genres.json").read_text(encoding="utf-8")
    )
    genre_name_to_id = {genre["name"]: genre["id"] for genre in genre_data["genres"]}
    genre_data_by_id = {genre["id"]: genre["name"] for genre in genre_data["genres"]}
    allowed_genres = ", ".join(genre_name_to_id)

    if chat_model is None:
        chat_model = ChatUpstage(model="solar-mini-4-5")
    condition_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "질문에서 의미 검색어와 장르, 개봉 월, 최소 평점 조건을 추출하세요. "
                "search_query에는 줄거리 의미를 검색할 짧은 말만 남기세요. "
                "장르 이름은 다음 목록에서만 고르세요: {allowed_genres}. "
                "봄은 3, 4, 5월로 바꾸세요. 조건이 없으면 목록은 비우고 "
                "최소 평점은 null로 두세요.",
            ),
            ("human", "질문: {question}"),
        ]
    )
    condition_chain = condition_prompt | chat_model.with_structured_output(
        QuestionConditions
    )
    conditions = condition_chain.invoke(
        {"question": question, "allowed_genres": allowed_genres}
    )

    filters = conditions_to_filter(conditions, genre_name_to_id)
    if vector_store is None:
        vector_store = Chroma(
            collection_name="movie_vibe_2026",
            embedding_function=UpstageEmbeddings(model="solar-embedding-2"),
            persist_directory=str(folder / "chroma_db"),
            collection_configuration={"hnsw": {"space": "cosine"}},
        )
    movies = search_movies(
        vector_store,
        conditions.search_query,
        filters=filters,
        k=3,
    )

    if not movies:
        answer = "질문 조건에 맞는 영화를 찾지 못했습니다."
    else:
        context_movies = []
        for movie in movies:
            genre_names = [genre_data_by_id[genre_id] for genre_id in movie["genre_ids"]]
            overview = movie["page_content"].partition("줄거리: ")[2]
            context_movies.append(
                {
                    "title": movie["title"],
                    "release_date": movie["release_date"],
                    "genres": genre_names,
                    "vote_average": movie["vote_average"],
                    "overview": overview,
                }
            )

        answer_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "검색된 영화만 추천하세요. 제공된 후보 밖의 제목이나 사실을 추가하지 마세요. "
                    "한국어로 답하고, 영화마다 제목을 굵게 표시한 뒤 개봉일, 장르, 평점과 "
                    "줄거리에 근거한 한 문장 이유를 붙이세요.",
                ),
                (
                    "human",
                    "질문: {question}\n검색된 영화 후보(JSON): {movies}",
                ),
            ]
        )
        answer = (answer_prompt | chat_model).invoke(
            {"question": question, "movies": json.dumps(context_movies, ensure_ascii=False)}
        ).content

    filters_match = (
        all(movie_matches_conditions(movie, conditions, genre_name_to_id) for movie in movies)
        if movies
        else None
    )
    found_movies = [
        {
            "title": movie["title"],
            "release_date": movie["release_date"],
            "genre_names": [genre_data_by_id[genre_id] for genre_id in movie["genre_ids"]],
            "vote_average": movie["vote_average"],
            "similarity": movie["similarity"],
            "overview": movie["page_content"].partition("줄거리: ")[2],
        }
        for movie in movies
    ]
    return {
        "question": question,
        "search_query": conditions.search_query,
        "genre_names": conditions.genre_names,
        "genre_match": conditions.genre_match,
        "release_months": conditions.release_months,
        "min_vote_average": conditions.min_vote_average,
        "chroma_filter": filters,
        "found_movies": found_movies,
        "all_found_movies_match_filters": filters_match,
        "answer": answer,
    }


def recommend_movie(question):
    return recommend_movie_report(question)["answer"]


if __name__ == "__main__":
    questions = [
        "봄에 개봉한 평점 8점 이상 SF 영화를 추천해 줘.",
        "10~12월에 개봉한 가족 또는 애니메이션 영화 중 평점 7점 이상을 추천해 줘.",
        "11월에 개봉한 평점 7.5 이상 액션 영화를 추천해 줘.",
    ]
    reports = [recommend_movie_report(question) for question in questions]
    print(json.dumps(reports, ensure_ascii=False, indent=2))
