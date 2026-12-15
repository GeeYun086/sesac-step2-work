import time
import re
from functools import lru_cache
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from movie_documents import load_movie_documents
from movie_rag import get_llm

class MovieFilterSpec(BaseModel):
    director_names: list[str] = Field(default_factory=list, description="질문에 명시된 감독의 저장 표기. 한글 음역 질문도 이름 후보 가운데 대응하는 영어 표기를 선택")
    cast_names: list[str] = Field(default_factory=list, description="질문에 명시된 출연자의 저장 표기. 한글 음역 질문도 이름 후보 가운데 대응하는 원어 표기를 선택")
    genres: list[str] = Field(default_factory=list, description="질문에 명시된 장르의 저장 표기")
    genre_match: Literal["all", "any"] = "all"
    release_year: int | None = Field(default=None, description="개봉 연도 조건")
    release_months: list[int] = Field(default_factory=list, description="개봉 월 조건. 평점 숫자를 월로 넣지 말 것")
    original_language: str | None = Field(default=None, description="원어 코드 조건. 한국어는 ko, 영어는 en, 일본어는 ja")
    min_vote_average: float | None = Field(default=None, description="평점 최소값. '평점 7 이상'이면 7.0")
    max_vote_average: float | None = Field(default=None, description="평점 최대값")


FILTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """영화 검색 질문에서 명시된 메타데이터 조건만 추출합니다.
허용된 저장 값 중 질문과 일치하는 값을 그대로 복사합니다. 목록에 없는 이름, 장르, 원어 코드는 만들지 않습니다.
감독·출연 이름을 한글 음역으로 물었으면 그 발음과 가장 가까운 이름 후보의 영어/원어 저장 표기를 고릅니다. 예: 존 햄버그는 John Hamburg입니다. 후보 목록에서만 선택합니다.
계절은 봄 3~5월, 여름 6~8월, 가을 9~11월, 겨울 12·1·2월로 해석합니다.
한국 영화는 original_language=ko로, 영어 영화는 en으로 변환합니다. '평점 7 이상'은 min_vote_average=7, release_months는 비웁니다. 등급·인기 같은 평점 조건만 vote_average로 변환합니다. 질문에 없는 조건은 비워 둡니다.
genres가 여러 개이고 모두 요구하면 genre_match=all, 그중 하나라도 허용하면 any로 둡니다.

사용 가능한 장르: {genres}
사용 가능한 원어 코드: {languages}
감독 이름(저장 표기): {directors}
출연 이름(저장 표기): {cast}""",
        ),
        ("human", "질문: {question}"),
    ]
)


@lru_cache(maxsize=1)
def metadata_vocabulary() -> dict[str, list[str]]:
    documents = load_movie_documents()
    return {
        "genres": sorted(
            {value for document in documents for value in document.metadata["genres"]}
        ),
        "languages": sorted(
            {document.metadata["original_language"] for document in documents}
        ),
        "directors": sorted(
            {
                value
                for document in documents
                for key in ("directors", "directors_original")
                for value in document.metadata[key]
            }
        ),
        "cast": sorted(
            {
                value
                for document in documents
                for key in ("cast", "cast_original")
                for value in document.metadata[key]
            }
        ),
    }


@lru_cache(maxsize=1)
def _filter_chain():
    return FILTER_PROMPT | get_llm().with_structured_output(MovieFilterSpec)


def extract_movie_filter(question: str) -> MovieFilterSpec:
    vocabulary = metadata_vocabulary()
    for wait_seconds in (5, 10, 20, 40, None):
        try:
            spec = _filter_chain().invoke(
                {
                    "question": question,
                    "genres": vocabulary["genres"],
                    "languages": vocabulary["languages"],
                    "directors": vocabulary["directors"],
                    "cast": vocabulary["cast"],
                }
            )
            return _apply_explicit_conditions(question, spec)
        except Exception as error:
            is_rate_limit = "429" in str(error) or "RateLimit" in type(error).__name__
            if not is_rate_limit or wait_seconds is None:
                raise
            print(f"필터 추출 요청 한도에 도달했습니다. {wait_seconds}초 후 재시도합니다.")
            time.sleep(wait_seconds)


def _apply_explicit_conditions(question: str, spec: MovieFilterSpec) -> MovieFilterSpec:
    """Resolve unambiguous Korean date, rating, and language phrases deterministically."""
    text = question.replace(" ", "")
    if not re.search(r"감독|연출|director", text, re.IGNORECASE):
        spec.director_names = []
    if not re.search(r"출연|캐스팅|cast|주연", text, re.IGNORECASE):
        spec.cast_names = []
    asks_to_filter = bool(re.search(r"찾아|검색|추천|골라|목록|조건|보고싶", text)) or (
        "개봉" in text and bool(spec.genres)
    )
    asks_for_genre_value = bool(re.search(r"장르는?뭐|장르를?알려|장르가무엇", text))
    if not asks_to_filter or asks_for_genre_value:
        spec.genres = []
    season_months = {
        "봄": [3, 4, 5],
        "여름": [6, 7, 8],
        "가을": [9, 10, 11],
        "겨울": [12, 1, 2],
    }
    for season, months in season_months.items():
        if season in text and any(word in text for word in ("개봉", "출시", "나온")):
            spec.release_months = months
            break

    year_match = re.search(r"(20\d{2})년", text)
    if year_match:
        spec.release_year = int(year_match.group(1))
    month_matches = re.findall(r"(1[0-2]|0?[1-9])월", text)
    if month_matches:
        spec.release_months = [int(month) for month in month_matches]

    rating_match = re.search(r"평점(\d+(?:\.\d+)?)(?:점)?(이상|초과|이하|미만)", text)
    if rating_match:
        value = float(rating_match.group(1))
        operator = rating_match.group(2)
        spec.min_vote_average = value if operator in ("이상", "초과") else None
        spec.max_vote_average = value if operator in ("이하", "미만") else None
        # Ratings must never be mistaken for calendar months.
        if not month_matches and not year_match and not any(
            season in text and any(word in text for word in ("개봉", "출시", "나온"))
            for season in season_months
        ):
            spec.release_months = []

    language_names = {
        "한국어": "ko", "한국영화": "ko", "한국 영화": "ko", "영어": "en",
        "스페인어": "es", "프랑스어": "fr", "힌디어": "hi", "일본어": "ja",
        "루마니아어": "ro", "스웨덴어": "sv", "타밀어": "ta", "태국어": "th",
        "타갈로그어": "tl", "중국어": "zh",
    }
    language_context = any(word in text for word in ("원어", "언어")) or bool(
        re.search(r"한국영화(중|에서|만|의)", text)
    )
    if not language_context:
        spec.original_language = None
    for label, code in language_names.items():
        if label.replace(" ", "") in text and language_context:
            spec.original_language = code
            break
    return spec


def build_chroma_filter(
    spec: MovieFilterSpec,
) -> tuple[dict | None, str | None]:
    documents = load_movie_documents()
    vocabulary = metadata_vocabulary()
    conditions = []

    director_local = {
        name for document in documents for name in document.metadata["directors"]
    }
    director_original = {
        name for document in documents for name in document.metadata["directors_original"]
    }
    for name in dict.fromkeys(spec.director_names):
        alternatives = []
        if name in director_local:
            alternatives.append({"directors": {"$contains": name}})
        if name in director_original:
            alternatives.append({"directors_original": {"$contains": name}})
        if len(alternatives) == 1:
            conditions.append(alternatives[0])
        elif alternatives:
            conditions.append({"$or": alternatives})

    cast_local = {name for document in documents for name in document.metadata["cast"]}
    cast_original = {
        name for document in documents for name in document.metadata["cast_original"]
    }
    for name in dict.fromkeys(spec.cast_names):
        alternatives = []
        if name in cast_local:
            alternatives.append({"cast": {"$contains": name}})
        if name in cast_original:
            alternatives.append({"cast_original": {"$contains": name}})
        if len(alternatives) == 1:
            conditions.append(alternatives[0])
        elif alternatives:
            conditions.append({"$or": alternatives})

    valid_genres = [genre for genre in dict.fromkeys(spec.genres) if genre in vocabulary["genres"]]
    genre_conditions = [{"genres": {"$contains": genre}} for genre in valid_genres]
    if len(genre_conditions) == 1:
        conditions.append(genre_conditions[0])
    elif genre_conditions and spec.genre_match == "any":
        conditions.append({"$or": genre_conditions})
    else:
        conditions.extend(genre_conditions)

    if spec.original_language in vocabulary["languages"]:
        conditions.append({"original_language": {"$eq": spec.original_language}})

    valid_months = {month for month in spec.release_months if 1 <= month <= 12}
    has_release_filter = spec.release_year is not None or bool(valid_months)
    if has_release_filter:
        release_dates = sorted(
            {
                str(document.metadata["release_date"])
                for document in documents
                if (
                    spec.release_year is None
                    or int(str(document.metadata["release_date"])[:4]) == spec.release_year
                )
                and (
                    not valid_months
                    or int(str(document.metadata["release_date"])[5:7]) in valid_months
                )
            }
        )
        if not release_dates:
            return None, "no_movies_in_requested_release_period"
        conditions.append({"release_date": {"$in": release_dates}})

    if spec.min_vote_average is not None:
        conditions.append({"vote_average": {"$gte": float(spec.min_vote_average)}})
    if spec.max_vote_average is not None:
        conditions.append({"vote_average": {"$lte": float(spec.max_vote_average)}})

    if not conditions:
        return None, "no_valid_conditions"
    if len(conditions) == 1:
        return conditions[0], None
    return {"$and": conditions}, None
