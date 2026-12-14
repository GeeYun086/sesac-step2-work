import json
import os
import re
from pathlib import Path

import requests
from dotenv import load_dotenv


def fetch_2026_movies():
    load_dotenv()
    token = os.getenv("TMDB_ACCESS_TOKEN")
    print(f"TMDB_ACCESS_TOKEN 설정 여부: {'설정됨' if token else '없음'}")

    if not token:
        raise ValueError("TMDB_ACCESS_TOKEN이 설정되지 않았습니다.")

    movies = []
    movie_ids = set()
    page = 1
    total_pages = 1

    while page <= total_pages and len(movies) < 30:
        response = requests.get(
            "https://api.themoviedb.org/3/discover/movie",
            params={
                "language": "ko-KR",
                "primary_release_date.gte": "2026-01-01",
                "primary_release_date.lte": "2026-12-31",
                "sort_by": "popularity.desc",
                "page": page,
            },
            headers={"Authorization": f"Bearer {token}"},
        )
        print(f"{page}페이지 응답 상태 코드: {response.status_code}")

        if response.status_code != 200:
            raise SystemExit("영화 목록을 가져오지 못했습니다. 응답 상태 코드를 확인해 주세요.")

        data = response.json()
        total_pages = data["total_pages"]

        for movie in data["results"]:
            title = movie.get("title", "")
            overview = movie.get("overview", "")
            release_date = movie.get("release_date", "")
            movie_id = movie["id"]

            if not release_date.startswith("2026-"):
                continue
            if not overview.strip() or not re.search(r"[가-힣]", title):
                continue
            if movie_id in movie_ids:
                continue

            movies.append(movie)
            movie_ids.add(movie_id)

        page += 1

    if len(movies) < 30:
        raise SystemExit(f"조건에 맞는 영화가 {len(movies)}편이라 30편을 채우지 못했습니다.")

    output_path = Path(__file__).parent / "outputs" / "movies_2026.json"
    output_path.write_text(
        json.dumps(movies, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"모은 영화 수: {len(movies)}")
    print("첫 영화:")
    print(json.dumps(movies[0], ensure_ascii=False, indent=2))
    print(f"개봉일이 모두 2026년: {all(movie['release_date'].startswith('2026-') for movie in movies)}")
    print(f"줄거리가 빈 영화가 없음: {all(movie['overview'].strip() for movie in movies)}")
    print(f"저장 파일: {output_path.relative_to(Path(__file__).parent)}")


if __name__ == "__main__":
    fetch_2026_movies()
