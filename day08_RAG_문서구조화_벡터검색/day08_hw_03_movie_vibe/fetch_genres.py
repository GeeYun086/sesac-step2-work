import os
import json
from pathlib import Path

import requests
from dotenv import load_dotenv


def fetch_and_save_genres():
    load_dotenv()
    token = os.getenv("TMDB_ACCESS_TOKEN")
    print(f"TMDB_ACCESS_TOKEN 설정 여부: {'설정됨' if token else '없음'}")

    if not token:
        raise ValueError("TMDB_ACCESS_TOKEN이 설정되지 않았습니다.")

    response = requests.get(
        "https://api.themoviedb.org/3/genre/movie/list",
        params={"language": "ko-KR"},
        headers={"Authorization": f"Bearer {token}"},
    )
    print(f"장르 목록 응답 상태 코드: {response.status_code}")

    if response.status_code != 200:
        raise SystemExit("장르 목록을 저장하지 못했습니다. 응답 상태 코드를 확인해 주세요.")

    data = response.json()
    output_path = Path(__file__).parent / "outputs" / "genres.json"
    output_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for genre in data["genres"]:
        print(genre["name"])


if __name__ == "__main__":
    fetch_and_save_genres()
