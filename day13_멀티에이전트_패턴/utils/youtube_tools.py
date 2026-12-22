"""노트북이 가져와 씁니다. 이 파일은 고치지 않습니다.

13일차 노트북 02 와 03 의 유튜브 영상 수집입니다. 10일차 노트북 01 응용 2 에서 만든 영상 검색과 상세 조회를 이어, 검색어 하나로 영상 20개의 제목, 채널, 조회수, 좋아요 수, 길이를 모읍니다.

- collect_videos: 영상을 모아 리스트로 돌려주는 함수입니다. 노트북 02 의 영상 수집 노드가 부릅니다.
- search_youtube: collect_videos 를 모델이 부를 수 있게 만든 도구입니다. 에이전트 도구 방식 수퍼바이저에 붙입니다.
- save_videos: 검색어 여러 개로 영상을 모아 유튜브가 준 값 그대로 CSV 파일로 저장합니다. 노트북 03 의 영상 수집 노드가 부릅니다.
- 모은 영상은 COLLECTED 에 담아 두고, 분석 도구(utils/video_tools.py)가 읽습니다.
- 키는 저장소 맨 위 .env 의 YOUTUBE_API_KEY 를 씁니다(노트북 준비 셀의 load_env() 가 먼저 읽어 둡니다).
- 검색은 하루 100번까지라, 같은 검색어는 다시 검색하지 않고 앞서 모은 영상을 씁니다.
"""

import csv
import os
import re

import requests
from langchain_core.tools import tool

YT_URL = "https://www.googleapis.com/youtube/v3"  # 유튜브 Data API 주소(뒤에 /search, /videos 를 붙입니다)
SAVED = {}  # 검색어: 그 검색어로 모은 영상 리스트
FOUND_IDS = {}  # 검색어: 그 검색어로 찾은 영상 id 리스트(save_videos 가 씁니다)
COLLECTED = {"query": "", "videos": []}  # 가장 최근에 모은 영상. 분석 도구가 읽습니다


def request_items(path, params):
    """유튜브 API 를 불러 items 리스트를 돌려줍니다. 실패하면 안내 문장을 출력하고 빈 리스트를 돌려줍니다."""
    headers = {"X-Goog-Api-Key": os.getenv("YOUTUBE_API_KEY", "")}  # 키는 주소에 넣지 않아 오류 글에 남지 않습니다
    response = requests.get(YT_URL + path, params=params, headers=headers, timeout=10)
    if response.status_code != 200:  # 키 문제나 할당량
        print(f"유튜브 요청에 실패했습니다(상태 코드 {response.status_code}). .env 의 YOUTUBE_API_KEY 와 하루 할당량을 확인합니다.")
        return []
    return response.json()["items"]


def to_seconds(duration):
    """"PT6M46S" 꼴의 길이를 초로 바꿉니다."""
    parts = re.findall(r"(\d+)([HMS])", duration)  # "PT6M46S" 에서 [("6", "M"), ("46", "S")]
    return sum(int(number) * {"H": 3600, "M": 60, "S": 1}[unit] for number, unit in parts)


def collect_videos(query, count=20):
    """검색어로 유튜브 영상을 찾아 영상마다 제목, 채널, 조회수, 좋아요 수, 길이(초)를 담은 리스트로 돌려줍니다. 찾지 못하면 빈 리스트입니다."""
    if query not in SAVED:
        found = request_items("/search", {"part": "snippet", "q": query, "type": "video", "maxResults": count,
                                          "regionCode": "KR", "relevanceLanguage": "ko"})
        video_ids = ",".join(item["id"]["videoId"] for item in found)
        details = request_items("/videos", {"part": "snippet,statistics,contentDetails", "id": video_ids}) if video_ids else []
        videos = [{"title": item["snippet"]["title"],
                   "channel": item["snippet"]["channelTitle"],
                   "views": int(item["statistics"].get("viewCount", 0)),
                   "likes": int(item["statistics"].get("likeCount", 0)),  # 좋아요를 숨긴 영상은 0
                   "seconds": to_seconds(item["contentDetails"]["duration"])} for item in details]
        if videos:  # 찾지 못한 검색은 담아 두지 않습니다
            SAVED[query] = videos
    COLLECTED.update(query=query, videos=SAVED.get(query, []))
    return COLLECTED["videos"]


def save_videos(queries, path, count=50):
    """검색어마다 영상을 count개까지 찾아 겹치는 영상을 빼고, 유튜브가 준 값을 고치지 않은 채 CSV 파일로 저장합니다. 저장한 영상 수를 돌려줍니다."""
    for query in queries:
        if not FOUND_IDS.get(query):
            found = request_items("/search", {"part": "snippet", "q": query, "type": "video", "maxResults": count,
                                              "regionCode": "KR", "relevanceLanguage": "ko"})
            FOUND_IDS[query] = [item["id"]["videoId"] for item in found]
    video_ids = list(dict.fromkeys(video_id for query in queries for video_id in FOUND_IDS[query]))  # 겹치는 영상은 하나만
    rows = []
    for start in range(0, len(video_ids), 50):  # 상세 조회는 한 번에 50개까지
        details = request_items("/videos", {"part": "snippet,statistics,contentDetails", "id": ",".join(video_ids[start:start + 50])})
        rows += [{"video_id": item["id"],
                  "title": item["snippet"]["title"],
                  "channel": item["snippet"]["channelTitle"],
                  "published_at": item["snippet"]["publishedAt"],
                  "duration": item["contentDetails"].get("duration"),
                  "views": item["statistics"].get("viewCount"),
                  "likes": item["statistics"].get("likeCount"),  # 숨긴 값은 빈칸
                  "comments": item["statistics"].get("commentCount")} for item in details]
    if rows:
        with open(path, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return len(rows)


@tool
def search_youtube(query: str) -> str:
    """유튜브에서 영상을 찾아 모읍니다. 스페셜리스트는 여기서 모은 영상만 분석하므로 가장 먼저 부릅니다. query 에는 찾을 주제만 두세 낱말로 적습니다."""
    videos = collect_videos(query)
    if not videos:
        return f"'{query}' 로 영상을 모으지 못했습니다. 다시 찾거나 스페셜리스트에게 맡기지 말고, 영상을 모으지 못했다고 사용자에게 알립니다."
    return f"검색어 '{query}' 로 유튜브 영상 {len(videos)}개를 모았습니다. 이제 스페셜리스트에게 분석을 맡길 수 있습니다."
