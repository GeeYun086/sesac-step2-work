"""YouTube 영상을 검색하고 상세 정보를 조회하는 도구."""

from pathlib import Path
from typing import Any

import requests
from dotenv import dotenv_values
from langchain_core.tools import tool
from pydantic import BaseModel, Field


HERE = Path(__file__).resolve().parent
API_BASE_URL = "https://youtube.googleapis.com/youtube/v3"


class YouTubeSearchInput(BaseModel):
    """YouTube 검색어."""

    query: str = Field(description="찾을 영상의 검색어")


class YouTubeVideoDetailsInput(BaseModel):
    """상세 정보를 조회할 영상 ID."""

    video_id: str = Field(description="YouTube 영상 ID")


def _get_api_key() -> str | None:
    """과제 폴더와 상위 폴더의 .env에서 YouTube API 키를 읽는다."""
    folders = (HERE.parents[2], HERE.parents[1], HERE.parent, HERE)
    for folder in folders:
        env_path = folder / ".env"
        if env_path.exists():
            value = dotenv_values(env_path).get("YOUTUBE_API_KEY")
            if value:
                return value
    return None


def _api_error_message(data: Any) -> str:
    if not isinstance(data, dict):
        return "YouTube API 응답 형식이 올바르지 않습니다. 잠시 후 다시 시도해 주세요."

    error = data.get("error", {})
    if not isinstance(error, dict):
        return "YouTube API 요청에 실패했습니다. API 설정을 확인해 주세요."

    reasons = {
        entry.get("reason")
        for entry in error.get("errors", [])
        if isinstance(entry, dict)
    }
    if "quotaExceeded" in reasons or "dailyLimitExceeded" in reasons:
        return "오늘의 YouTube 검색 할당량을 모두 사용했습니다. 내일 다시 시도해 주세요."
    if "keyInvalid" in reasons or "keyExpired" in reasons:
        return "YOUTUBE_API_KEY가 올바른지 확인해 주세요."
    return "YouTube API 요청에 실패했습니다. 키와 요청 설정을 확인해 주세요."


def _request_api(endpoint: str, params: dict[str, str]) -> tuple[dict[str, Any] | None, str | None]:
    api_key = _get_api_key()
    if not api_key:
        return None, "YOUTUBE_API_KEY를 .env에 설정해 주세요."

    request_params = {**params, "key": api_key}
    try:
        response = requests.get(
            f"{API_BASE_URL}/{endpoint}",
            params=request_params,
            timeout=10,
        )
    except requests.RequestException:
        return None, "YouTube API에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요."

    try:
        data = response.json()
    except ValueError:
        return None, "YouTube API 응답을 읽을 수 없습니다. 잠시 후 다시 시도해 주세요."

    if not isinstance(data, dict):
        return None, "YouTube API 응답 형식이 올바르지 않습니다. 잠시 후 다시 시도해 주세요."
    if not response.ok or "error" in data:
        return None, _api_error_message(data)
    return data, None


@tool(args_schema=YouTubeSearchInput)
def search_youtube_videos(query: str) -> str:
    """검색어와 관련된 YouTube 영상의 제목, 채널, ID, 주소를 찾습니다."""
    query = query.strip()
    if not query:
        return "검색어를 입력해 주세요."

    data, error_message = _request_api(
        "search",
        {
            "part": "snippet",
            "q": query,
            "type": "video",
            "maxResults": "5",
            "regionCode": "KR",
            "relevanceLanguage": "ko",
        },
    )
    if error_message:
        return error_message

    items = data.get("items", [])
    if not items:
        return "검색된 영상이 없습니다. 검색어를 바꿔 주세요."

    results = []
    for item in items:
        video_id = item.get("id", {}).get("videoId")
        if not video_id:
            continue
        snippet = item.get("snippet", {})
        results.append(
            f"- 제목: {snippet.get('title', '제목 정보 없음')}\n"
            f"  채널: {snippet.get('channelTitle', '채널 정보 없음')}\n"
            f"  영상 ID: {video_id}\n"
            f"  주소: https://www.youtube.com/watch?v={video_id}"
        )

    if not results:
        return "검색 결과에서 영상 정보를 찾지 못했습니다. 검색어를 바꿔 주세요."
    return "검색된 영상:\n" + "\n".join(results)


@tool(args_schema=YouTubeVideoDetailsInput)
def get_youtube_video_details(video_id: str) -> str:
    """영상 ID로 YouTube 조회수, 좋아요 수, 길이를 조회합니다."""
    video_id = video_id.strip()
    if not video_id:
        return "영상 ID를 입력해 주세요."

    data, error_message = _request_api(
        "videos",
        {
            "part": "statistics,contentDetails",
            "id": video_id,
        },
    )
    if error_message:
        return error_message

    items = data.get("items", [])
    if not items:
        return "해당 영상의 상세 정보를 찾지 못했습니다. 영상 ID를 확인해 주세요."

    video = items[0]
    statistics = video.get("statistics", {})
    content_details = video.get("contentDetails", {})
    views = statistics.get("viewCount", "제공되지 않음")
    likes = statistics.get("likeCount", "제공되지 않음")
    duration = content_details.get("duration", "제공되지 않음")
    return (
        f"영상 ID: {video_id}\n"
        f"조회수: {views}\n"
        f"좋아요 수: {likes}\n"
        f"길이(ISO 8601): {duration}"
    )
