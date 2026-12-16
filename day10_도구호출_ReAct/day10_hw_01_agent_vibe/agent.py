"""일정과 공부 도우미 에이전트."""

import os
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from dotenv import dotenv_values
from langchain.agents import create_agent
from langchain_upstage import ChatUpstage

from calendar_tools import (
    count_days_until,
    get_korean_anniversaries,
    get_korean_holidays,
)
from todo_tools import add_todo, list_todos
from youtube_tools import get_youtube_video_details, search_youtube_videos


HERE = Path(__file__).resolve().parent
SEOUL = ZoneInfo("Asia/Seoul")
TOOLS = [
    get_korean_holidays,
    get_korean_anniversaries,
    count_days_until,
    add_todo,
    list_todos,
    search_youtube_videos,
    get_youtube_video_details,
]


def _load_upstage_api_key() -> None:
    """과제 폴더와 상위 폴더의 .env에서 Upstage 키를 읽는다."""
    folders = (HERE.parents[2], HERE.parents[1], HERE.parent, HERE)
    for folder in folders:
        env_path = folder / ".env"
        if env_path.exists():
            value = dotenv_values(env_path).get("UPSTAGE_API_KEY")
            if value:
                os.environ["UPSTAGE_API_KEY"] = value
                return


def _build_system_prompt(today: str) -> str:
    return f"""[역할]
너는 사용자의 일정과 공부를 돕는 한국어 도우미다. 연결된 도구로 확인한 정보를 바탕으로 답한다.

[규칙]
- 오늘 날짜는 {today}이며 기준 시간대는 Asia/Seoul이다. 오늘, 내일, 이번 달 같은 표현은 이 날짜를 기준으로 해석한다.
- 공휴일은 get_korean_holidays, 기념일은 get_korean_anniversaries로 조회한다.
- 날짜까지 남은 날은 count_days_until로 계산한다.
- 할 일 등록은 add_todo, 조회는 list_todos를 사용한다. 등록에 필요한 내용이나 날짜가 빠졌으면 먼저 사용자에게 묻는다.
- 영상 검색은 search_youtube_videos를 사용한다. 조회수, 좋아요 수, 길이가 필요할 때 검색 결과의 영상 ID로 get_youtube_video_details를 호출한다.
- 도구 결과에 없는 날짜, 숫자, 영상 정보는 추측하거나 기억으로 채우지 않는다.
- 도구가 결과 없음이나 오류 안내를 반환하면 성공한 것처럼 말하지 말고 그 안내를 사용자에게 전달한다.

[출력 형식]
- 한국어로 결과를 간결하게 답한다.
- 특일은 날짜와 이름, 할 일은 날짜와 내용을 표시한다.
- 영상은 제목, 채널, 주소를 표시한다. 상세 정보가 요청된 경우에만 조회수, 좋아요 수, 길이를 덧붙인다.
- 결과를 찾지 못했거나 도구가 실패하면 그 사실을 분명히 알린다."""


def run_agent(messages: list[Any]) -> dict:
    """대화 메시지를 에이전트에 전달하고 전체 실행 결과를 돌려준다."""
    _load_upstage_api_key()
    today = datetime.now(SEOUL).date().isoformat()
    model = ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1")
    agent = create_agent(
        model=model,
        tools=TOOLS,
        system_prompt=_build_system_prompt(today),
    )
    return agent.invoke({"messages": messages})
