"""여행 계획에 필요한 네 가지 스페셜리스트를 만듭니다."""

import os
from collections.abc import Callable
from pathlib import Path
from threading import Lock

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import ToolMessage
from langchain.tools.tool_node import ToolCallRequest
from langgraph.types import Command
from langchain_upstage import ChatUpstage

from travel_tools import BUDGET_TOOLS, PLACE_TOOLS, WEATHER_TOOLS

TOOL_LOCK = Lock()  # 모델이 여러 호출을 요청해도 외부 API 요청이 겹치지 않게 합니다.


@wrap_tool_call
def sequential_tool_call(request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolMessage | Command]) -> ToolMessage | Command:
    """여러 도구 요청이 겹치지 않도록 하나씩 실행합니다."""
    with TOOL_LOCK:
        return handler(request)


WEATHER_PROMPT = """당신은 여행 날씨 담당자입니다. 요청에 주어진 기준일로 상대 날짜를 해석하고,
영문 도시명과 YYYY-MM-DD 날짜로 get_forecast를 호출하세요. 날짜나 도시가 불명확하면 확인을 요청하세요.
반환된 지역과 국가가 요청 도시와 다르거나 일치 여부가 불확실하면 확인을 요청하세요.
날짜별 날씨, 최고·최저 기온, 강수 확률과 강수량, 비나 눈 여부, 출처와 조회일을 원본대로 전달하세요.
예보 범위 밖이나 조회 실패는 그대로 밝히고 날씨를 추측하지 마세요. 장소나 일정을 새로 추천하지 마세요."""

BUDGET_PROMPT = """당신은 여행 환율과 예산 담당자입니다. 환산은 convert_currency를, 산술 계산은
calculate를 사용하세요. 입력 금액과 통화, 계산식과 결과, 적용 환율과 기준일, 출처를 전달하세요.
주어지지 않은 숙소비나 기타 비용을 만들거나 임의로 배정하지 마세요. 필요한 값이 없으면 확인을 요청하고
조회나 계산에 실패하면 그 사실을 밝히세요. 여행 장소나 일정을 추천하지 마세요."""

PLACE_PROMPT = """당신은 여행지 안내 담당자입니다. 필요한 정보에 따라 travel_guide의 See, Do, Eat,
Sleep 항목을 조회하세요. 전달받은 날씨와 예산 조건을 고려하되 도구 결과에 근거한 장소와 활동만 제시하고
출처를 밝히세요. 도구 결과에 명시되지 않은 실내 여부를 상식이나 추정으로 판단하지 마세요.
실내 여부나 가격이 결과에 없으면 확인되지 않았다고 하세요. 확인되지 않은 활동을 실내 활동으로 분류하지 마세요.
도구는 한 번에 하나씩 호출하고 결과를 받은 뒤 다음 호출을 결정하세요. 없는 장소, 활동, 가격을
만들지 말고 조회 실패나 부족한 정보를 알리세요. 최종 일정표는 작성하지 마세요."""

PLACE_PROMPT += """\n장소를 요청받았고 도시를 알면 반드시 travel_guide를 호출하여 원문을 먼저 조회하세요.
장소 이름은 도구 결과의 영문 원문 그대로 적고 한국어 이름은 만들지 마세요."""

ITINERARY_PROMPT = """당신은 여행 일정표 담당자입니다. 사용자의 원래 요청과 전달받은 날씨, 환율·예산,
여행지 담당자의 답변만 사용해 날짜별 일정을 작성하세요. 날씨와 금액은 전달받은 값 그대로 사용하세요.
비나 눈이 오는 날은 전달받은 정보에서 실내로 명시적으로 확인된 활동만 실내 일정으로 배치하세요.
실내 여부가 불확실하거나 추정인 활동은 실내 일정에 배치하지 말고 별도의 확인 필요 목록에만 적으세요.
실내 활동이 확인되지 않으면 해당 시간은 실내 활동 확인 필요로 비워 두세요.
전달받지 않은 장소, 활동, 가격, 날씨를 만들지 마세요. 숙소 이동·짐 보관·식사 등도 전달받지 않았다면
일정에 추가하지 마세요. 예보, 가격, 실내 여부가 확인되지 않은 부분과 추가 확인 사항을 명시하세요."""

ITINERARY_PROMPT += """\n최종 답변은 JSON 객체 하나만 출력하세요. 형식은
{"days":[{"date":"YYYY-MM-DD","places":["검증된 목록의 영문 원문 이름"]}]}입니다.
요청된 모든 날짜를 한 번씩 포함하세요. 비나 눈이 없는 날짜에는 검증된 후보 중 실제 방문할 장소를 1~3개만 배치하세요.
실내 활동이 요청된 비나 눈이 오는 날짜에는 확인된 실내 후보가 없으면 places를 빈 배열로 두세요.
예보가 없는 날짜는 날씨를 추측하지 말고 후보를 배치할 수 있으며 날씨 확인이 필요합니다.
목록에 없는 장소나 설명, 가격, 시간은 추가하지 마세요."""


def load_project_env() -> None:
    """상위 프로젝트의 환경 설정에서 모델 인증 정보를 불러옵니다."""
    folders = [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]
    roots = [folder for folder in folders if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()]
    nearest = [folder for folder in folders if (folder / ".env").is_file()]
    for folder in (roots or nearest)[:1]:
        load_dotenv(folder / ".env", override=True)


def create_specialists() -> dict:
    """역할별 도구와 지시를 가진 스페셜리스트를 생성합니다."""
    load_project_env()
    if not os.getenv("UPSTAGE_API_KEY"):
        raise ValueError("UPSTAGE_API_KEY가 설정되지 않았습니다.")
    model = ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1",
                        api_key=os.getenv("UPSTAGE_API_KEY"), temperature=0)
    return {
        "날씨": create_agent(model=model, tools=WEATHER_TOOLS, system_prompt=WEATHER_PROMPT, middleware=[sequential_tool_call]),
        "환율·예산": create_agent(model=model, tools=BUDGET_TOOLS, system_prompt=BUDGET_PROMPT, middleware=[sequential_tool_call]),
        "여행지": create_agent(model=model, tools=PLACE_TOOLS, system_prompt=PLACE_PROMPT, middleware=[sequential_tool_call]),
        "일정표": create_agent(model=model, tools=[], system_prompt=ITINERARY_PROMPT),
    }
