"""한국 특일 정보와 날짜 계산 도구."""

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from dotenv import dotenv_values
from langchain_core.tools import tool
from pydantic import BaseModel, Field


HERE = Path(__file__).resolve().parent
SEOUL = ZoneInfo("Asia/Seoul")
API_BASE_URL = "http://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService"


class MonthInput(BaseModel):
    """특일 정보 조회 연도와 월."""

    year: int = Field(description="조회할 양력 연도(예: 2026)")
    month: int = Field(description="조회할 월(1부터 12까지)")


class TargetDateInput(BaseModel):
    """남은 날을 계산할 날짜."""

    target_date: str = Field(description="목표 날짜(YYYY-MM-DD 형식)")


def _get_data_go_kr_key() -> str | None:
    """과제 폴더와 상위 폴더의 .env에서 공공데이터포털 키를 읽는다."""
    folders = (HERE.parents[2], HERE.parents[1], HERE.parent, HERE)
    for folder in folders:
        env_path = folder / ".env"
        if env_path.exists():
            value = dotenv_values(env_path).get("DATA_GO_KR_KEY")
            if value:
                return value
    return None


def _get_special_days(operation: str, year: int, month: int) -> str:
    if not 1 <= month <= 12:
        return "월은 1부터 12까지 입력해 주세요."
    if not 1 <= year <= 9999:
        return "연도는 1부터 9999까지 입력해 주세요."

    service_key = _get_data_go_kr_key()
    if not service_key:
        return "DATA_GO_KR_KEY를 .env에 설정해 주세요."

    try:
        response = requests.get(
            f"{API_BASE_URL}/{operation}",
            params={
                "solYear": year,
                "solMonth": f"{month:02d}",
                "ServiceKey": service_key,
                "_type": "json",
            },
            timeout=10,
        )
        response.raise_for_status()
    except requests.RequestException:
        return "특일 정보 API에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요."

    try:
        data = response.json()
    except ValueError:
        return "특일 정보 API 응답을 읽을 수 없습니다. 잠시 후 다시 시도해 주세요."

    if not isinstance(data, dict):
        return "특일 정보 API 응답 형식이 올바르지 않습니다. 잠시 후 다시 시도해 주세요."
    result = data.get("response", {})
    if not isinstance(result, dict):
        return "특일 정보 API 응답 형식이 올바르지 않습니다. 잠시 후 다시 시도해 주세요."
    header = result.get("header", {})
    if header.get("resultCode") != "00":
        message = header.get("resultMsg", "알 수 없는 오류")
        return f"특일 정보 API 조회에 실패했습니다: {message}"

    body = result.get("body", {})
    items_container = body.get("items", {})
    items = items_container.get("item", "") if isinstance(items_container, dict) else ""
    if not items:
        label = "공휴일" if operation == "getHoliDeInfo" else "기념일"
        return f"{year}년 {month}월에는 조회된 {label}이 없습니다."
    if isinstance(items, dict):
        items = [items]

    lines = [f"{year}년 {month}월 조회 결과:"]
    for item in items:
        lines.append(
            f"- {item.get('locdate', '')}: {item.get('dateName', '')} "
            f"(dateKind={item.get('dateKind', '')}, "
            f"isHoliday={item.get('isHoliday', '')})"
        )
    return "\n".join(lines)


@tool(args_schema=MonthInput)
def get_korean_holidays(year: int, month: int) -> str:
    """한국천문연구원 특일 정보 API에서 해당 연도와 월의 공휴일을 조회합니다."""
    return _get_special_days("getHoliDeInfo", year, month)


@tool(args_schema=MonthInput)
def get_korean_anniversaries(year: int, month: int) -> str:
    """한국천문연구원 특일 정보 API에서 해당 연도와 월의 기념일을 조회합니다."""
    return _get_special_days("getAnniversaryInfo", year, month)


@tool(args_schema=TargetDateInput)
def count_days_until(target_date: str) -> str:
    """오늘부터 목표 날짜까지 남은 날 수를 계산합니다(YYYY-MM-DD)."""
    try:
        if len(target_date) != 10:
            raise ValueError
        target = date.fromisoformat(target_date)
    except (TypeError, ValueError):
        return "날짜를 YYYY-MM-DD 형식의 올바른 날짜로 입력해 주세요."

    today = datetime.now(SEOUL).date()
    remaining_days = (target - today).days
    if remaining_days < 0:
        return f"{target_date}은(는) 지난 날짜입니다. 미래 날짜를 입력해 주세요."
    if remaining_days == 0:
        return f"{target_date}은(는) 오늘입니다. 남은 날은 0일입니다."
    return f"오늘부터 {target_date}까지 {remaining_days}일 남았습니다."
