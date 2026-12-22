"""제공 파일: 날씨 예보(Open-Meteo), 환율(유럽중앙은행 기준 환율, Frankfurter 로 받음), 여행 안내(Wikivoyage)를 키 없이 부르는 도구와 계산 도구입니다.

이 파일은 고치지 않고 읽고 가져다 씁니다. 모델 없이 직접 불러 보려면 이 폴더에서 실행합니다: uv run python tests/test_travel_tools.py
"""

import ast
import operator
import re
from datetime import date, timedelta
from functools import lru_cache
from typing import Literal

import requests
from langchain_core.tools import tool

USER_AGENT = "sesac-travel-planner/0.1 (https://github.com/GeeYun086/sesac-step2-work)"  # 괄호 안을 내 GitHub 저장소 주소로 바꿉니다
FORECAST_DAYS = 16  # 예보가 있는 날 수(오늘 포함)
GUIDE_CHARS = 2500  # 여행 안내 절 하나의 최대 글자 수

WEATHER_NAMES = {0: "맑음", 1: "대체로 맑음", 2: "구름 조금", 3: "흐림", 45: "안개", 48: "안개", 51: "약한 이슬비", 53: "이슬비",
                 55: "강한 이슬비", 56: "어는 이슬비", 57: "어는 이슬비", 61: "약한 비", 63: "비", 65: "강한 비", 66: "어는 비",
                 67: "어는 비", 71: "약한 눈", 73: "눈", 75: "강한 눈", 77: "싸락눈", 80: "약한 소나기", 81: "소나기", 82: "강한 소나기",
                 85: "눈 소나기", 86: "강한 눈 소나기", 95: "뇌우", 96: "우박 뇌우", 99: "우박 뇌우"}  # WMO 날씨 코드(Open-Meteo 문서의 표)
WET_CODES = set(range(51, 68)) | set(range(71, 78)) | set(range(80, 87)) | {95, 96, 99}  # 비나 눈이 오는 날씨 코드
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}  # 계산 도구가 허용하는 연산


def find_city(city):
    """Open-Meteo 지오코딩으로 도시 이름의 후보 다섯 가운데 인구가 가장 많은 곳을 돌려줍니다. 없으면 None 입니다."""
    response = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                            params={"name": city, "count": 5, "language": "ko"}, timeout=20)
    response.raise_for_status()
    results = response.json().get("results", [])  # 같은 이름의 산이나 작은 마을도 함께 옵니다
    return max(results, key=lambda place: place.get("population", 0), default=None)


@tool
def get_forecast(city: str, start_date: str, end_date: str) -> str:
    """도시의 날짜별 날씨 예보(날씨, 최고와 최저 기온, 강수 확률, 강수량, 비 여부)를 Open-Meteo 에서 받습니다. city 는 영어 도시 이름(예: Tokyo), 날짜는 YYYY-MM-DD 입니다. 예보는 오늘부터 15일 뒤까지만 있습니다."""
    last_day = date.today() + timedelta(days=FORECAST_DAYS - 1)
    if date.fromisoformat(start_date) < date.today() or date.fromisoformat(end_date) > last_day:
        return f"예보 범위 밖입니다. 예보는 오늘({date.today()})부터 {last_day} 까지만 있습니다. 요청한 날짜: {start_date} ~ {end_date}"
    place = find_city(city)
    if place is None:
        return f"'{city}' 도시를 찾지 못했습니다. 영어 도시 이름으로 다시 부릅니다."
    response = requests.get("https://api.open-meteo.com/v1/forecast", timeout=20, params={
        "latitude": place["latitude"], "longitude": place["longitude"], "timezone": place["timezone"],
        "start_date": start_date, "end_date": end_date,
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum"})
    response.raise_for_status()
    daily = response.json()["daily"]
    lines = [f"{place['name']}({place.get('admin1', '')}, {place.get('country', '')}) 날씨 예보, 출처 Open-Meteo, 받은 날 {date.today()}"]
    for day, code, high, low, chance, rain in zip(daily["time"], daily["weather_code"], daily["temperature_2m_max"],
                                                  daily["temperature_2m_min"], daily["precipitation_probability_max"], daily["precipitation_sum"]):
        rainy = "비나 눈 옴" if code in WET_CODES else "비나 눈 없음"
        lines.append(f"{day}: {WEATHER_NAMES.get(code, code)}({rainy}), 최고 {high}도, 최저 {low}도, 강수 확률 {chance}%, 강수량 {rain}mm")
    return "\n".join(lines)


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """금액을 다른 통화로 바꿉니다. 통화는 세 글자 코드(예: KRW, JPY, USD, THB)이고, 환율은 유럽중앙은행(ECB)의 기준 환율입니다. 영업일에만 발표하므로 기준일이 오늘보다 하루쯤 늦을 수 있습니다."""
    response = requests.get(f"https://api.frankfurter.dev/v2/rate/{from_currency}/{to_currency}",
                            params={"providers": "ecb"}, headers={"User-Agent": USER_AGENT}, timeout=20)  # 환율 출처를 유럽중앙은행으로 고정
    if response.status_code != 200:
        return f"환율을 받지 못했습니다: {response.text}"
    data = response.json()  # 예: {"date": "2026-12-18", "base": "KRW", "quote": "JPY", "rate": 0.12007}
    converted = round(amount * data["rate"])
    return (f"{amount:,.0f} {from_currency} = {converted:,} {to_currency} "
            f"(환율 1 {from_currency} = {data['rate']} {to_currency}, {data['date']} 기준, 유럽중앙은행(ECB) 기준 환율, Frankfurter 로 받음)")


@tool
def calculate(expression: str) -> str:
    """더하기, 빼기, 곱하기, 나누기와 괄호만 든 계산식(예: (96056 - 2 * 20000) / 3)을 계산해 반올림한 정수로 돌려줍니다. 숫자에 쉼표를 넣지 않습니다."""
    if not re.fullmatch(r"[\d\s.+\-*/()]+", expression):
        return f"계산하지 못했습니다: '{expression}'. 숫자, + - * /, 괄호만 씁니다."
    value = evaluate(ast.parse(expression, mode="eval").body)
    return f"{expression} = {round(value):,}" if value is not None else f"계산하지 못했습니다: '{expression}'"


def evaluate(node):
    """계산식 트리를 숫자와 사칙연산만 허용해 계산합니다. 다른 것이 있으면 None 을 돌려줍니다."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and evaluate(node.operand) is not None:
        return -evaluate(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = evaluate(node.left), evaluate(node.right)
        return None if left is None or right is None else OPERATORS[type(node.op)](left, right)
    return None


@lru_cache(maxsize=32)  # 같은 도시의 글은 한 번만 받습니다
def guide_sections(city):
    """영어 Wikivoyage 에서 도시 글 전체를 평문으로 받아 절 이름별 본문 딕셔너리로 돌려줍니다."""
    response = requests.get("https://en.wikivoyage.org/w/api.php", headers={"User-Agent": USER_AGENT}, timeout=20, params={
        "action": "query", "prop": "extracts", "explaintext": 1, "titles": city, "redirects": 1, "format": "json", "formatversion": 2})
    response.raise_for_status()
    text = response.json()["query"]["pages"][0].get("extract", "")  # 없는 글이면 빈 글입니다
    parts = text.split("\n== ")  # 큰 절은 "== See ==" 처럼 시작합니다
    return {part.split(" ==", 1)[0].strip(): part.split("==", 1)[-1].strip() for part in parts[1:]}


@tool
def travel_guide(city: str, section: Literal["See", "Do", "Eat", "Sleep"]) -> str:
    """영어 Wikivoyage 의 도시 여행 안내에서 절 하나의 앞부분을 영어 원문으로 받습니다. See 는 볼거리, Do 는 할 거리(실내 활동 포함), Eat 는 먹거리, Sleep 은 숙소 지역과 1박 가격대입니다. city 는 영어 도시 이름(예: Tokyo)입니다."""
    sections = guide_sections(city)
    if section not in sections:
        return f"Wikivoyage 에 '{city}' 글의 {section} 절이 없습니다. 있는 절: {', '.join(sections) or '없음'}"
    body = sections[section][:GUIDE_CHARS]
    return f"출처: Wikivoyage '{city}' 글의 {section} 절(CC BY-SA, 앞 {len(body)}자)\n{body}"


WEATHER_TOOLS = [get_forecast]  # 날씨 스페셜리스트
BUDGET_TOOLS = [convert_currency, calculate]  # 환율과 예산 스페셜리스트
PLACE_TOOLS = [travel_guide]  # 여행지 스페셜리스트
ALL_TOOLS = WEATHER_TOOLS + BUDGET_TOOLS + PLACE_TOOLS  # 4단계 단일 에이전트
