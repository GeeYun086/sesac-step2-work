"""스페셜리스트가 제시한 장소와 날짜별 일정을 검증합니다."""

import json
import re
from datetime import date, timedelta


def parse_object(answer: str) -> dict:
    """JSON 객체만 읽고 코드 블록 형식을 허용합니다."""
    text = answer.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("최상위 JSON은 객체여야 합니다.")
    return value


def validate_places(answer: str, tool_results: list[dict]) -> tuple[list[dict], list[str]]:
    """장소 원문과 근거 문장이 같은 도구 결과에 있는지 검사합니다."""
    try:
        places = parse_object(answer)["places"]
        if not isinstance(places, list):
            raise ValueError("places는 배열이어야 합니다.")
    except (ValueError, KeyError, TypeError) as exc:
        return [], [f"장소 응답 형식 오류: {exc}"]
    valid = []
    errors = []
    texts = [r["result"] for r in tool_results if r.get("name") == "travel_guide" and isinstance(r.get("result"), str)]
    for place in places:
        if not isinstance(place, dict):
            errors.append("장소 항목은 객체여야 합니다.")
            continue
        name, evidence = place.get("name"), place.get("evidence")
        if not isinstance(name, str) or not isinstance(evidence, str) or not name.strip() or not evidence.strip():
            errors.append("장소 이름과 근거는 빈 문자열이 아니어야 합니다.")
        elif name not in evidence or not any(evidence in text for text in texts):
            errors.append(f"원문 근거를 확인할 수 없는 장소: {name}")
        else:
            valid.append({"name": name, "evidence": evidence})
    return valid, errors


def weather_by_date(start: date, end: date, tool_results: list[dict]) -> dict[str, str]:
    """날씨 도구의 날짜별 비·눈 여부를 읽고 나머지는 미확인으로 둡니다."""
    days = {(start + timedelta(days=i)).isoformat(): "unknown" for i in range((end - start).days + 1)}
    for result in tool_results:
        if result.get("name") != "get_forecast" or not isinstance(result.get("result"), str):
            continue
        for line in result["result"].splitlines():
            match = re.match(r"^(\d{4}-\d{2}-\d{2}):.*\((비나 눈 옴|비나 눈 없음)\)", line)
            if match and match.group(1) in days:
                days[match.group(1)] = "wet" if match.group(2) == "비나 눈 옴" else "dry"
    return days


def validate_itinerary(answer: str, places: list[dict], weather: dict[str, str], indoor_requested: bool = True) -> list[str]:
    """날짜와 장소가 검증된 입력에 맞고 날씨 조건을 지키는지 검사합니다."""
    try:
        days = parse_object(answer)["days"]
        if not isinstance(days, list):
            raise ValueError("days는 배열이어야 합니다.")
    except (ValueError, KeyError, TypeError) as exc:
        return [f"일정 응답 형식 오류: {exc}"]
    errors = []
    allowed = {place["name"] for place in places}
    seen = set()
    for day in days:
        if not isinstance(day, dict) or set(day) != {"date", "places"}:
            errors.append("날짜 항목에는 date와 places만 있어야 합니다.")
            continue
        day_date, names = day["date"], day["places"]
        if not isinstance(day_date, str) or day_date not in weather or day_date in seen:
            errors.append(f"잘못되었거나 중복된 날짜: {day_date}")
            continue
        seen.add(day_date)
        if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
            errors.append(f"{day_date}: places는 문자열 배열이어야 합니다.")
            continue
        if any(name not in allowed for name in names):
            errors.append(f"{day_date}: 검증되지 않은 장소가 있습니다.")
        if len(names) > 3 or len(names) != len(set(names)):
            errors.append(f"{day_date}: 중복 없이 장소를 최대 3개까지 배치하세요.")
        if indoor_requested and weather[day_date] == "wet" and names:
            errors.append(f"{day_date}: 비·눈이 오거나 예보가 없어 확인된 실내 활동이 필요합니다.")
        if weather[day_date] == "dry" and allowed and not names:
            errors.append(f"{day_date}: 비·눈이 없고 후보가 있지만 일정이 비었습니다.")
    if seen != set(weather):
        errors.append(f"누락된 날짜: {', '.join(sorted(set(weather) - seen))}")
    return errors
