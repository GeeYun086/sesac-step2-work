"""여행 스페셜리스트를 도구로 연결하고 결과의 근거를 확인합니다."""

import json
import os
from datetime import date
from threading import Lock

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_upstage import ChatUpstage

from specialist_validation import parse_object, validate_itinerary, validate_places, weather_by_date
from osm_place_info import check_osm_place
from travel_specialists import create_specialists

SUPERVISOR_PROMPT = """당신은 여행 계획 수퍼바이저입니다. 기준일과 시간대에 따라 상대 날짜를 해석하세요.
요청이 모호하면 확인을 요청하고 날짜를 만들어 내지 마세요. 날씨만 요청하면 날씨 담당자만 부르세요.
여행 일정은 날씨 담당자, 예산 담당자를 각각 한 번씩 순서대로 부른 뒤 여행지 담당자를 부르고,
검증된 후보를 받은 뒤 일정표 담당자를 부르세요. 동시에 여러 담당자를 부르지 마세요.
날씨 담당자에게 영어 도시명과 ISO 시작일·종료일을, 예산 담당자에게 금액과 출발·도착 통화를 전달하세요.
일본 도쿄와 오사카의 현지 통화는 JPY입니다. 원화 예산이면 KRW에서 JPY로 환산을 요청하세요.
통화가 불명확하면 사용자에게 확인하세요.
여행지 담당자에게 도시와 날짜, 원래 조건, 날씨 결과의 비·눈 날짜, 숙소 예산을 전달하세요.
숙소 예산을 명시하지 않았다면 반드시 '숙소 예산 미확인'이라 적으세요. 총예산으로 추측하지 마세요.
일정표 담당자에게 원래 요청과 세 담당자의 답변을 전달하세요. 도구가 실패하면 사실을 알리세요.
최종 답은 도구가 반환한 내용만 사용하고 없는 날씨·금액·장소를 만들지 마세요."""

SUPERVISOR_PROMPT += """\nOpenStreetMap 태그 확인은 사용자가 확인한 객체 유형과 ID를 제공한 경우에만
check_osm_place를 사용하세요. 장소 이름만 보고 객체 ID를 추측하지 마세요. 태그가 없으면 미확인입니다."""
SUPERVISOR_PROMPT += """\nOSM 운영 시간을 표시할 때는 도구가 돌려준 OSM 출처와 조회 시각을 함께 표시하고,
방문일의 실제 운영 시간은 공식 안내에서 다시 확인하라고 알리세요."""


def create_travel_supervisor() -> tuple[object, list[dict]]:
    """네 스페셜리스트를 도구로 연결하고 실행 기록을 함께 돌려줍니다."""
    agents = create_specialists()
    events: list[dict] = []
    state: dict = {}
    supervisor_lock = Lock()  # 스페셜리스트가 내부 도구 잠금을 사용하므로 별도 잠금을 사용합니다.

    def run(name: str, request: str) -> dict:
        """담당자를 호출하고 요청과 원본 도구 결과를 기록합니다."""
        event = {"specialist": name, "request": request, "calls": [], "tool_results": [], "answer": ""}
        events.append(event)
        try:
            agent_name = {"여행지 원문 정리": "여행지", "일정표 재작성": "일정표"}.get(name, name)
            result = agents[agent_name].invoke({"messages": [{"role": "user", "content": request}]})
            for message in result["messages"]:
                if isinstance(message, AIMessage):
                    event["calls"].extend({"name": c["name"], "args": c["args"], "id": c["id"]} for c in message.tool_calls)
                elif isinstance(message, ToolMessage):
                    event["tool_results"].append({"name": message.name, "result": message.content, "id": message.tool_call_id})
            event["answer"] = result["messages"][-1].content
        except Exception as exc:
            event["answer"] = f"담당자 실행 실패: {type(exc).__name__}"
            event["error"] = str(exc)
        return event

    @tool
    def weather_specialist(request: str) -> str:
        """도시와 시작일·종료일의 날씨를 조회합니다. 날씨 질문에 사용합니다."""
        with supervisor_lock:
            event = run("날씨", request)
            state["weather"] = event
            return json.dumps(event, ensure_ascii=False)

    @tool
    def budget_specialist(request: str, source_currency: str, destination_currency: str) -> str:
        """예산 환산을 확인합니다. 출발·도착 통화를 세 글자 코드로 지정합니다."""
        with supervisor_lock:
            source = source_currency.strip().upper()
            target = destination_currency.strip().upper()
            if len(source) != 3 or len(target) != 3 or not source.isascii() or not target.isascii() or not source.isalpha() or not target.isalpha():
                return "검증 실패: 출발·도착 통화는 세 글자 영문 코드로 알려 주세요."
            augmented = f"{request}\n예산을 {source}에서 {target}로 convert_currency 도구를 사용해 환산하세요."
            event = run("환율·예산", augmented)
            def converted(item: dict) -> bool:
                """요청한 통화 쌍의 환산 도구 호출과 성공 결과를 확인합니다."""
                ids = {c["id"] for c in item["calls"] if c["name"] == "convert_currency"
                       and str(c["args"].get("from_currency", "")).upper() == source
                       and str(c["args"].get("to_currency", "")).upper() == target}
                return any(r["id"] in ids and " = " in str(r["result"]) for r in item["tool_results"])
            if not converted(event):
                retry = run("환율·예산", augmented + "\n이전 시도에서 환산이 확인되지 않았습니다. 환산 도구를 반드시 호출하세요.")
                if converted(retry):
                    event = retry
                else:
                    retry["validation_errors"] = [f"{source}에서 {target}로의 환산 결과를 확인하지 못했습니다."]
                    state.pop("budget", None)
                    return json.dumps(retry, ensure_ascii=False)
            state["budget"] = event
            return json.dumps(event, ensure_ascii=False)

    @tool
    def place_specialist(request: str) -> str:
        """여행지 후보를 찾습니다. 먼저 날씨와 예산을 받고 비·눈 날짜와 숙소 예산을 전달합니다."""
        with supervisor_lock:
            if "weather" not in state or "budget" not in state:
                return "검증 실패: 여행지 요청 전에 날씨와 예산을 확인하세요."
            event = run("여행지", request)
            raw = "\n\n".join(str(r["result"]) for r in event["tool_results"] if r["name"] == "travel_guide")
            if not raw:
                event["validation_errors"] = ["여행 안내 원본 없음"]
                state["places"] = event
                return json.dumps(event, ensure_ascii=False)
            extract = run("여행지 원문 정리", "다음 원문에서 장소를 추출하고 추가 도구를 부르지 마세요. "
                          "JSON만 출력하세요: {\"places\":[{\"name\":\"원문 이름\",\"evidence\":\"이름을 포함한 원문 그대로의 문장\"}]}.\n" + raw)
            places, errors = validate_places(extract["answer"], event["tool_results"])
            event["validated_places"] = places
            event["validation_errors"] = errors
            state["places"] = event
            return json.dumps(event, ensure_ascii=False)

    @tool
    def itinerary_specialist(request: str) -> str:
        """검증된 장소와 날씨·예산을 받아 일정표를 만듭니다."""
        with supervisor_lock:
            if any(key not in state for key in ("weather", "budget", "places")):
                return "검증 실패: 날씨, 예산, 여행지 확인이 먼저 필요합니다."
            places = state["places"].get("validated_places", [])
            calls = [c for c in state["weather"]["calls"] if c["name"] == "get_forecast"]
            if not places or not calls:
                return "검증 실패: 장소 원본 또는 요청 날짜를 확인하지 못했습니다."
            try:
                start = date.fromisoformat(calls[0]["args"]["start_date"])
                end = date.fromisoformat(calls[0]["args"]["end_date"])
            except (KeyError, ValueError, TypeError):
                return "검증 실패: 요청 날짜 형식을 확인하지 못했습니다."
            weather = weather_by_date(start, end, state["weather"]["tool_results"])
            augmented = (request + "\n검증된 장소 목록만 사용: " + json.dumps(places, ensure_ascii=False)
                         + "\n날짜별 상태: " + json.dumps(weather, ensure_ascii=False))
            event = run("일정표", augmented)
            indoor = "실내" in request
            errors = validate_itinerary(event["answer"], places, weather, indoor_requested=indoor)
            if errors:
                retry = run("일정표 재작성", augmented + "\n검증 오류를 고쳐 JSON만 출력하세요: " + json.dumps(errors, ensure_ascii=False))
                errors = validate_itinerary(retry["answer"], places, weather, indoor_requested=indoor)
                event = retry
            event["validation_errors"] = errors
            event["weather_status"] = weather
            event["indoor_requested"] = indoor
            state["itinerary"] = event
            if errors:
                return "일정 검증 실패: " + json.dumps(errors, ensure_ascii=False)
            return json.dumps(event, ensure_ascii=False)

    model = ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1",
                        api_key=os.getenv("UPSTAGE_API_KEY"), temperature=0)
    agent = create_agent(model=model, tools=[weather_specialist, budget_specialist, place_specialist, itinerary_specialist, check_osm_place],
                         system_prompt=SUPERVISOR_PROMPT)
    return agent, events


def invoke_supervisor(agent: object, events: list[dict], request: str, today: date) -> dict:
    """기준일과 요청을 전달하고 실제 호출 및 결과를 보존합니다."""
    events.clear()
    result = agent.invoke({"messages": [{"role": "user", "content": f"기준일: {today}, 시간대: Asia/Seoul\n{request}"}]})
    answer = result["messages"][-1].content
    itinerary = next((e for e in reversed(events) if e["specialist"] in ("일정표", "일정표 재작성")), None)
    if itinerary and not itinerary.get("validation_errors"):
        plan = parse_object(itinerary["answer"])
        sections = ["검증된 일정(원문 장소명):", json.dumps(plan, ensure_ascii=False, indent=2)]
        for day in plan["days"]:
            if not day["places"]:
                state = itinerary.get("weather_status", {}).get(day["date"], "unknown")
                if state == "wet" and itinerary.get("indoor_requested"):
                    sections.append(f"{day['date']}: 비·눈 예보가 있으나 확인된 실내 활동이 없어 일정을 비웠습니다. 실내 장소를 추가 확인해 주세요.")
                else:
                    sections.append(f"{day['date']}: 배치된 장소가 없습니다. 장소와 날씨를 추가 확인해 주세요.")
        for event in events:
            if event["specialist"] in ("날씨", "환율·예산"):
                sections.extend(str(r["result"]) for r in event["tool_results"])
        sections.append("장소의 실내 여부·영업·가격과 예보가 없는 날짜의 날씨는 확인 필요합니다. 운영 시간은 출처와 함께 확인하고 방문일의 공식 안내를 다시 확인하세요.")
        answer = "\n".join(sections)
    calls = [{"name": c["name"], "args": c["args"], "id": c["id"]} for m in result["messages"]
             if isinstance(m, AIMessage) for c in m.tool_calls]
    return {"request": request, "today": str(today), "supervisor_calls": calls, "events": list(events),
            "model_answer": result["messages"][-1].content, "answer": answer}
