"""스페셜리스트를 순서대로 실행하고 도구 호출과 답변을 기록합니다."""

import json
import sys
from datetime import date, timedelta
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")

from travel_specialists import create_specialists
from specialist_validation import validate_itinerary, validate_places, weather_by_date


def run_specialist(name: str, agent: object, request: str) -> dict:
    """담당자를 실행하고 도구 호출과 원본 결과, 답변을 출력합니다."""
    print(f"\n=== {name} ===\n요청:\n{request}", flush=True)
    result = agent.invoke({"messages": [{"role": "user", "content": request}]})
    calls = []
    outputs = []
    for message in result["messages"]:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                calls.append({"id": call["id"], "name": call["name"], "args": call["args"]})
                print(f"\n도구 호출: {call['name']} {json.dumps(call['args'], ensure_ascii=False)}", flush=True)
        elif isinstance(message, ToolMessage):
            outputs.append({"id": message.tool_call_id, "name": message.name, "result": message.content})
            print(f"\n도구 결과 ({message.name}, 호출 ID: {message.tool_call_id}):\n{message.content}", flush=True)
    if not calls:
        print("\n도구 호출: 없음", flush=True)
    answer = result["messages"][-1].content
    print(f"\n최종 답변:\n{answer}", flush=True)
    return {"specialist": name, "request": request, "calls": calls, "tool_results": outputs, "answer": answer}


def main() -> None:
    """대표 여행 요청을 네 담당자에게 전달하고 전체 결과를 저장합니다."""
    today = date.today()
    friday = today + timedelta(days=(4 - today.weekday()) % 7)
    last_day = friday + timedelta(days=2)
    request = (f"기준일은 {today}입니다. 이번 주 금요일인 {friday}부터 {last_day}까지 "
               "2박 3일 도쿄 여행을 갑니다. 항공권 제외 예산은 800,000원입니다. "
               "비가 오는 날은 실내 위주로 일정을 짜 주세요.")
    agents = create_specialists()
    records = []
    records.append(run_specialist("날씨", agents["날씨"], request))
    records.append(run_specialist("환율·예산", agents["환율·예산"], request + " 원화를 일본 엔으로 환산해 주세요."))
    place_request = (f"{request}\nTokyo의 여행 장소를 travel_guide로 조회하고 원문 이름을 전달해 주세요."
                     f"\n\n날씨 담당자의 답변:\n{records[0]['answer']}"
                     f"\n\n환율·예산 담당자의 답변:\n{records[1]['answer']}")
    records.append(run_specialist("여행지", agents["여행지"], place_request))
    raw_guides = "\n\n".join(str(item["result"]) for item in records[2]["tool_results"] if item["name"] == "travel_guide")
    extraction_request = ("다음은 이미 조회한 Wikivoyage 도구 결과입니다. 추가 조회하지 말고 장소를 추출하세요. "
                          "JSON 객체 하나만 출력하세요. 형식: {\"places\":[{\"name\":\"영문 원문 이름\","
                          "\"evidence\":\"이름을 포함한 원문 그대로의 문장\"}]}. "
                          "이름과 근거는 아래 원문에서 정확히 복사하세요.\n\n" + raw_guides)
    records.append(run_specialist("여행지 원문 정리", agents["여행지"], extraction_request))
    places, place_errors = validate_places(records[3]["answer"], records[2]["tool_results"] + records[3]["tool_results"])
    weather = weather_by_date(friday, last_day, records[0]["tool_results"])
    print(f"\n장소 검증 오류: {json.dumps(place_errors, ensure_ascii=False)}", flush=True)
    print(f"날짜별 날씨 구분: {json.dumps(weather, ensure_ascii=False)}", flush=True)
    print(f"검증된 장소: {json.dumps(places, ensure_ascii=False)}", flush=True)
    itinerary_request = (f"원래 요청:\n{request}\n\n날씨 담당자의 답변:\n{records[0]['answer']}"
                         f"\n\n환율·예산 담당자의 답변:\n{records[1]['answer']}"
                         f"\n\n여행지 담당자의 답변(검증 전):\n{records[2]['answer']}"
                         f"\n\n일정에 사용할 수 있는 검증된 장소 목록(이 목록만 사용):\n{json.dumps(places, ensure_ascii=False)}"
                         f"\n\n날짜별 조건(wet: 비·눈, dry: 비·눈 없음, unknown: 예보 없음):\n{json.dumps(weather, ensure_ascii=False)}")
    records.append(run_specialist("일정표", agents["일정표"], itinerary_request))
    itinerary_errors = validate_itinerary(records[-1]["answer"], places, weather)
    if itinerary_errors:
        print(f"\n일정 검증 실패, 한 번 재작성: {json.dumps(itinerary_errors, ensure_ascii=False)}", flush=True)
        retry_request = (f"{itinerary_request}\n\n이전 결과:\n{records[-1]['answer']}"
                         f"\n검증 오류를 모두 고쳐 JSON만 다시 출력하세요:\n{json.dumps(itinerary_errors, ensure_ascii=False)}")
        records.append(run_specialist("일정표 재작성", agents["일정표"], retry_request))
        itinerary_errors = validate_itinerary(records[-1]["answer"], places, weather)
    print(f"\n최종 일정 검증 오류: {json.dumps(itinerary_errors, ensure_ascii=False)}", flush=True)
    output = HERE / "outputs" / (sys.argv[1] if len(sys.argv) > 1 else "travel_specialists.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps({"request": request, "records": records, "weather": weather, "validated_places": places,
                                  "place_errors": place_errors, "itinerary_errors": itinerary_errors}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {output}", flush=True)
    if itinerary_errors or not places:
        raise SystemExit("검증 실패: 일정 또는 장소 근거를 확인하세요.")


if __name__ == "__main__":
    main()
