"""대표 요청 세 개의 스페셜리스트 호출과 결과를 기록합니다."""

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")

from travel_supervisor import create_travel_supervisor, invoke_supervisor


def main() -> None:
    """세 요청을 독립적으로 실행하고 호출 기록과 첫 일정을 저장합니다."""
    requests = [
        "이번 주 금요일부터 2박 3일 도쿄 여행을 가. 항공권 빼고 예산 80만 원이야. 비 오는 날은 실내 위주로 일정 짜 줘.",
        "다음 달 셋째 주말에 오사카 1박 2일, 항공권 빼고 예산 50만 원으로 일정 짜 줘.",
        "이번 주 토요일 도쿄 날씨만 알려 줘.",
    ]
    today = datetime.now(ZoneInfo("Asia/Seoul")).date()
    output = HERE / "outputs"
    output.mkdir(exist_ok=True)
    runs = []
    selected = int(sys.argv[1]) if len(sys.argv) > 1 else None
    for index, request in enumerate(requests, start=1):
        if selected is not None and index != selected:
            continue
        print(f"\n========== 요청 {index} ==========\n{request}", flush=True)
        try:
            agent, events = create_travel_supervisor()
            run = invoke_supervisor(agent, events, request, today)
        except Exception as exc:
            run = {"request": request, "events": list(locals().get("events", [])), "error": f"{type(exc).__name__}: {exc}", "answer": "실행 실패"}
        print("\n수퍼바이저 도구 호출 순서: " + json.dumps(run.get("supervisor_calls", []), ensure_ascii=False), flush=True)
        for event in run["events"]:
            print(f"\n--- {event['specialist']} ---\n전달: {event['request']}", flush=True)
            for call in event["calls"]:
                print("도구 호출: " + json.dumps(call, ensure_ascii=False), flush=True)
            for item in event["tool_results"]:
                print(f"도구 원본 ({item['name']}):\n{item['result']}", flush=True)
            print(f"답변: {event['answer']}", flush=True)
            if "validation_errors" in event:
                print("검증 오류: " + json.dumps(event["validation_errors"], ensure_ascii=False), flush=True)
        print("\n수퍼바이저 모델 원답:\n" + str(run.get("model_answer", "없음")), flush=True)
        print("\n최종 결과:\n" + str(run["answer"]), flush=True)
        if "error" in run:
            print("오류: " + run["error"], flush=True)
        if index == 1:
            (output / "supervisor_itinerary.txt").write_text(str(run["answer"]), encoding="utf-8")
        runs.append(run)
    name = f"supervisor_runs_case_{selected}.json" if selected else "supervisor_runs.json"
    (output / name).write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: outputs/{name}" + (", outputs/supervisor_itinerary.txt" if selected in (None, 1) else ""), flush=True)


if __name__ == "__main__":
    main()
