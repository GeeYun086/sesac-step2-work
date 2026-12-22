"""제공 테스트 파일: 모델 없이 travel_tools.py 의 도구를 한 번씩 직접 불러 돌려준 글을 출력하고 outputs/travel_tools.json 에 저장합니다.

이 폴더에서 실행합니다: uv run python tests/test_travel_tools.py
"""

import json
import sys
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # 이 과제 폴더
sys.stdout.reconfigure(encoding="utf-8")  # Windows 에서도 모든 글자를 출력할 수 있게 합니다
sys.path.insert(0, str(HERE))  # 과제 폴더의 travel_tools.py 를 가져올 수 있게 합니다

from travel_tools import calculate, convert_currency, get_forecast, travel_guide

TODAY = date.today()
FRIDAY = TODAY + timedelta(days=(4 - TODAY.weekday()) % 7)  # 이번 주 금요일(오늘이 금요일이면 오늘)
FAR = TODAY + timedelta(days=30)  # 예보 범위(오늘부터 15일 뒤) 밖의 날

CHECKS = [  # (확인할 것, 도구, 인자)
    ("이번 주 금요일부터 2박 3일 도쿄 예보", get_forecast, {"city": "Tokyo", "start_date": str(FRIDAY), "end_date": str(FRIDAY + timedelta(days=2))}),
    ("예보 범위 밖 날짜", get_forecast, {"city": "Tokyo", "start_date": str(FAR), "end_date": str(FAR + timedelta(days=1))}),
    ("한국어 도시 이름(엉뚱한 곳이 나오는지 봅니다)", get_forecast, {"city": "부산", "start_date": str(FRIDAY), "end_date": str(FRIDAY)}),
    ("80만 원을 엔으로", convert_currency, {"amount": 800000, "from_currency": "KRW", "to_currency": "JPY"}),
    ("없는 통화 코드", convert_currency, {"amount": 1000, "from_currency": "KRW", "to_currency": "XYZ"}),
    ("계산", calculate, {"expression": "(96056 - 2 * 20000) / 3"}),
    ("계산할 수 없는 식", calculate, {"expression": "96,056 - 2만"}),
    ("도쿄 볼거리", travel_guide, {"city": "Tokyo", "section": "See"}),
    ("도쿄 숙소", travel_guide, {"city": "Tokyo", "section": "Sleep"}),
    ("없는 도시", travel_guide, {"city": "Nowhereville", "section": "See"}),
]

records = []
for label, tool, args in CHECKS:
    text = tool.invoke(args)  # 모델 없이 도구를 직접 부릅니다
    print(f"=== {label} | {tool.name}({args})\n{text[:600]}\n")
    records.append({"label": label, "tool": tool.name, "args": args, "result": text})

print("도구 이름과 설명")
for tool in (get_forecast, convert_currency, calculate, travel_guide):
    print(f"- {tool.name}: {tool.description[:80]}")

(HERE / "outputs").mkdir(exist_ok=True)
(HERE / "outputs" / "travel_tools.json").write_text(json.dumps({"today": str(TODAY), "checks": records}, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n저장: outputs/travel_tools.json")
