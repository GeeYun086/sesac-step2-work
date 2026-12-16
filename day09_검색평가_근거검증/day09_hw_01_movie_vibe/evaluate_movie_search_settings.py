from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DAY09_DIR = HERE.parent
OUTPUT_DIR = HERE / "outputs"
GOLDEN_PATH = OUTPUT_DIR / "movies_golden_set.jsonl"
BASELINE_ANSWERS = OUTPUT_DIR / "movies_baseline_answers.jsonl"
BASELINE_SCORES = OUTPUT_DIR / "movies_baseline_scores.json"
ANSWERS_PATH = OUTPUT_DIR / "movies_search_settings_answers.jsonl"
SCORES_PATH = OUTPUT_DIR / "movies_search_settings_scores.json"
FILTERS_PATH = OUTPUT_DIR / "movies_search_settings_filters.json"
K = 3

sys.path.insert(0, str(DAY09_DIR))
from jev_tools import jev_check  # noqa: E402
from eval_tools import METRIC_NAMES, strip_citations  # noqa: E402
from movie_metadata_filter import MovieFilterSpec, extract_movie_filter  # noqa: E402
from movie_rag import UNKNOWN_ANSWER, answer_with_evidence  # noqa: E402
from movie_search_settings import SETTINGS, search_with_setting  # noqa: E402
from langchain_core.documents import Document  # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _save_scores(payload: dict) -> None:
    SCORES_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _load_filters(goldens: list[dict]) -> dict[str, MovieFilterSpec]:
    questions = [golden["input"] for golden in goldens]
    cached = {}
    if FILTERS_PATH.exists():
        saved = json.loads(FILTERS_PATH.read_text(encoding="utf-8"))
        if saved.get("questions") == questions:
            cached = saved.get("filters", {})
    filters = {}
    for question in questions:
        if question not in cached:
            cached[question] = extract_movie_filter(question).model_dump()
            FILTERS_PATH.write_text(
                json.dumps({"questions": questions, "filters": cached}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        filters[question] = MovieFilterSpec.model_validate(cached[question])
    return filters


def _load_cached_answers(setting: str, goldens: list[dict]) -> list[dict] | None:
    if not ANSWERS_PATH.exists():
        return None
    rows = _read_jsonl(ANSWERS_PATH)
    found = [row for row in rows if row.get("setting") == setting]
    if len(found) != len(goldens):
        return None
    if any(row.get("id") != i or row.get("input") != golden["input"] for i, (row, golden) in enumerate(zip(found, goldens), 1)):
        return None
    return found


def _collect_setting(setting: str, goldens: list[dict], filters: dict[str, MovieFilterSpec], all_rows: list[dict]) -> list[dict]:
    cached = _load_cached_answers(setting, goldens)
    if cached is not None:
        print(f"{setting}: 저장된 검색·답변 결과를 재사용합니다.")
        return cached

    rows = []
    for number, golden in enumerate(goldens, 1):
        question = golden["input"]
        metadata = golden.get("additional_metadata") or {}
        in_document = metadata.get("source_movie_id") is not None
        retrieved = search_with_setting(setting, question, filters[question])
        documents = [document for document, _ in retrieved]
        if not in_document:
            answer = UNKNOWN_ANSWER
        else:
            for wait_seconds in (5, 10, 20, 40, None):
                try:
                    answer = answer_with_evidence(question, documents)
                    break
                except Exception as error:
                    limited = "429" in str(error) or "RateLimit" in type(error).__name__
                    if not limited or wait_seconds is None:
                        raise
                    print(f"Upstage 요청 한도에 도달했습니다. {wait_seconds}초 후 재시도합니다.")
                    time.sleep(wait_seconds)
        rows.append({
            "setting": setting,
            "id": number,
            "question_type": metadata.get("question_type"),
            "in_document": in_document,
            "input": question,
            "expected_output": golden["expected_output"],
            "actual_output": answer,
            "filter": filters[question].model_dump(),
            "retrieved_documents": [
                {
                    "id": doc.metadata.get("id"),
                    "title": doc.metadata.get("title"),
                    "score": score,
                    "page_content": doc.page_content,
                }
                for doc, score in retrieved
            ],
        })
        # Persist each row so a long run can resume after interruption.
        all_rows = [row for row in all_rows if not (row.get("setting") == setting and row.get("id") == number)]
        all_rows.append(rows[-1])
        _write_jsonl(ANSWERS_PATH, sorted(all_rows, key=lambda row: (SETTINGS.index(row["setting"]), row["id"])))
        if number % 10 == 0 or number == len(goldens):
            print(f"{setting}: {number}/{len(goldens)} 문항 답변 완료")
    return rows


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _score_rows(setting: str, goldens: list[dict], answer_rows: list[dict]) -> list[dict]:
    backed = [row for row in answer_rows if row["in_document"]]
    eval_goldens = [
        {
            "id": row["id"],
            "input": row["input"],
            "expected_output": row["expected_output"],
            "question_type": row["question_type"],
            "in_doc": True,
        }
        for row in backed
    ]
    docs_list = [
        [Document(page_content=doc["page_content"], metadata={"id": doc["id"], "title": doc["title"]}) for doc in row["retrieved_documents"]]
        for row in backed
    ]
    from db_tools import load_env

    load_env()
    if not os.getenv("TIMELY_API_KEY"):
        raise RuntimeError("TIMELY_API_KEY가 설정되지 않았습니다.")
    scores = jev_check(
        eval_goldens,
        [strip_citations(row["actual_output"]) for row in backed],
        docs_list,
        tries=3,
        wait=30,
    )
    records = scores.to_dict(orient="records")
    return [
        {"setting": setting, "id": int(row["문항"]), "metric": row["지표"], "score": float(row["점수"]) if row["점수"] is not None and math.isfinite(float(row["점수"])) else None, "passed": row.get("통과"), "reason": row.get("이유")}
        for row in records
    ]


def _report_for_setting(rows: list[dict], score_rows: list[dict]) -> dict:
    by_id = {row["id"]: row for row in rows}
    per_metric = defaultdict(list)
    per_type_metric = defaultdict(list)
    question_metric_scores = defaultdict(dict)
    for result in score_rows:
        score = result["score"]
        if score is None:
            continue
        per_metric[result["metric"]].append(score)
        question = by_id[result["id"]]
        per_type_metric[(question["question_type"], result["metric"])].append(score)
        question_metric_scores[result["id"]][result["metric"]] = score
    metrics = {name: {"mean": _mean(per_metric[name]), "n": len(per_metric[name])} for name in METRIC_NAMES}
    question_types = {}
    for question_type in sorted({row["question_type"] for row in rows if row["in_document"]}):
        question_types[question_type] = {
            metric: _mean(per_type_metric[(question_type, metric)]) for metric in METRIC_NAMES
        }
        values = [v for v in question_types[question_type].values() if v is not None]
        question_types[question_type]["overall_mean"] = _mean(values)
    refusal = [row for row in rows if not row["in_document"]]
    return {
        "metrics": metrics,
        "question_types": question_types,
        "out_of_document_refusals": {
            "correct": sum(row["actual_output"].strip() == UNKNOWN_ANSWER for row in refusal),
            "total": len(refusal),
        },
        "question_metric_scores": question_metric_scores,
    }


def _baseline_report() -> dict:
    scores = json.loads(BASELINE_SCORES.read_text(encoding="utf-8"))["reports"]["Jev"]
    baseline_answers = _read_jsonl(BASELINE_ANSWERS)
    inside = {row["id"] for row in baseline_answers if row["in_document"]}
    metric_scores = defaultdict(list)
    type_metric_scores = defaultdict(list)
    answer_by_id = {row["id"]: row for row in baseline_answers}
    for result in scores["question_scores"]:
        if result["문항"] not in inside or result["점수"] is None:
            continue
        metric_scores[result["지표"]].append(float(result["점수"]))
        answer = answer_by_id[result["문항"]]
        type_metric_scores[(answer["question_type"], result["지표"])].append(float(result["점수"]))
    metrics = {name: {"mean": _mean(metric_scores[name]), "n": len(metric_scores[name])} for name in METRIC_NAMES}
    types = {}
    for question_type in sorted({row["question_type"] for row in baseline_answers if row["in_document"]}):
        types[question_type] = {metric: _mean(type_metric_scores[(question_type, metric)]) for metric in METRIC_NAMES}
        types[question_type]["overall_mean"] = _mean([v for v in types[question_type].values() if v is not None])
    outside = [row for row in baseline_answers if not row["in_document"]]
    return {
        "metrics": metrics,
        "question_types": types,
        "out_of_document_refusals": {
            "correct": sum(row["actual_output"].strip() == UNKNOWN_ANSWER for row in outside),
            "total": len(outside),
        },
    }


def _largest_differences(reports: dict, answer_rows: list[dict], count: int = 5) -> list[dict]:
    rows_by_setting_id = {(row["setting"], row["id"]): row for row in answer_rows}
    ids = sorted({row["id"] for row in answer_rows if row["in_document"]})
    ranked = []
    for question_id in ids:
        metric_values = defaultdict(list)
        for setting in SETTINGS:
            scores = reports[setting]["question_metric_scores"]
            by_metric = scores.get(question_id, scores.get(str(question_id), {}))
            for metric, score in by_metric.items():
                # Track each metric across settings; never compare different dimensions.
                metric_values[metric].append(score)
        spreads = {
            metric: max(values) - min(values)
            for metric, values in metric_values.items()
            if len(values) == len(SETTINGS)
        }
        if spreads:
            metric = max(spreads, key=spreads.get)
            ranked.append((spreads[metric], question_id, metric))
    result = []
    for spread, question_id, spread_metric in sorted(ranked, reverse=True)[:count]:
        exemplar = rows_by_setting_id[(SETTINGS[0], question_id)]
        result.append({
            "id": question_id,
            "question_type": exemplar["question_type"],
            "question": exemplar["input"],
            "largest_spread_metric": spread_metric,
            "largest_metric_spread": round(spread, 4),
            "settings": {
                setting: {
                    "scores": reports[setting]["question_metric_scores"].get(
                        question_id,
                        reports[setting]["question_metric_scores"].get(str(question_id), {}),
                    ),
                    "retrieved_movies": [doc["title"] for doc in rows_by_setting_id[(setting, question_id)]["retrieved_documents"]],
                    "answer": rows_by_setting_id[(setting, question_id)]["actual_output"],
                }
                for setting in SETTINGS
            },
        })
    return result


def _print_report(payload: dict, answer_rows: list[dict]) -> None:
    baseline = payload["baseline"]
    reports = payload["settings"]
    names = ["Jev 기준선", *SETTINGS]
    report_list = [baseline, *(reports[name] for name in SETTINGS)]
    print("\n[기준선 첫 행 · 설정별 6지표 평균]")
    print("설정\t" + "\t".join(METRIC_NAMES))
    for name, report in zip(names, report_list):
        print(name + "\t" + "\t".join(str(report["metrics"][metric]["mean"]) for metric in METRIC_NAMES))
    print("\n[질문 유형별 평균: 6지표 평균 및 지표별 값]")
    for name, report in zip(names, report_list):
        print(f"\n{name}")
        for question_type, values in report["question_types"].items():
            print(f"- {question_type}: 평균 {values['overall_mean']} | " + ", ".join(f"{metric} {values[metric]}" for metric in METRIC_NAMES))
    outside = [row for row in answer_rows if not row["in_document"]]
    print(f"\n문서 밖 질문 확인 불가 답변: {sum(row['actual_output'].strip() == UNKNOWN_ANSWER for row in outside)}/{len(outside)}")
    print("\n[설정 간 점수 차이가 큰 문항 5개 · 지표별 최댓값-최솟값 기준]")
    for item in payload["largest_differences"]:
        print(f"\n#{item['id']} {item['question_type']} ({item['largest_spread_metric']} 설정 간 차이 {item['largest_metric_spread']})\n질문: {item['question']}")
        for setting in SETTINGS:
            detail = item["settings"][setting]
            movies = ", ".join(detail["retrieved_movies"]) or "없음"
            print(f"- {setting} | 영화: {movies}\n  답: {detail['answer']}\n  점수: {detail['scores']}")


def run() -> None:
    goldens = _read_jsonl(GOLDEN_PATH)
    if len(goldens) != 62:
        raise ValueError(f"골든셋은 62문항이어야 합니다: {len(goldens)}")
    filters = _load_filters(goldens)
    all_rows = _read_jsonl(ANSWERS_PATH) if ANSWERS_PATH.exists() else []
    saved = json.loads(SCORES_PATH.read_text(encoding="utf-8")) if SCORES_PATH.exists() else {"settings": {}}
    saved["settings"] = saved.get("settings", {})
    saved["baseline"] = _baseline_report()
    saved["configuration"] = {
        "golden_set": str(GOLDEN_PATH.relative_to(HERE)),
        "k": K,
        "settings": list(SETTINGS),
        "evaluated_document_backed_questions": 60,
        "out_of_document_handling": "확인 불가 문장과 정확히 일치하는지만 확인; Jev 지표에서 제외",
        "jev_concurrency": 5,
    }

    for setting in SETTINGS:
        setting_rows = _collect_setting(setting, goldens, filters, all_rows)
        all_rows = [row for row in all_rows if row.get("setting") != setting] + setting_rows
        if setting not in saved["settings"] or not saved["settings"][setting].get("question_metric_scores"):
            score_rows = _score_rows(setting, goldens, setting_rows)
            saved["settings"][setting] = _report_for_setting(setting_rows, score_rows)
            saved["settings"][setting]["score_records"] = score_rows
            _save_scores(saved)
        print(f"{setting}: Jev 평가 완료")
    _write_jsonl(ANSWERS_PATH, sorted(all_rows, key=lambda row: (SETTINGS.index(row["setting"]), row["id"])))
    saved["largest_differences"] = _largest_differences(saved["settings"], all_rows)
    _save_scores(saved)
    _print_report(saved, all_rows)
    print(f"\n답변·검색 결과 저장: {ANSWERS_PATH}")
    print(f"평가 보고서 저장: {SCORES_PATH}")
    print(f"필터 캐시 저장: {FILTERS_PATH}")


if __name__ == "__main__":
    run()
