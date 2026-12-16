from __future__ import annotations

import json
import math
import sys
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

from langchain_core.documents import Document

HERE = Path(__file__).resolve().parent
DAY09_DIR = HERE.parent
OUTPUT_DIR = HERE / "outputs"
GOLDEN_PATH = OUTPUT_DIR / "movies_golden_set.jsonl"
ANSWERS_PATH = OUTPUT_DIR / "movies_search_settings_answers.jsonl"
BASELINE_PATH = OUTPUT_DIR / "movies_baseline_scores.json"
RESULT_PATH = OUTPUT_DIR / "movies_search_settings_final_judge_scores.json"
SELECTED_SETTING = "둘 다"

sys.path.insert(0, str(DAY09_DIR))
from eval_tools import METRIC_NAMES, run_goldens, six_metrics, strip_citations  # noqa: E402


@contextmanager
def isolated_deepeval_cache():
    from deepeval.test_run.cache import global_test_run_cache_manager

    manager = global_test_run_cache_manager
    old_paths = manager.cache_file_name, manager.temp_cache_file_name
    old_runs = manager.cached_test_run, manager.temp_cached_test_run
    with tempfile.TemporaryDirectory(prefix="movie-search-judge-") as cache_dir:
        manager.cache_file_name = str(Path(cache_dir) / "cache.json")
        manager.temp_cache_file_name = str(Path(cache_dir) / "temp-cache.json")
        manager.cached_test_run = None
        manager.temp_cached_test_run = None
        try:
            yield
        finally:
            manager.cache_file_name, manager.temp_cache_file_name = old_paths
            manager.cached_test_run, manager.temp_cached_test_run = old_runs


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _as_score(value):
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return score if math.isfinite(score) else None


def run() -> None:
    goldens = _read_jsonl(GOLDEN_PATH)
    all_answers = _read_jsonl(ANSWERS_PATH)
    answer_rows = [row for row in all_answers if row["setting"] == SELECTED_SETTING]
    if len(goldens) != 62 or len(answer_rows) != len(goldens):
        raise ValueError("골든셋과 선택 설정의 저장된 답변이 각각 62문항인지 확인하세요.")
    if any(answer["id"] != index or answer["input"] != golden["input"] for index, (answer, golden) in enumerate(zip(answer_rows, goldens), 1)):
        raise ValueError("선택 설정 답변이 현재 골든셋과 일치하지 않습니다.")

    eval_goldens = []
    answers = []
    docs_list = []
    normalized_answers = []
    for golden, row in zip(goldens, answer_rows):
        metadata = golden.get("additional_metadata") or {}
        in_document = metadata.get("source_movie_id") is not None
        eval_goldens.append({
            "id": row["id"],
            "input": row["input"],
            "expected_output": row["expected_output"],
            "question_type": metadata.get("question_type"),
            "in_doc": in_document,
        })
        answers.append(strip_citations(row["actual_output"]))
        docs = [
            Document(
                page_content=document["page_content"],
                metadata={"id": document.get("id"), "title": document.get("title")},
            )
            for document in row["retrieved_documents"]
        ]
        docs_list.append(docs)
        normalized_answers.append({
            **row,
            "question_type": metadata.get("question_type"),
            "in_document": in_document,
            "retrieved_documents": [
                {**document, "relevance_score": document.get("score")}
                for document in row["retrieved_documents"]
            ],
        })

    # Match the baseline's judge model, six metrics, refusal handling, and concurrency cap.
    with isolated_deepeval_cache():
        score_table = run_goldens(
            eval_goldens,
            answers,
            docs_list,
            six_metrics(),
            max_concurrent=5,
        )

    records = []
    for item in score_table.to_dict(orient="records"):
        reason = item.get("이유")
        records.append({
            "question_id": int(item["문항"]),
            "metric": item["지표"],
            "score": _as_score(item.get("점수")),
            "passed": None if item.get("통과") is None else bool(item["통과"]),
            "reason": None if reason is None or (isinstance(reason, float) and math.isnan(reason)) else str(reason),
        })

    metric_values = defaultdict(list)
    type_metric_values = defaultdict(list)
    question_types = {
        row["id"]: (golden.get("additional_metadata") or {}).get("question_type")
        for row, golden in zip(answer_rows, goldens)
    }
    for row in records:
        if row["score"] is None:
            continue
        metric_values[row["metric"]].append(row["score"])
        type_metric_values[(question_types[row["question_id"]], row["metric"])].append(row["score"])

    metrics_report = {
        metric: {
            "mean": round(sum(metric_values[metric]) / len(metric_values[metric]), 4) if metric_values[metric] else None,
            "n": len(metric_values[metric]),
        }
        for metric in METRIC_NAMES
    }
    question_type_report = {}
    for question_type in sorted(set(question_types.values())):
        type_means = {}
        for metric in METRIC_NAMES:
            values = type_metric_values[(question_type, metric)]
            type_means[metric] = round(sum(values) / len(values), 4) if values else None
        question_type_report[question_type] = type_means
    chosen_report = {"metrics": metrics_report, "question_types": question_type_report}
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))["reports"]["DeepEval"]
    comparison = {
        metric: {
            "baseline_mean": baseline["metrics"][metric]["mean"],
            "selected_mean": chosen_report["metrics"][metric]["mean"],
            "selected_minus_baseline": round(
                chosen_report["metrics"][metric]["mean"] - baseline["metrics"][metric]["mean"], 4
            ),
            "baseline_n": baseline["metrics"][metric]["n"],
            "selected_n": chosen_report["metrics"][metric]["n"],
        }
        for metric in METRIC_NAMES
    }
    result = {
        "settings": {
            "selected_search_setting": SELECTED_SETTING,
            "baseline": "5단계 DeepEval 판사 모델",
            "document_backed_questions": 60,
            "out_of_document_questions": 2,
            "out_of_document_metrics": ["Answer Correctness"],
            "max_concurrent": 5,
        },
        "comparison": comparison,
        "baseline_question_type_means": baseline.get("question_types", {}),
        "selected_report": chosen_report,
        "selected_score_records": records,
    }
    RESULT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("판사 모델 기준선과 선택 설정 비교 (DeepEval)")
    print("지표\t기준선\t둘 다\t차이\t문항 수")
    for metric, row in comparison.items():
        print(f"{metric}\t{row['baseline_mean']:.4f}\t{row['selected_mean']:.4f}\t{row['selected_minus_baseline']:+.4f}\t{row['selected_n']}")
    outside = [row for row in normalized_answers if not row["in_document"]]
    refusals = sum(row["actual_output"].strip() == "검색된 영화 정보만으로는 답변할 수 없습니다." for row in outside)
    print(f"문서 밖 질문 확인 불가 답변: {refusals}/{len(outside)}")
    print(f"문항별 점수와 판정 이유 저장: {RESULT_PATH}")


if __name__ == "__main__":
    run()
