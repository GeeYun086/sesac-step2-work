import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
DAY09_DIR = HERE.parent
OUTPUT_DIR = HERE / "outputs"
GOLDEN_PATH = OUTPUT_DIR / "movies_golden_set.jsonl"
ANSWERS_PATH = OUTPUT_DIR / "movies_baseline_answers.jsonl"
SCORES_PATH = OUTPUT_DIR / "movies_baseline_scores.json"
K = 3

# Keep the same judge implementations used by the day 9 evaluation utilities.
sys.path.insert(0, str(DAY09_DIR))
import eval_tools as day09_eval_tools  # noqa: E402
from eval_tools import METRIC_NAMES, run_goldens, six_metrics, strip_citations  # noqa: E402
from jev_tools import jev_check  # noqa: E402
from movie_rag import answer_with_evidence  # noqa: E402
from movie_vector_store import search_movies  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from deepeval import evaluate as deepeval_evaluate  # noqa: E402
from deepeval.evaluate import CacheConfig  # noqa: E402

GENERATION_METRICS = {"Faithfulness", "Answer Relevancy", "Answer Correctness"}
RETRIEVAL_METRICS = {"Context Precision", "Context Recall", "Context Relevancy"}


def _evaluate_with_explicit_cache(**kwargs):
    return deepeval_evaluate(
        **kwargs, cache_config=CacheConfig(use_cache=False, write_cache=True)
    )


# DeepEval 4.3.2's batch runner still writes each test result to its run cache.
day09_eval_tools.evaluate = _evaluate_with_explicit_cache


@contextmanager
def isolated_deepeval_cache():
    from deepeval.test_run.cache import global_test_run_cache_manager

    manager = global_test_run_cache_manager
    old_paths = manager.cache_file_name, manager.temp_cache_file_name
    old_runs = manager.cached_test_run, manager.temp_cached_test_run
    with tempfile.TemporaryDirectory(prefix="movie-baseline-deepeval-") as cache_dir:
        manager.cache_file_name = str(Path(cache_dir) / "cache.json")
        manager.temp_cache_file_name = str(Path(cache_dir) / "temp-cache.json")
        manager.cached_test_run = None
        manager.temp_cached_test_run = None
        try:
            yield
        finally:
            manager.cache_file_name, manager.temp_cache_file_name = old_paths
            manager.cached_test_run, manager.temp_cached_test_run = old_runs


def read_goldens() -> list[dict]:
    rows = [json.loads(line) for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != 62:
        raise ValueError(f"골든셋은 62문항이어야 합니다: {len(rows)}")
    if any(row.get("expected_output") is None for row in rows):
        raise ValueError("정답 답변이 비어 있는 골든 문항이 있습니다.")
    return rows


def collect_answers(goldens: list[dict]) -> tuple[list[dict], list[list], list[dict]]:
    answer_rows = []
    docs_list = []
    eval_goldens = []

    for number, golden in enumerate(goldens, start=1):
        question = golden["input"]
        retrieved = search_movies(question, k=K)
        documents = [document for document, _ in retrieved]
        for attempt, wait_seconds in enumerate((5, 10, 20, 40, None)):
            try:
                answer = answer_with_evidence(question, documents)
                break
            except Exception as error:
                is_rate_limit = "429" in str(error) or "RateLimit" in type(error).__name__
                if not is_rate_limit or wait_seconds is None:
                    raise
                print(f"Upstage 요청 한도에 도달했습니다. {wait_seconds}초 후 재시도합니다.")
                time.sleep(wait_seconds)
        metadata = golden.get("additional_metadata") or {}
        source_movie_id = metadata.get("source_movie_id")
        is_in_document = source_movie_id is not None

        answer_rows.append(
            {
                "id": number,
                "question_type": metadata.get("question_type"),
                "in_document": is_in_document,
                "input": question,
                "expected_output": golden["expected_output"],
                "actual_output": answer,
                "retrieved_documents": [
                    {
                        "id": document.metadata.get("id"),
                        "title": document.metadata.get("title"),
                        "relevance_score": score,
                        "page_content": document.page_content,
                    }
                    for document, score in retrieved
                ],
            }
        )
        docs_list.append(documents)
        eval_goldens.append(
            {
                "id": number,
                "input": question,
                "expected_output": golden["expected_output"],
                "question_type": metadata.get("question_type"),
                "in_doc": is_in_document,
            }
        )

    return answer_rows, docs_list, eval_goldens


def load_answer_cache(goldens: list[dict]) -> tuple[list[dict], list[list], list[dict]]:
    rows = [
        json.loads(line)
        for line in ANSWERS_PATH.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != len(goldens):
        raise ValueError("저장된 답변 수가 골든셋 문항 수와 다릅니다.")

    docs_list = []
    eval_goldens = []
    for number, (golden, row) in enumerate(zip(goldens, rows), start=1):
        if row.get("id") != number or row.get("input") != golden["input"]:
            raise ValueError(f"저장된 답변이 골든셋과 일치하지 않습니다: 문항 {number}")
        metadata = golden.get("additional_metadata") or {}
        docs = [
            Document(
                page_content=document["page_content"],
                metadata={"id": document.get("id"), "title": document.get("title")},
            )
            for document in row["retrieved_documents"]
        ]
        docs_list.append(docs)
        eval_goldens.append(
            {
                "id": number,
                "input": golden["input"],
                "expected_output": golden["expected_output"],
                "question_type": metadata.get("question_type"),
                "in_doc": metadata.get("source_movie_id") is not None,
            }
        )
    return rows, docs_list, eval_goldens


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _float_scores(records: list[dict]) -> list[dict]:
    normalized = []
    for row in records:
        score = row.get("점수")
        try:
            score = float(score) if score is not None else None
        except (TypeError, ValueError):
            score = None
        if score is not None and not math.isfinite(score):
            score = None
        normalized.append({**row, "점수": score})
    return normalized


def summarize_run(
    judge_name: str, score_records: list[dict], answer_rows: list[dict]
) -> dict:
    scores = _float_scores(score_records)
    answers_by_id = {row["id"]: row for row in answer_rows}
    metric_values = defaultdict(list)
    type_values = defaultdict(list)
    type_question_ids = defaultdict(set)
    item_scores = defaultdict(list)
    item_reasons = defaultdict(list)
    type_dimension_values = defaultdict(list)
    dimension_values = defaultdict(list)

    for row in scores:
        question_id = int(row["문항"])
        metric = row["지표"]
        score = row["점수"]
        item = answers_by_id[question_id]
        if score is None:
            continue
        metric_values[metric].append(score)
        type_values[item["question_type"]].append(score)
        type_question_ids[item["question_type"]].add(question_id)
        item_scores[question_id].append(score)
        item_reasons[question_id].append(
            {"metric": metric, "score": score, "reason": row.get("이유")}
        )
        if item["in_document"]:
            if metric in GENERATION_METRICS:
                dimension_values["generation"].append(score)
                type_dimension_values[(item["question_type"], "generation")].append(score)
            elif metric in RETRIEVAL_METRICS:
                dimension_values["retrieval"].append(score)
                type_dimension_values[(item["question_type"], "retrieval")].append(score)

    metric_averages = {
        metric: {"mean": _mean(metric_values[metric]), "n": len(metric_values[metric])}
        for metric in METRIC_NAMES
    }
    type_averages = {
        question_type: {
            "mean": _mean(type_values[question_type]),
            "n_scores": len(type_values[question_type]),
            "n_questions": len(type_question_ids[question_type]),
        }
        for question_type in sorted(type_values)
    }
    dimension_averages = {
        dimension: {
            "mean": _mean(dimension_values[dimension]),
            "n": len(dimension_values[dimension]),
        }
        for dimension in ("generation", "retrieval")
    }

    in_document_types = sorted(
        {row["question_type"] for row in answer_rows if row["in_document"]}
    )
    dimension_type_averages = {
        dimension: {
            question_type: _mean(type_dimension_values[(question_type, dimension)])
            for question_type in in_document_types
        }
        for dimension in ("generation", "retrieval")
    }
    lowest_type_by_dimension = {}
    for dimension, means in dimension_type_averages.items():
        available = [(value, name) for name, value in means.items() if value is not None]
        lowest_type_by_dimension[dimension] = min(available)[1] if available else None

    lowest_questions = []
    ranked = sorted(
        (
            (_mean(values), question_id)
            for question_id, values in item_scores.items()
            if values
        ),
        key=lambda item: (item[0], item[1]),
    )[:3]
    for average, question_id in ranked:
        item = answers_by_id[question_id]
        lowest_questions.append(
            {
                "id": question_id,
                "question_type": item["question_type"],
                "in_document": item["in_document"],
                "question": item["input"],
                "answer": item["actual_output"],
                "mean_score": average,
                "n_metrics": len(item_scores[question_id]),
                "retrieved_movies": [
                    {
                        "title": document["title"],
                        "relevance_score": document["relevance_score"],
                    }
                    for document in item["retrieved_documents"]
                ],
                "metric_reasons": item_reasons[question_id],
            }
        )

    return {
        "metrics": metric_averages,
        "question_types": type_averages,
        "generation_vs_retrieval": dimension_averages,
        "question_type_by_dimension": dimension_type_averages,
        "lowest_question_type_by_dimension": lowest_type_by_dimension,
        "lowest_questions": lowest_questions,
        "question_scores": scores,
    }


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def print_report(judge_name: str, report: dict) -> None:
    print(f"\n[{judge_name}] 지표별 평균")
    for metric, result in report["metrics"].items():
        print(f"- {metric}: {result['mean']} (문항 {result['n']})")

    print(f"[{judge_name}] 질문 유형별 평균")
    for question_type, result in report["question_types"].items():
        print(
            f"- {question_type}: {result['mean']} "
            f"(점수 {result['n_scores']}개, 질문 {result['n_questions']}개)"
        )

    dimensions = report["generation_vs_retrieval"]
    lower = min(
        ((value["mean"], name) for name, value in dimensions.items() if value["mean"] is not None),
        default=(None, None),
    )[1]
    print(f"[{judge_name}] 검색/생성 비교: 평균이 더 낮은 쪽 = {lower}")
    for dimension, means in report["question_type_by_dimension"].items():
        low_type = report["lowest_question_type_by_dimension"][dimension]
        print(f"- {dimension} 지표가 가장 낮은 문서 내 질문 유형: {low_type}")

    print(f"[{judge_name}] 점수가 가장 낮은 문항 3개")
    for item in report["lowest_questions"]:
        movies = ", ".join(
            f"{movie['title']} ({movie['relevance_score']:.4f})"
            for movie in item["retrieved_movies"]
        )
        print(
            f"- #{item['id']} {item['question_type']} / 평균 {item['mean_score']:.4f} "
            f"(적용 지표 {item['n_metrics']}개)\n"
            f"  질문: {item['question']}\n"
            f"  답: {item['answer']}\n"
            f"  검색 영화: {movies or '없음'}"
        )
        for reason in item["metric_reasons"]:
            print(f"  {reason['metric']} ({reason['score']:.4f}): {reason['reason']}")


def run_movie_baseline(jev_only: bool = False) -> None:
    goldens = read_goldens()
    if not ANSWERS_PATH.exists() and jev_only:
        raise FileNotFoundError(f"기존 답변 파일이 없습니다: {ANSWERS_PATH}")
    if ANSWERS_PATH.exists():
        answer_rows, docs_list, eval_goldens = load_answer_cache(goldens)
        print("기존 답변/검색 결과를 사용합니다.")
    else:
        answer_rows, docs_list, eval_goldens = collect_answers(goldens)
        save_jsonl(ANSWERS_PATH, answer_rows)

    if jev_only:
        saved = json.loads(SCORES_PATH.read_text(encoding="utf-8"))
        reports = saved["reports"]
        settings = saved["settings"]
    else:
        with isolated_deepeval_cache():
            deep_eval_scores = run_goldens(
                eval_goldens,
                [strip_citations(row["actual_output"]) for row in answer_rows],
                docs_list,
                six_metrics(),
                max_concurrent=5,
            )
            reports = {
                "DeepEval": summarize_run(
                    "DeepEval", deep_eval_scores.to_dict(orient="records"), answer_rows
                )
            }
        settings = {
            "golden_set": str(GOLDEN_PATH.relative_to(HERE)),
            "k": K,
            "answer_count": len(answer_rows),
            "document_backed_questions": sum(row["in_document"] for row in answer_rows),
            "out_of_document_questions": sum(not row["in_document"] for row in answer_rows),
            "out_of_document_metrics": ["Answer Correctness"],
            "score_note": "최저 문항 순위는 해당 문항에 적용된 지표들의 평균이며, 문서 밖 문항은 Answer Correctness만 포함합니다.",
        }

    from db_tools import load_env

    with isolated_deepeval_cache():
        load_env()
        if not os.getenv("TIMELY_API_KEY"):
            raise RuntimeError("TIMELY_API_KEY가 설정되지 않았습니다.")
        jev_scores = jev_check(
            eval_goldens,
            [strip_citations(row["actual_output"]) for row in answer_rows],
            docs_list,
            tries=3,
            wait=30,
        )
        reports["Jev"] = summarize_run(
            "Jev", jev_scores.to_dict(orient="records"), answer_rows
        )
        settings["jev_status"] = "complete"

    SCORES_PATH.write_text(
        json.dumps(
            {
                "settings": settings,
                "reports": reports,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"답변/검색 결과 저장: {ANSWERS_PATH}")
    print(f"평가 결과 저장: {SCORES_PATH}")
    print(f"답변 문항 수: {len(answer_rows)}")
    for judge_name, report in reports.items():
        print_report(judge_name, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--jev-only",
        action="store_true",
        help="저장된 답변을 재사용해 Jev 결과만 추가합니다.",
    )
    arguments = parser.parse_args()
    run_movie_baseline(jev_only=arguments.jev_only)
