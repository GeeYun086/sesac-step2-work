"""Search the indexed chunks with optional section metadata filters."""

import json
import re
from pathlib import Path

from vector_store import create_vector_store


BASE_DIR = Path(__file__).parent
README_PATH = BASE_DIR / "README.md"
OUTPUT_PATH = BASE_DIR / "outputs" / "search_results.jsonl"
RESULT_COUNT = 3
FILTER_SECTIONS = {
    1: "고용지원",
    2: "고용지원",
    3: "고용지원",
    4: "고용지원",
    5: "주거대출",
}


def load_evaluation_questions():
    readme = README_PATH.read_text(encoding="utf-8")
    requirements = readme.split("## 01. 요구사항", maxsplit=1)[1].split(
        "## 02.", maxsplit=1
    )[0]
    questions = []

    for line in requirements.splitlines():
        match = re.match(r"\s*(\d+)\.\s*(.*?)\s*정답\b", line)
        if match:
            questions.append((int(match.group(1)), match.group(2).strip()))

    return questions


def search_chunks(vector_store, query, section_filter=None, k=RESULT_COUNT):
    metadata_filter = {"section": section_filter} if section_filter else None
    return vector_store.similarity_search_with_score(
        query,
        k=k,
        filter=metadata_filter,
    )


def make_search_record(question_number, query, section_filter, results):
    hits = []
    for rank, (document, distance) in enumerate(results, start=1):
        cosine_distance = float(distance)
        hit = {
            "rank": rank,
            "page": document.metadata.get("page"),
            "section": document.metadata.get("section"),
            "cosine_distance": cosine_distance,
            "cosine_similarity": 1.0 - cosine_distance,
            "page_content": document.page_content,
        }
        hits.append(hit)

    return {
        "question_number": question_number,
        "query": query,
        "filter_section": section_filter,
        "all_hits_match_filter": (
            all(hit["section"] == section_filter for hit in hits)
            if section_filter
            else None
        ),
        "results": hits,
    }


def run_evaluations(vector_store, questions):
    records = []
    for question_number, query in questions:
        unfiltered = search_chunks(vector_store, query)
        records.append(make_search_record(question_number, query, None, unfiltered))

        section_filter = FILTER_SECTIONS[question_number]
        filtered = search_chunks(vector_store, query, section_filter=section_filter)
        record = make_search_record(
            question_number, query, section_filter, filtered
        )
        if not record["all_hits_match_filter"]:
            raise ValueError(
                f"질문 {question_number}의 검색 결과에 지정 절과 다른 청크가 있습니다."
            )
        records.append(record)

    return records


def save_search_results(records):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_question_one_comparison(records):
    unfiltered = next(
        record
        for record in records
        if record["question_number"] == 1 and record["filter_section"] is None
    )
    filtered = next(
        record
        for record in records
        if record["question_number"] == 1 and record["filter_section"] is not None
    )

    print("\n평가 문항 1번: 필터 없음 vs 절 이름 필터")
    print(f"절 필터: {filtered['filter_section']}")
    print("순위 | 필터 없음 (쪽, 유사도) | 절 필터 (쪽, 유사도)")
    for rank in range(RESULT_COUNT):
        left = unfiltered["results"][rank]
        right = filtered["results"][rank]
        print(
            f"{rank + 1} | {left['page']}쪽, {left['cosine_similarity']:.4f} "
            f"| {right['page']}쪽, {right['cosine_similarity']:.4f}"
        )
    print(f"필터 결과가 모두 '{filtered['filter_section']}'인가: "
          f"{filtered['all_hits_match_filter']}")


def main():
    questions = load_evaluation_questions()
    if len(questions) != 5:
        raise ValueError(f"README 평가 문항을 5개 찾지 못했습니다: {len(questions)}개")

    vector_store = create_vector_store()
    records = run_evaluations(vector_store, questions)
    save_search_results(records)

    print(f"평가 문항 수: {len(questions)}")
    print(f"검색 실행 수: {len(records)}")
    print(f"저장 파일: {OUTPUT_PATH}")
    print_question_one_comparison(records)


if __name__ == "__main__":
    main()
