from collections import Counter
from pathlib import Path

import chromadb
from deepeval.dataset import EvaluationDataset

from movie_documents import load_movie_documents

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "outputs"
CANDIDATE_PATH = OUTPUT_DIR / "movies_golden_candidates.jsonl"
GOLDEN_SET_NAME = "movies_golden_set"
CHROMA_DIR = HERE / "chroma_db"
COLLECTION_NAME = "movies_2026"
UNKNOWN_ANSWER = "검색된 영화 정보만으로는 답변할 수 없습니다."

CORRECTIONS = {
    ("줄거리 단서로 영화 찾기", "스트리트 파이터"): (
        "류와 켄이 춘리의 제안으로 세계 최강의 파이터들이 모인 대회에 참가하는 영화는 무엇인가요?",
        "스트리트 파이터",
        "질문이 대회 이름을 묻고 있어 영화 제목을 묻도록 수정",
    ),
    ("줄거리 단서로 영화 찾기", "제로 A.D.: 새로운 시대"): (
        "헤로데 대왕이 새 유대 왕의 탄생 예언을 두려워하고 2세 이하 영아 제거 명령을 내리는 영화는 무엇인가요?",
        "제로 A.D.: 새로운 시대",
        "질문을 영화 제목을 찾는 형식으로 수정",
    ),
    ("줄거리 단서로 영화 찾기", "이성과 감성"): (
        "아버지의 죽음 뒤 새로운 삶을 시작하는 자매 엘리너와 메리앤의 이야기를 다룬 영화는 무엇인가요?",
        "이성과 감성",
        "질문에서 자매 이름과 영화 제목 요구를 분리하고 제목을 묻도록 수정",
    ),
    ("줄거리 단서로 영화 찾기", "아바타 아앙: 라스트 에어벤더"): (
        "마지막 에어벤더인 아바타 아앙이 고대의 거대한 힘을 찾아 나서는 영화는 무엇인가요?",
        "아바타 아앙: 라스트 에어벤더",
        "질문이 찾을 대상을 영화 제목으로 맞춤",
    ),
    ("감독으로 영화 찾기", "헥스: 마녀왕국"): (
        "Jason Hand가 감독한 영화 제목은 무엇인가요?",
        "헥스: 마녀왕국",
        "문서에 저장된 영문 감독 이름을 사용해 질문을 간결하게 수정",
    ),
    ("감독으로 영화 찾기", "이성과 감성"): (
        "Georgia Oakley가 감독한 영화 제목은 무엇인가요?",
        "이성과 감성",
        "정답에서 질문 문구를 덜어 영화 제목만 남김",
    ),
    ("출연진으로 영화 찾기", "베헤모스!"): (
        "Pedro Pascal이 출연한 영화 제목은 무엇인가요?",
        "베헤모스!",
        "생성 지시문을 실제 질문으로 수정",
    ),
    ("출연진으로 영화 찾기", "더 몽구스"): (
        "Marcus Thomas가 출연한 영화 제목은 무엇인가요?",
        "더 몽구스",
        "한글 없이 저장된 출연 이름을 그대로 넣은 한국어 질문으로 수정",
    ),
    ("출연진으로 영화 찾기", "클라라와 태양"): (
        "Aran Murphy가 출연한 영화 제목은 무엇인가요?",
        "클라라와 태양",
        "영문 출연 이름을 유지하고 질문을 간결하게 수정",
    ),
    ("장르 확인", "어벤져스: 둠스데이"): (
        "어벤져스: 둠스데이의 장르는 무엇인가요?",
        "SF, 액션, 모험",
        "생성 지시문을 영화 장르 질문과 문서의 장르 답으로 수정",
    ),
    ("한국어 제목과 원제 확인", "클라라와 태양"): (
        "클라라와 태양의 원제는 무엇인가요?",
        "Klara and the Sun",
        "질문에 실제 한국어 제목을 넣고 원제만 답하도록 수정",
    ),
    ("한국어 제목과 원제 확인", "폴2: 데드포인트"): (
        "폴2: 데드포인트의 원제는 무엇인가요?",
        "Fall 2: Deadpoint",
        "생성 지시문을 실제 원제 질문과 문서의 원제로 수정",
    ),
    ("한국어 제목과 원제 확인", "쉘터"): (
        "쉘터의 원제는 무엇인가요?",
        "Shelter",
        "문서 지칭과 불필요한 설명을 실제 제목 질문으로 수정",
    ),
    ("한국어 제목과 원제 확인", "스텝스"): (
        "스텝스의 원제는 무엇인가요?",
        "Steps",
        "모호한 문서 지칭을 실제 영화 제목으로 수정",
    ),
    ("한국어 제목과 원제 확인", "헝거게임 50번째 추첨의 날"): (
        "헝거게임 50번째 추첨의 날의 원제는 무엇인가요?",
        "The Hunger Games: Sunrise on the Reaping",
        "생성 지시문과 질문형 답변을 실제 원제 질문·답으로 수정",
    ),
}

OUT_OF_DOCUMENT_QUESTIONS = {
    "어벤져스: 둠스데이의 실제 촬영지는 어디야?",
    "어벤져스: 둠스데이의 제작비는 얼마야?",
}


def main() -> None:
    dataset = EvaluationDataset()
    dataset.add_goldens_from_jsonl_file(str(CANDIDATE_PATH))
    candidates = dataset.goldens
    documents = load_movie_documents()
    documents_by_id = {str(document.metadata["id"]): document for document in documents}

    for golden in candidates:
        metadata = dict(golden.additional_metadata or {})
        question_type = metadata.get("question_type")
        title = metadata.get("source_movie_title")
        source_id = metadata.get("source_movie_id")

        if source_id is not None:
            document = documents_by_id[str(source_id)]
            if title != document.metadata["title"] or golden.context != [document.page_content]:
                raise ValueError(f"Document 근거가 맞지 않습니다: {question_type} / {title}")
            correction = CORRECTIONS.get((question_type, title))
            if correction:
                golden.input, golden.expected_output, note = correction
                metadata["review_status"] = "edited"
                metadata["review_note"] = note
            else:
                metadata["review_status"] = "keep"
                metadata["review_note"] = "질문과 정답 후보를 해당 영화 Document와 대조"
            metadata["source_movie_id"] = document.metadata["id"]
            metadata["source_movie_title"] = document.metadata["title"]
        else:
            if golden.input in OUT_OF_DOCUMENT_QUESTIONS:
                if golden.expected_output != UNKNOWN_ANSWER or golden.context:
                    raise ValueError(f"문서 밖 질문에 확인 불가 답변이 없습니다: {golden.input}")
                metadata["review_status"] = "keep"
                metadata["review_note"] = "Document에 답을 뒷받침할 정보가 없음"
            else:
                metadata["review_status"] = "discard"
                metadata["review_note"] = "최종 골든셋에는 문서 밖 질문 2개만 포함"

        golden.additional_metadata = metadata

    final_goldens = [
        golden
        for golden in candidates
        if (golden.additional_metadata or {}).get("review_status") != "discard"
    ]
    expected_types = {
        "줄거리 세부 확인",
        "줄거리 단서로 영화 찾기",
        "감독으로 영화 찾기",
        "출연진으로 영화 찾기",
        "장르 확인",
        "한국어 제목과 원제 확인",
        "문서 밖 질문",
    }
    counts = Counter(
        (golden.additional_metadata or {}).get("question_type")
        for golden in final_goldens
    )
    if set(counts) != expected_types or any(
        counts[question_type] < 5
        for question_type in expected_types - {"문서 밖 질문"}
    ):
        raise ValueError(f"질문 유형별 문항 기준을 만족하지 않습니다: {counts}")
    if counts["문서 밖 질문"] != 2 or len(final_goldens) < 30:
        raise ValueError(f"최종 문항 수 기준을 만족하지 않습니다: {len(final_goldens)}")
    if len({golden.input for golden in final_goldens}) != len(final_goldens):
        raise ValueError("최종 골든셋에 중복 질문이 있습니다.")

    evidence_movie_ids = {
        str(golden.additional_metadata["source_movie_id"])
        for golden in final_goldens
        if golden.additional_metadata.get("source_movie_id") is not None
    }
    if len(evidence_movie_ids) < 5:
        raise ValueError(f"근거 영화가 5편 미만입니다: {len(evidence_movie_ids)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EvaluationDataset(goldens=candidates).save_as(
        file_type="jsonl",
        directory=str(OUTPUT_DIR),
        file_name="movies_golden_candidates",
    )
    EvaluationDataset(goldens=final_goldens).save_as(
        file_type="jsonl",
        directory=str(OUTPUT_DIR),
        file_name=GOLDEN_SET_NAME,
    )

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(COLLECTION_NAME)
    stored_ids = set(collection.get(ids=sorted(evidence_movie_ids), include=[])["ids"])
    missing_ids = sorted(evidence_movie_ids - stored_ids)
    if missing_ids:
        raise ValueError(f"벡터 DB에 없는 근거 영화 ID: {missing_ids}")

    print(f"후보 파일: {CANDIDATE_PATH}")
    print(f"최종 골든셋: {OUTPUT_DIR / (GOLDEN_SET_NAME + '.jsonl')}")
    print(f"최종 문항 수: {len(final_goldens)}")
    print("유형별 문항 수:")
    for question_type, count in sorted(counts.items()):
        print(f"- {question_type}: {count}")
    print(f"근거 영화 수: {len(evidence_movie_ids)}")
    print(f"Chroma 내 근거 영화 ID 확인: {len(stored_ids)}/{len(evidence_movie_ids)}")
    print(f"Chroma 영화 수: {collection.count()}")


if __name__ == "__main__":
    main()
