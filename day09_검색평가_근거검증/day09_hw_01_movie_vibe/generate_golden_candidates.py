import asyncio
import os
import random
import re
import time
from pathlib import Path

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.models import DeepEvalBaseLLM
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig, StylingConfig
from dotenv import dotenv_values
from langchain_upstage import ChatUpstage

from movie_documents import load_movie_documents

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "outputs"
OUTPUT_FILE = "movies_golden_candidates"
GROUNDED_CANDIDATES_PER_TYPE = 10
OUT_OF_DOCUMENT_CANDIDATES = 4
UNKNOWN_ANSWER = "검색된 영화 정보만으로는 답변할 수 없습니다."

QUESTION_TYPES = {
    "줄거리 세부 확인": {
        "field": "overview",
        "task": "영화 한 편의 줄거리에 근거해 사용자의 구체적인 내용 질문에 한국어로 답합니다.",
        "input_format": "한 영화의 줄거리에서 확인할 수 있는 세부 사실을 묻는 자연스러운 한국어 질문 하나를 만듭니다.",
    },
    "줄거리 단서로 영화 찾기": {
        "field": "overview",
        "task": "영화 줄거리 단서로 해당 영화 제목을 찾는 질문에 답합니다.",
        "input_format": "줄거리의 구체적인 단서로 영화 제목을 묻는 자연스러운 한국어 질문 하나를 만듭니다. 질문에 영화 제목을 미리 쓰지 않습니다.",
    },
    "감독으로 영화 찾기": {
        "field": "directors",
        "person_field": "directors",
        "task": "영화 Document에 기재된 감독 이름으로 해당 영화 제목을 찾습니다.",
        "input_format": "감독 이름을 포함해 그 감독이 맡은 영화 제목을 묻는 한국어 질문 하나를 만듭니다. 감독 이름은 Document의 감독 항목에서 한글 없이 저장된 표기를 그대로 복사하고 한글로 번역하거나 음역하지 않습니다.",
    },
    "출연진으로 영화 찾기": {
        "field": "cast",
        "person_field": "cast",
        "task": "영화 Document에 기재된 출연자 이름으로 해당 영화 제목을 찾습니다.",
        "input_format": "출연자 이름을 포함해 그 사람이 출연한 영화 제목을 묻는 한국어 질문 하나를 만듭니다. 출연자 이름은 Document의 출연 항목에서 한글 없이 저장된 표기를 그대로 복사하고 한글로 번역하거나 음역하지 않습니다.",
    },
    "장르 확인": {
        "field": "genres",
        "task": "영화 Document에 기재된 영화 장르를 답합니다.",
        "input_format": "영화 제목을 알려 주고 장르를 묻는 자연스러운 한국어 질문 하나를 만듭니다.",
    },
    "한국어 제목과 원제 확인": {
        "field": "original_title",
        "task": "영화 Document의 한국어 제목과 원제 사이의 대응을 답합니다.",
        "input_format": "한국어 영화 제목의 원제를 묻는 자연스러운 한국어 질문 하나를 만듭니다.",
    },
}


def load_environment() -> None:
    for folder in (HERE.parents[2], HERE.parents[1], HERE.parent, HERE):
        env_path = folder / ".env"
        if env_path.exists():
            for key, value in dotenv_values(env_path).items():
                if value:
                    os.environ[key] = value


class SolarMiniModel(DeepEvalBaseLLM):
    def __init__(self):
        super().__init__(model="solar-mini-4-5")

    def load_model(self):
        return ChatUpstage(
            model="solar-mini-4-5",
            base_url="https://api.upstage.ai/v1",
        )

    def generate(self, prompt, schema=None):
        time.sleep(1.5)
        model = self.model.with_structured_output(schema) if schema else self.model
        response = model.invoke(prompt)
        return response if schema else response.content

    async def a_generate(self, prompt, schema=None):
        await asyncio.sleep(1.5)
        model = self.model.with_structured_output(schema) if schema else self.model
        response = await model.ainvoke(prompt)
        return response if schema else response.content

    def get_model_name(self):
        return "solar-mini-4-5"


def has_english_only_name(names: list[str]) -> bool:
    return any(
        re.search(r"[A-Za-z]", name)
        and not re.search(r"[\uac00-\ud7a3]", name)
        for name in names
    )


def eligible_documents(documents, question_type: str):
    config = QUESTION_TYPES[question_type]
    if "person_field" in config:
        return [
            document
            for document in documents
            if has_english_only_name(document.metadata.get(config["person_field"], []))
        ]
    return [
        document
        for document in documents
        if (
            "줄거리:" in document.page_content
            if config["field"] == "overview"
            else document.metadata.get(config["field"])
        )
    ]


def choose_documents(documents, question_type: str, seed: int, count: int):
    eligible = eligible_documents(documents, question_type)
    return random.Random(seed).sample(eligible, min(count, len(eligible)))


def generate_candidates_for_type(model, documents, question_type: str, seed: int):
    config = QUESTION_TYPES[question_type]
    eligible = eligible_documents(documents, question_type)
    selected = choose_documents(
        documents, question_type, seed, GROUNDED_CANDIDATES_PER_TYPE
    )
    if len(selected) < GROUNDED_CANDIDATES_PER_TYPE:
        raise ValueError(f"{question_type}: 후보를 만들 영화 문서가 부족합니다.")

    synthesizer = Synthesizer(
        model=model,
        async_mode=True,
        max_concurrent=1,
        filtration_config=FiltrationConfig(
            synthetic_input_quality_threshold=0.0,
            max_quality_retries=0,
            critic_model=model,
        ),
        evolution_config=EvolutionConfig(num_evolutions=0),
        styling_config=StylingConfig(
            task=config["task"],
            input_format=config["input_format"],
            expected_output_format=(
                "검색 결과의 해당 영화 Document에 적힌 사실만 사용해 한국어로 짧게 답합니다. "
                "근거 번호는 쓰지 않습니다. 답을 추측하거나 다른 문서의 정보를 섞지 않습니다."
            ),
        ),
    )
    reviewed_goldens = []
    used_movie_ids = set()
    used_questions = set()

    def add_batch(batch_documents):
        generated = synthesizer.generate_goldens_from_contexts(
            contexts=[[document.page_content] for document in batch_documents],
            include_expected_output=True,
            max_goldens_per_context=1,
        )
        documents_by_context = {
            document.page_content: document for document in batch_documents
        }
        for golden in generated:
            context = "\n".join(golden.context or [])
            document = documents_by_context.get(context)
            if document is None:
                raise ValueError(
                    f"{question_type}: 생성 결과의 근거 문서를 찾지 못했습니다."
                )
            if document.metadata["id"] in used_movie_ids or golden.input in used_questions:
                continue
            metadata = dict(golden.additional_metadata or {})
            metadata.update(
                {
                    "question_type": question_type,
                    "source_movie_id": document.metadata["id"],
                    "source_movie_title": document.metadata["title"],
                    "review_status": "pending",
                }
            )
            golden.additional_metadata = metadata
            reviewed_goldens.append(golden)
            used_movie_ids.add(document.metadata["id"])
            used_questions.add(golden.input)

    add_batch(selected)
    attempted_movie_ids = {document.metadata["id"] for document in selected}
    remaining = [
        document
        for document in eligible
        if document.metadata["id"] not in attempted_movie_ids
    ]
    attempt = 0
    while len(reviewed_goldens) < GROUNDED_CANDIDATES_PER_TYPE and remaining:
        needed = GROUNDED_CANDIDATES_PER_TYPE - len(reviewed_goldens)
        refill = choose_documents(
            remaining, question_type, seed + attempt + 1, needed
        )
        if not refill:
            break
        add_batch(refill)
        used_ids = {document.metadata["id"] for document in refill}
        attempted_movie_ids.update(used_ids)
        remaining = [
            document
            for document in remaining
            if document.metadata["id"] not in attempted_movie_ids
        ]
        attempt += 1

    if len(reviewed_goldens) != GROUNDED_CANDIDATES_PER_TYPE:
        raise ValueError(
            f"{question_type}: {len(reviewed_goldens)}개만 생성되어 "
            f"{GROUNDED_CANDIDATES_PER_TYPE}개 후보가 필요합니다."
        )
    return reviewed_goldens


def make_out_of_document_goldens(documents) -> list[Golden]:
    anchor = documents[0]
    person = next(
        name
        for name in anchor.metadata["directors"] + anchor.metadata["cast"]
        if name
    )
    questions = [
        f"{anchor.metadata['title']}의 실제 촬영지는 어디야?",
        f"{anchor.metadata['title']}의 제작비는 얼마야?",
        f"{anchor.metadata['title']}의 한국 개봉 관람 등급은 몇 세 이상이야?",
        f"{person}의 생년월일은 언제야?",
    ]
    return [
        Golden(
            input=question,
            expected_output=UNKNOWN_ANSWER,
            context=[],
            additional_metadata={
                "question_type": "문서 밖 질문",
                "source_movie_id": None,
                "source_movie_title": None,
                "anchor_movie_id": anchor.metadata["id"],
                "anchor_movie_title": anchor.metadata["title"],
                "review_status": "pending",
            },
        )
        for question in questions
    ]


def main() -> None:
    load_environment()
    documents = load_movie_documents()
    model = SolarMiniModel()
    output_path = OUTPUT_DIR / f"{OUTPUT_FILE}.jsonl"
    goldens = []
    if output_path.exists():
        saved_dataset = EvaluationDataset()
        saved_dataset.add_goldens_from_jsonl_file(str(output_path))
        goldens = saved_dataset.goldens

    def save_candidates():
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        dataset = EvaluationDataset(goldens=goldens)
        dataset.save_as(
            file_type="jsonl",
            directory=str(OUTPUT_DIR),
            file_name=OUTPUT_FILE,
        )

    for index, question_type in enumerate(QUESTION_TYPES):
        existing = [
            golden
            for golden in goldens
            if (golden.additional_metadata or {}).get("question_type") == question_type
        ]
        if len(existing) >= GROUNDED_CANDIDATES_PER_TYPE:
            print(f"{question_type}: 기존 후보 {len(existing)}개 유지")
            continue
        goldens = [
            golden
            for golden in goldens
            if (golden.additional_metadata or {}).get("question_type") != question_type
        ]
        candidates = generate_candidates_for_type(
            model=model,
            documents=documents,
            question_type=question_type,
            seed=2026 + index,
        )
        goldens.extend(candidates)
        print(f"{question_type}: 후보 {len(candidates)}개")
        save_candidates()

    existing_out_of_document = [
        golden
        for golden in goldens
        if (golden.additional_metadata or {}).get("question_type") == "문서 밖 질문"
    ]
    if len(existing_out_of_document) < OUT_OF_DOCUMENT_CANDIDATES:
        goldens = [
            golden
            for golden in goldens
            if (golden.additional_metadata or {}).get("question_type") != "문서 밖 질문"
        ]
        out_of_document = make_out_of_document_goldens(documents)
        goldens.extend(out_of_document)
        print(f"문서 밖 질문: 후보 {len(out_of_document)}개")

    unique_movie_ids = {
        golden.additional_metadata["source_movie_id"]
        for golden in goldens
        if golden.additional_metadata.get("source_movie_id") is not None
    }
    print(f"전체 후보: {len(goldens)}개")
    print(f"근거 영화 수: {len(unique_movie_ids)}편")

    save_candidates()
    print(f"저장 파일: {output_path}")


if __name__ == "__main__":
    main()
