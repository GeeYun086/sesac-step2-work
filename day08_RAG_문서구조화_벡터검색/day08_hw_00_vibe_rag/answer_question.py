"""Answer one question using retrieved youth welfare guide chunks."""

from functools import lru_cache
import re

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage

from search_chunks import load_evaluation_questions, search_chunks
from vector_store import create_vector_store


CHAT_MODEL_NAME = "solar-mini-4-5"

SYSTEM_PROMPT = """너는 청년 복지서비스 안내서에 근거해 답하는 도우미다.
아래 검색 문서에 있는 내용만 사용해 한국어로 답하라.
표는 제목과 행·열 머리글을 값과 함께 읽고, 질문에서 지정한 항목에 대응하는 값을 찾아라.
검색 문서에 `표 항목과 값의 대응`이 있으면 질문의 항목과 일치하는 항목을 찾아 그 값을 답하라. 일치하는 항목이 없을 때만 근거를 찾지 못했다고 답하라.
답변의 각 사실 문장 끝에 근거의 원본 쪽 번호를 [20쪽] 형식으로 표시하라.
문서에서 근거를 찾을 수 없으면 "제공된 문서에서 답변 근거를 찾지 못했습니다."라고 답하라.
문서에 없는 사실이나 쪽 번호를 만들어 내지 마라."""

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "검색 문서:\n{context}\n\n질문: {question}"),
    ]
)


@lru_cache(maxsize=1)
def get_vector_store():
    return create_vector_store()


@lru_cache(maxsize=1)
def get_chat_model():
    load_dotenv()
    return ChatUpstage(
        model=CHAT_MODEL_NAME,
        base_url="https://api.upstage.ai/v1",
    )


def format_context(search_results):
    blocks = []
    for rank, (document, _) in enumerate(search_results, start=1):
        page = document.metadata["page"]
        section = document.metadata["section"]
        page_content = add_table_relations(document.page_content)
        blocks.append(
            f"[검색 결과 {rank} | 원본 쪽: {page}쪽 | 절: {section}]\n"
            f"{page_content}"
        )
    return "\n\n".join(blocks)


def add_table_relations(page_content):
    lines = page_content.splitlines()
    formatted_lines = []
    index = 0

    while index < len(lines):
        if index + 1 < len(lines) and "|" in lines[index] and "|" in lines[index + 1]:
            labels = [cell.strip() for cell in lines[index].split("|") if cell.strip()]
            values = [cell.strip() for cell in lines[index + 1].split("|") if cell.strip()]
            if (
                len(labels) == len(values) + 1
                and all(re.search(r"\d", value) for value in values)
            ):
                pairs = "; ".join(
                    f"{label}: {value}" for label, value in zip(labels[1:], values)
                )
                formatted_lines.extend(
                    [lines[index], lines[index + 1], f"표 항목과 값의 대응: {pairs}"]
                )
                index += 2
                continue

        formatted_lines.append(lines[index])
        index += 1

    return "\n".join(formatted_lines)


def answer_question(question):
    vector_store = get_vector_store()
    search_results = search_chunks(vector_store, question, k=3)
    if not search_results:
        return "제공된 문서에서 답변 근거를 찾지 못했습니다."

    context = format_context(search_results)
    answer = (ANSWER_PROMPT | get_chat_model()).invoke(
        {"context": context, "question": question}
    )
    return answer.content


def main():
    questions = load_evaluation_questions()
    question = next(question for number, question in questions if number == 1)
    print(answer_question(question))


if __name__ == "__main__":
    main()
