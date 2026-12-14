"""Answer one question using retrieved youth welfare guide chunks."""

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage

from search_chunks import load_evaluation_questions, search_chunks
from vector_store import create_vector_store


CHAT_MODEL_NAME = "solar-mini-4-5"

SYSTEM_PROMPT = """너는 청년 복지서비스 안내서에 근거해 답하는 도우미다.
아래 검색 문서에 있는 내용만 사용해 한국어로 답하라.
답변의 각 사실 문장 끝에 근거의 원본 쪽 번호를 [20쪽] 형식으로 표시하라.
문서에서 근거를 찾을 수 없으면 "제공된 문서에서 답변 근거를 찾지 못했습니다."라고 답하라.
문서에 없는 사실이나 쪽 번호를 만들어 내지 마라."""

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "검색 문서:\n{context}\n\n질문: {question}"),
    ]
)


def format_context(search_results):
    blocks = []
    for rank, (document, _) in enumerate(search_results, start=1):
        page = document.metadata["page"]
        section = document.metadata["section"]
        blocks.append(
            f"[검색 결과 {rank} | 원본 쪽: {page}쪽 | 절: {section}]\n"
            f"{document.page_content}"
        )
    return "\n\n".join(blocks)


def answer_question(question):
    vector_store = create_vector_store()
    search_results = search_chunks(vector_store, question, k=3)
    if not search_results:
        return "제공된 문서에서 답변 근거를 찾지 못했습니다."

    context = format_context(search_results)
    load_dotenv()
    chat_model = ChatUpstage(
        model=CHAT_MODEL_NAME,
        base_url="https://api.upstage.ai/v1",
    )
    answer = (ANSWER_PROMPT | chat_model).invoke(
        {"context": context, "question": question}
    )
    return answer.content


def main():
    questions = load_evaluation_questions()
    question = next(question for number, question in questions if number == 1)
    print(answer_question(question))


if __name__ == "__main__":
    main()
