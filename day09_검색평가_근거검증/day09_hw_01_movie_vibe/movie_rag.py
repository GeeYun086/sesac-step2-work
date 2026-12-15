import os
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage

from movie_vector_store import search_movies

HERE = Path(__file__).resolve().parent
UNKNOWN_ANSWER = "검색된 영화 정보만으로는 답변할 수 없습니다."

for folder in (HERE.parents[2], HERE.parents[1], HERE.parent, HERE):
    if (folder / ".env").exists():
        for key, value in dotenv_values(folder / ".env").items():
            if value:
                os.environ[key] = value

SYSTEM_PROMPT = """[역할]
당신은 2026년 개봉 영화 데이터에 근거해 질문에 답하는 도우미입니다.

[규칙]
- 제공된 검색 결과만 근거로 사용합니다. 사전 지식이나 추측은 사용하지 않습니다.
- 질문에 답할 정보가 검색 결과에 있으면 그 정보만 간결하게 답합니다.
- 각 사실 문장의 끝에 해당 검색 결과의 근거 번호를 붙입니다.
- 검색 결과에 답을 뒷받침하는 정보가 없거나 부족하면 아래 문장만 그대로 출력합니다.
  검색된 영화 정보만으로는 답변할 수 없습니다.

[출력 형식]
- 답할 수 있으면 한국어로 답하고, 사실 문장마다 [근거 N]을 붙입니다.
- 답할 수 없으면 확인 불가 문장만 출력합니다.
- 근거 번호는 검색 결과 앞에 붙은 번호를 그대로 사용합니다."""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "검색 결과:\n{evidence}\n\n질문: {question}",
        ),
    ]
)


@lru_cache(maxsize=1)
def get_llm() -> ChatUpstage:
    return ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1")


def answer_with_evidence(question: str, documents: list[Document]) -> str:
    if not documents:
        return UNKNOWN_ANSWER

    evidence = "\n\n".join(
        f"[근거 {number}]\n{document.page_content}"
        for number, document in enumerate(documents, start=1)
    )
    response = (PROMPT | get_llm()).invoke(
        {"evidence": evidence, "question": question}
    )
    return response.content


def answer_movie_question(question: str, k: int = 3) -> str:
    retrieved = search_movies(question, k=k)
    documents = [document for document, _ in retrieved]
    return answer_with_evidence(question, documents)
