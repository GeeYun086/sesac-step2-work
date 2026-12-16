"""Streamlit chat interface for the evidence-grounded movie assistant."""

import streamlit as st

from movie_rag import UNKNOWN_ANSWER
from movie_selected_rag import answer_movie_question_with_selected_setting

NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."


def make_reply(messages: list[dict]) -> dict:
    """Answer the latest user question with the selected stage 9 RAG function."""
    question = next(
        (message["content"] for message in reversed(messages) if message["role"] == "user"),
        None,
    )
    if question is None:
        raise ValueError("대화 기록에 사용자 질문이 없습니다.")
    return answer_movie_question_with_selected_setting(question)


def render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] != "assistant":
            return

        if message["content"].strip() == UNKNOWN_ANSWER:
            st.info("검색된 영화 정보에서 답을 뒷받침할 근거를 찾지 못했습니다.")
            return

        for source in message.get("sources", []):
            with st.container(border=True):
                st.markdown(
                    f"**[근거 {source['evidence_number']}] {source['title']}**"
                )
                details = []
                if source["original_title"]:
                    details.append(f"원제: {source['original_title']}")
                if source["release_date"]:
                    details.append(f"개봉일: {source['release_date']}")
                if source["genres"]:
                    details.append(f"장르: {', '.join(source['genres'])}")
                if source["directors"]:
                    details.append(f"감독: {', '.join(source['directors'])}")
                if source["vote_average"] is not None:
                    details.append(f"평점: {source['vote_average']:.1f}")
                if details:
                    st.caption(" · ".join(details))
                if source["overview"]:
                    with st.expander("줄거리"):
                        st.write(source["overview"])


st.set_page_config(page_title="2026 영화 안내", page_icon=":material/chat:")
st.title("2026 개봉 영화 안내")
st.caption("영화 데이터에서 찾은 근거를 바탕으로 답합니다.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.chat_message("assistant"):
    st.markdown("2026년 개봉 영화에 관해 궁금한 것을 입력합니다.")

for saved_message in st.session_state.messages:
    render_message(saved_message)

question = st.chat_input("예: 크리스토퍼 놀란이 감독한 영화는 어떤 이야기야?")
if question:
    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    render_message(user_message)

    with st.spinner("영화 정보를 찾고 답을 만들고 있습니다"):
        result = make_reply(st.session_state.messages)
    assistant_message = {
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    }
    st.session_state.messages.append(assistant_message)
    render_message(assistant_message)

st.caption(NOTICE)
