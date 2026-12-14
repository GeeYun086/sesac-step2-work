"""Streamlit 대화 화면 기본 예시: Solar 와 대화합니다. 7단계에서 답을 만드는 자리에 6단계 추천 함수를 연결합니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_upstage import ChatUpstage, UpstageEmbeddings

from recommend_movies import recommend_movie_report

load_dotenv()  # 위쪽 폴더로 올라가며 8일차 폴더의 .env 를 찾아 키를 읽습니다

NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."


@st.cache_resource  # 앱이 켜져 있는 동안 한 번만 실행해 모델을 다시 만들지 않습니다
def load_movie_resources():
    """질문 사이에 재사용할 Solar 모델과 Chroma 벡터 저장소를 만듭니다."""
    folder = Path(__file__).parent
    chat_model = ChatUpstage(model="solar-mini-4-5")
    vector_store = Chroma(
        collection_name="movie_vibe_2026",
        embedding_function=UpstageEmbeddings(model="solar-embedding-2"),
        persist_directory=str(folder / "chroma_db"),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    return chat_model, vector_store


def make_reply(messages):
    """마지막 질문에 대한 추천 답과 조건, 영화 목록을 돌려줍니다."""
    chat_model, vector_store = load_movie_resources()
    return recommend_movie_report(
        messages[-1]["content"],
        chat_model=chat_model,
        vector_store=vector_store,
    )


def render_movie_report(report):
    """추천 답과 추출 조건, 영화 카드를 표시합니다."""
    st.markdown(report["answer"])

    with st.expander("질문에서 뽑은 조건"):
        st.markdown(f"- 검색어: {report['search_query']}")
        if report["genre_names"]:
            match_text = "하나 이상" if report["genre_match"] == "any" else "모두"
            st.markdown(
                f"- 장르: {' 또는 '.join(report['genre_names'])} ({match_text} 포함)"
            )
        if report["release_months"]:
            months = ", ".join(f"{month}월" for month in report["release_months"])
            st.markdown(f"- 개봉 월: {months}")
        if report["min_vote_average"] is not None:
            st.markdown(f"- 최소 평점: {report['min_vote_average']}점")
        no_metadata_filters = (
            not report["genre_names"]
            and not report["release_months"]
            and report["min_vote_average"] is None
        )
        if no_metadata_filters:
            st.markdown("- 별도의 메타데이터 조건 없음")

    for movie in report["found_movies"]:
        with st.container(border=True):
            st.markdown(f"**{movie['title']}**")
            genres = " · ".join(movie["genre_names"])
            st.caption(
                f"개봉일 {movie['release_date']} · 장르 {genres} · "
                f"평점 {movie['vote_average']}"
            )
            overview = movie["overview"].strip()
            if len(overview) > 180:
                overview = overview[:180].rstrip() + "…"
            st.write(overview)


def render_message(message):
    """저장된 질문 또는 추천 보고서를 채팅 말풍선에 표시합니다."""
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and "report" in message:
            render_movie_report(message["report"])
        else:
            st.markdown(message["content"])


st.set_page_config(page_title="2026 영화 찾기",   # 브라우저 탭에 보이는 제목
                   page_icon=":material/movie:")  # 브라우저 탭에 보이는 아이콘
st.title("2026 개봉 영화 찾기")
st.caption("질문에서 조건을 뽑고, 2026년 개봉 영화 중에서 찾아 추천합니다.")

if "messages" not in st.session_state:
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 답, user 는 질문입니다
    st.markdown("보고 싶은 영화의 이야기와 조건을 입력합니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    render_message(message)

question = st.chat_input("예: 봄에 개봉한 로맨스 영화 추천해 줘")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):
            report = make_reply(st.session_state.messages)
        render_movie_report(report)
    st.session_state.messages.append({"role": "assistant", "report": report})

st.divider()
st.caption(f"데이터 출처: TMDB. {NOTICE}")
