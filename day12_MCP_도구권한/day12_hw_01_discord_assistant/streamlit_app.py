"""Streamlit 대화 화면 기본 예시: Solar 가 미니 비서로 대화합니다. 5단계에서 답을 만드는 자리에 4단계 그래프를 연결하고, 승인과 거절 버튼을 둡니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import os
import asyncio
from pathlib import Path
from uuid import uuid4

import streamlit as st
from dotenv import dotenv_values
from langchain_upstage import ChatUpstage
from langchain_core.messages import AIMessage
from langgraph.types import Command
from assistant_graph import open_assistant

HERE = Path(__file__).resolve().parent  # 이 과제 폴더. 실행한 위치가 아니라 이 파일 위치를 기준으로 삼습니다


def load_env():
    """이 폴더에서 위로 올라가며 .env 와 pyproject.toml 이 함께 있는 저장소 맨 위 폴더를 찾아 그 .env 를 환경 변수로 둡니다. 없으면 가장 가까운 위쪽 .env 를 읽습니다."""
    folders = [HERE, *HERE.parents]  # 이 폴더부터 맨 위 폴더까지
    tops = [folder for folder in folders if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()]  # 저장소 맨 위
    nearest = [folder for folder in folders if (folder / ".env").is_file()]  # 맨 위를 못 찾으면 가장 가까운 위쪽 .env
    for folder in (tops or nearest)[:1]:  # 찾은 폴더 하나의 .env 만 읽습니다
        for key, value in dotenv_values(folder / ".env").items():  # 키 이름과 값(UPSTAGE_API_KEY 등)
            if value:  # 빈 값은 쓰지 않습니다
                os.environ[key] = value


load_env()

SYSTEM_PROMPT = "너는 스터디 디스코드 서버와 내 할 일을 돕는 미니 비서다. 한국어 두세 문장으로 답한다."


@st.cache_resource  # 앱이 켜져 있는 동안 한 번만 실행해 모델을 다시 만들지 않습니다
def load_llm():
    """대화에 쓸 Solar 모델을 만듭니다."""
    return ChatUpstage(model="solar-mini-4-5",                # 답을 만들 채팅 모델 이름
                       base_url="https://api.upstage.ai/v1")  # 수업에서 쓰는 주소


def make_reply(value):
    """대화 기록을 받아 비서의 답을 돌려줍니다."""
    # TODO 5단계: 아래 두 줄 대신 4단계 그래프를 부릅니다
    async def run():
        async with open_assistant() as (session, _):
            return await session.invoke(value, st.session_state.thread_id)

    return asyncio.run(run())


def apply_result(result):
    interrupts = result.get("__interrupt__", ())
    if interrupts:
        st.session_state.pending = [request for item in interrupts for request in item.value["action_requests"]]
        st.session_state.approval_batch_id = uuid4().hex
        return
    st.session_state.pending = []
    for message in reversed(result.get("messages", [])):
        if isinstance(message, AIMessage) and not message.tool_calls and message.content:
            st.session_state.messages.append({"role": "assistant", "content": message.content})
            return


def run_graph(value):
    try:
        with st.spinner("요청을 처리하고 있습니다..."):
            result = make_reply(value)
        apply_result(result)
    except Exception:
        # 실행 여부가 불확실할 수 있으므로 자동 재시도하거나 승인 대기 정보를 지우지 않습니다.
        st.session_state.execution_uncertain = True
        st.session_state.error_message = "요청 처리 중 오류가 발생했습니다. 중복 실행을 막기 위해 자동으로 다시 실행하지 않습니다."


st.set_page_config(page_title="디스코드 미니 비서",          # 브라우저 탭에 보이는 제목
                   page_icon=":material/forum:")          # 브라우저 탭에 보이는 아이콘
st.title("디스코드 미니 비서")  # 화면 맨 위 제목
st.caption("할 일과 디스코드를 돕는 미니 비서입니다. 변경 작업은 정책에 따라 승인을 요청합니다.")

if not os.getenv("UPSTAGE_API_KEY"):  # 값을 화면에 보이지 않고 있는지만 확인합니다
    st.warning("저장소 맨 위 .env 에 UPSTAGE_API_KEY 를 적고 앱을 다시 켭니다.")
    st.stop()
later = [name for name in ("TIMELY_API_KEY", "DATA_GO_KR_KEY", "YOUTUBE_API_KEY", "DISCORD_TOKEN", "DISCORD_ALERT_CHANNEL_ID") if not os.getenv(name)]  # 그래프와 MCP 서버를 연결하면 쓰는 키
if later:
    st.info(f"저장소 맨 위 .env 에 아직 {', '.join(later)} 가 없습니다. 준비 절과 2단계를 마치면 적습니다.")

# TODO 5단계: 사이드바(st.sidebar)에 "새 대화" 버튼을 둡니다
if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid4().hex
if "pending" not in st.session_state:
    st.session_state.pending = []
if "execution_uncertain" not in st.session_state:
    st.session_state.execution_uncertain = False
if "error_message" not in st.session_state:
    st.session_state.error_message = ""

if st.sidebar.button("새 대화"):
    st.session_state.thread_id = uuid4().hex
    st.session_state.messages = []
    st.session_state.pending = []
    st.session_state.execution_uncertain = False
    st.session_state.error_message = ""
    st.rerun()

if "messages" not in st.session_state:  # 처음 열 때만 빈 대화 기록을 만듭니다
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 비서, user 는 나입니다
    st.markdown("할 일과 일정, 디스코드 채널에 대해 말로 부탁합니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# TODO 5단계: 그래프가 승인 후 실행 도구 앞에서 멈추면 도구 이름과 인자, 승인과 거절 버튼을 보이고 누른 결정으로 이어 갑니다
if st.session_state.error_message:
    st.error(st.session_state.error_message)
    if st.button("체크포인트 상태 확인"):
        async def inspect_checkpoint():
            async with open_assistant() as (session, _):
                return await session.graph.aget_state({"configurable": {"thread_id": st.session_state.thread_id}}, subgraphs=True)
        try:
            snapshot = asyncio.run(inspect_checkpoint())
            st.info(f"저장된 다음 노드: {snapshot.next or '없음'}. 자동 재실행은 하지 않았습니다.")
        except Exception:
            st.error("체크포인트를 확인하지 못했습니다. 설정과 실행 환경을 확인해 주세요.")

if st.session_state.pending:
    st.subheader("실행 승인 요청")
    st.write("실행할 도구와 인자를 확인해 주세요.")
    for index, request in enumerate(st.session_state.pending):
        st.markdown(f"**{index + 1}. {request['name']}**")
        st.json(request["args"])

    if len(st.session_state.pending) == 1:
        approve_column, reject_column = st.columns(2)
        approve = approve_column.button("승인", type="primary", disabled=st.session_state.execution_uncertain)
        reject = reject_column.button("거절", disabled=st.session_state.execution_uncertain)
        decisions = [{"type": "approve" if approve else "reject"}] if approve or reject else None
    else:
        with st.form("approval_form"):
            choices = [st.radio(f"{i + 1}번 요청 결정", ("선택", "승인", "거절"), key=f"decision_{st.session_state.approval_batch_id}_{i}", horizontal=True) for i in range(len(st.session_state.pending))]
            submit = st.form_submit_button("결정 제출", disabled=st.session_state.execution_uncertain)
        decisions = None
        if submit:
            if "선택" in choices:
                st.warning("모든 요청의 승인 또는 거절을 선택해 주세요.")
            else:
                decisions = [{"type": "approve" if choice == "승인" else "reject"} for choice in choices]
    if decisions:
        run_graph(Command(resume={"decisions": decisions}))
        st.rerun()

question = st.chat_input("예: 오늘 할 일 추천해 줘", disabled=bool(st.session_state.pending) or st.session_state.execution_uncertain)  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})  # 내 말을 대화 기록에 더합니다
    with st.chat_message("user"):
        st.markdown(question)  # 내 말 말풍선
    with st.chat_message("assistant"):
        run_graph(question)  # 답을 기다리는 동안 도는 표시
    st.rerun()  # 답 말풍선
