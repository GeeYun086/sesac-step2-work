"""저장된 면접을 시작하고 이어 하는 Streamlit 대화 화면."""

import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values
from langchain_core.messages import AIMessage, HumanMessage

from interview_graph import ChoiceRequestError, InterviewState, format_final_report
from interview_sessions import InterviewSessions, SessionError, SessionInfo, open_sessions
from interview_solar import MAX_ROUNDS

HERE = Path(__file__).resolve().parent
KST = timezone(timedelta(hours=9))
SESSION_KEY = "active_thread_id"


def load_env():
    """이 폴더에서 위로 올라가 저장소의 .env를 환경 변수로 읽는다."""
    folders = [HERE, *HERE.parents]
    tops = [folder for folder in folders if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()]
    nearest = [folder for folder in folders if (folder / ".env").is_file()]
    for folder in (tops or nearest)[:1]:
        for key, value in dotenv_values(folder / ".env").items():
            if value:
                os.environ[key] = value


def session_labels(items: list[SessionInfo]) -> dict[str, str]:
    by_prefix: dict[str, list[str]] = {}
    for item in items:
        prefix = item.thread_id[:8]
        by_prefix.setdefault(prefix, []).append(item.thread_id)

    labels = {}
    for item in items:
        thread_id = item.thread_id
        prefix = thread_id[:8]
        prefix_size = len(prefix)
        while any(
            other_id != thread_id and other_id.startswith(thread_id[:prefix_size])
            for other_id in by_prefix[prefix]
        ):
            prefix_size += 1
        created_at = datetime.fromisoformat(item.created_at).astimezone(KST)
        labels[thread_id] = (
            f"{item.company} · {item.job_role} · {item.interviewer} · "
            f"{created_at:%Y-%m-%d %H:%M} · {thread_id[:prefix_size]}"
        )
    return labels


def select_session(sessions: InterviewSessions) -> str | None:
    with st.sidebar:
        st.subheader("새 면접")
        with st.form("new_session"):
            company = st.text_input("회사")
            job_role = st.text_input("직무")
            interviewer = st.selectbox("면접관", ("기술", "인성", "압박"))
            submitted = st.form_submit_button("새 세션 시작", type="primary")

        if submitted:
            if not company.strip() or not job_role.strip():
                st.warning("회사와 직무를 모두 입력해 주세요.")
            else:
                try:
                    with st.spinner("첫 면접 질문을 준비하고 있어요."):
                        created = sessions.create_session(company, job_role, f"{interviewer} 면접으로 할래")
                except (ChoiceRequestError, SessionError) as error:
                    st.error(str(error))
                else:
                    st.session_state[SESSION_KEY] = created.thread_id

        st.subheader("이어 할 면접")
        labels = session_labels(sessions.list_sessions())
        if not labels:
            st.caption("아직 저장된 면접이 없어요.")
            return None
        if st.session_state.get(SESSION_KEY) not in labels:
            st.session_state.pop(SESSION_KEY, None)
        return st.selectbox(
            "저장된 세션",
            options=list(labels),
            format_func=labels.__getitem__,
            index=None,
            key=SESSION_KEY,
            placeholder="이어 할 면접을 고르세요",
        )


def render_interview(state: InterviewState) -> None:
    rounds = state.get("round_results", [])
    completed = len(rounds)
    report = state.get("final_report")

    st.subheader(f"{state['company']} · {state['job_role']}")
    status = f"{state['interviewer']} 면접 · 완료 {completed}/{MAX_ROUNDS}"
    if state.get("current_question") and completed < MAX_ROUNDS:
        status += f" · {completed + 1}번 질문 대기 중"
    st.text(status)
    if rounds:
        total = sum(result["score"] for result in rounds)
        scores = " · ".join(f"{result['round_no']}R {result['score']}점" for result in rounds)
        st.text(f"현재 점수 합계 {total}점")
        st.caption(scores)
    else:
        st.caption("아직 채점 기록이 없어요.")

    st.divider()
    st.subheader("면접 대화")
    report_text = format_final_report(report) if report else None
    for message in state.get("messages", []):
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                if report_text and message.content == report_text:
                    with st.expander("대화에 저장된 최종 리포트 원문"):
                        st.markdown(message.content)
                else:
                    st.markdown(message.content)

    if report:
        st.divider()
        st.subheader("최종 리포트")
        st.markdown(f"**총점 {report['total_score']}/{MAX_ROUNDS * 5}점**")
        for label, points in (
            ("강점", report["strengths"]),
            ("약점", report["weaknesses"]),
            ("다음에 연습할 것", report["next_practice"]),
        ):
            st.markdown(f"**{label}**")
            for point in points:
                evidence = ", ".join(f"{number}라운드" for number in point["rounds"])
                st.markdown(f"- {point['text']} ({evidence})")
    elif completed >= MAX_ROUNDS:
        st.info("면접 완료 · 리포트 미생성. ‘결과 보여 줘’를 입력해 다시 요청할 수 있어요.")


def show_interview(sessions: InterviewSessions, thread_id: str) -> None:
    try:
        state = sessions.load_session(thread_id)
    except SessionError as error:
        st.error(str(error))
        return

    body = st.container()
    text = st.chat_input("답변이나 요청을 입력하세요", key=f"chat_{thread_id}")
    if text is not None:
        with body:
            try:
                with st.spinner("면접관이 답변을 확인하고 있어요."):
                    sessions.continue_session(thread_id, text)
            except (ChoiceRequestError, SessionError) as error:
                st.error(str(error))
            try:
                state = sessions.load_session(thread_id)
            except SessionError as error:
                st.error(str(error))
                return
    with body:
        render_interview(state)


def main() -> None:
    st.set_page_config(page_title="면접 롤플레잉", page_icon=":material/record_voice_over:")
    st.title("면접 롤플레잉")
    load_env()
    missing = [name for name in ("UPSTAGE_API_KEY", "TIMELY_API_KEY") if not os.getenv(name)]
    if missing:
        st.warning(f"저장소 맨 위 .env에 {', '.join(missing)}를 적고 앱을 다시 켜 주세요.")
        return

    try:
        with open_sessions() as sessions:
            thread_id = select_session(sessions)
            if thread_id is None:
                st.info("사이드바에서 새 면접을 시작하거나 저장된 세션을 고르세요.")
                return
            show_interview(sessions, thread_id)
    except sqlite3.Error:
        st.error("면접 저장소를 열거나 갱신하지 못했어요. 페이지를 다시 불러와 주세요.")


if __name__ == "__main__":
    main()
