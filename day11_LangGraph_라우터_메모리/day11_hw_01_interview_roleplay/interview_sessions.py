"""SQLite 면접 세션 목록과 이어 하기 콘솔."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_typesafe import TypeSafeClassifier
from langchain_upstage import ChatUpstage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StateSnapshot

from interview_graph import (
    INTERVIEWERS,
    ChoiceRequestError,
    InterviewState,
    build_graph,
    new_session_input,
    trace_turn,
)

DB_PATH = Path(__file__).resolve().with_name("checkpoint.db")


@dataclass(frozen=True)
class SessionInfo:
    thread_id: str
    company: str
    job_role: str
    interviewer: str
    created_at: str


class SessionError(RuntimeError):
    """새 면접을 준비하거나 저장된 면접을 읽을 수 없는 경우."""


def session_config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


class InterviewSessions:
    def __init__(self, conn: sqlite3.Connection, graph: CompiledStateGraph):
        self.conn = conn
        self.graph = graph

    def create_session(self, company: str, job_role: str, interviewer_text: str) -> SessionInfo:
        if not company.strip() or not job_role.strip():
            raise SessionError("회사와 직무를 모두 입력해 주세요.")

        thread_id = str(uuid4())
        state, trace = trace_turn(
            self.graph,
            new_session_input(company, job_role, interviewer_text),
            session_config(thread_id),
        )
        if not state.get("interviewer") or not state.get("current_question"):
            messages = trace["새 메시지"]
            raise SessionError(messages[-1] if messages else "첫 면접 질문을 준비하지 못했어요.")

        return self.register_saved_session(thread_id)

    def register_saved_session(self, thread_id: str) -> SessionInfo:
        """첫 질문까지 준비된 체크포인트를 모델 호출 없이 목록에 등록한다."""
        snapshot = self._get_snapshot(thread_id)
        state = cast(InterviewState, snapshot.values)
        settings = _session_settings(state)
        existing = self._find_session(thread_id)
        if existing is not None:
            self._check_settings(existing, settings)
            return existing

        if snapshot.next or state.get("round_results") or not state.get("current_question"):
            raise SessionError("첫 질문까지 준비된 새 세션만 목록에 등록할 수 있어요.")
        if snapshot.created_at is None:
            raise SessionError("저장된 세션의 생성 시각을 확인할 수 없어요.")

        created_at = datetime.fromisoformat(snapshot.created_at).astimezone(UTC).isoformat()
        try:
            with self.conn:
                self.conn.execute(
                    """
                    INSERT INTO interview_sessions (thread_id, company, job_role, interviewer, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT (thread_id) DO NOTHING
                    """,
                    (thread_id, *settings, created_at),
                )
            saved = self._find_session(thread_id)
        except sqlite3.Error:
            raise SessionError(
                f"면접은 저장됐지만 목록에 등록하지 못했어요. 기존 세션 등록에서 이 ID로 다시 시도해 주세요: {thread_id}"
            ) from None

        if saved is None:
            raise SessionError(f"등록된 세션을 확인할 수 없어요. 이 ID로 다시 확인해 주세요: {thread_id}")
        self._check_settings(saved, settings)
        return saved

    def list_sessions(self) -> list[SessionInfo]:
        rows = self.conn.execute(
            """
            SELECT thread_id, company, job_role, interviewer, created_at
            FROM interview_sessions
            ORDER BY created_at DESC, thread_id DESC
            """
        )
        return [SessionInfo(*row) for row in rows]

    def load_session(self, thread_id: str) -> InterviewState:
        snapshot = self._get_registered_snapshot(thread_id)
        return cast(InterviewState, snapshot.values)

    def continue_session(self, thread_id: str, text: str) -> tuple[InterviewState, dict]:
        if not text.strip():
            raise SessionError("답변이나 요청을 입력해 주세요.")
        snapshot = self._get_registered_snapshot(thread_id)
        if snapshot.next:
            raise SessionError("이전 실행이 끝나지 않았어요. 저장 상태를 먼저 확인해 주세요.")

        inputs: InterviewState = {"event": "chat", "messages": [HumanMessage(content=text)]}
        return trace_turn(self.graph, inputs, session_config(thread_id))

    def _find_session(self, thread_id: str) -> SessionInfo | None:
        row = self.conn.execute(
            """
            SELECT thread_id, company, job_role, interviewer, created_at
            FROM interview_sessions
            WHERE thread_id = ?
            """,
            (thread_id,),
        ).fetchone()
        return SessionInfo(*row) if row is not None else None

    def _get_snapshot(self, thread_id: str) -> StateSnapshot:
        snapshot = self.graph.get_state(session_config(thread_id))
        if not snapshot.values:
            raise SessionError("저장된 면접 상태를 찾을 수 없어요.")
        return snapshot

    def _get_registered_snapshot(self, thread_id: str) -> StateSnapshot:
        listed = self._find_session(thread_id)
        if listed is None:
            raise SessionError("목록에서 해당 세션을 찾을 수 없어요.")
        snapshot = self._get_snapshot(thread_id)
        self._check_settings(listed, _session_settings(cast(InterviewState, snapshot.values)))
        return snapshot

    @staticmethod
    def _check_settings(listed: SessionInfo, settings: tuple[str, str, str]) -> None:
        if (listed.company, listed.job_role, listed.interviewer) != settings:
            raise SessionError("목록의 회사·직무·면접관이 저장된 State와 일치하지 않아요.")


def _session_settings(state: InterviewState) -> tuple[str, str, str]:
    company = state.get("company")
    job_role = state.get("job_role")
    interviewer = state.get("interviewer")
    if not company or not job_role or interviewer not in INTERVIEWERS:
        raise SessionError("State에 확정된 회사·직무·면접관이 없어요.")
    return company, job_role, cast(str, interviewer)


@contextmanager
def open_sessions(
    database: Path = DB_PATH,
    *,
    jev: TypeSafeClassifier | None = None,
    solar: ChatUpstage | None = None,
) -> Iterator[InterviewSessions]:
    with closing(sqlite3.connect(database, check_same_thread=False)) as conn:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS interview_sessions (
                    thread_id TEXT PRIMARY KEY NOT NULL,
                    company TEXT NOT NULL,
                    job_role TEXT NOT NULL,
                    interviewer TEXT NOT NULL CHECK (interviewer IN ('기술', '인성', '압박')),
                    created_at TEXT NOT NULL
                )
            """)
        graph = build_graph(jev, solar, checkpointer=SqliteSaver(conn))
        yield InterviewSessions(conn, graph)


def _show_session(state: InterviewState) -> None:
    company, job_role, interviewer = _session_settings(state)
    rounds = state.get("round_results", [])
    scores = ", ".join(f"{row['round_no']}라운드 {row['score']}점" for row in rounds)
    print(f"\n{company} · {job_role} · {interviewer} 면접 | 완료 {len(rounds)}라운드")
    print(f"점수: {scores or '아직 채점 기록 없음'}")
    if state.get("current_question"):
        print(f"대기 질문: {state['current_question']}")
    for message in state["messages"]:
        role = {"human": "나", "ai": "면접관"}.get(message.type, message.type)
        print(f"{role}: {message.content}")


def _chat(sessions: InterviewSessions, thread_id: str) -> None:
    _show_session(sessions.load_session(thread_id))
    while text := input("\n메시지 (빈 줄: 목록 메뉴로 돌아가기): ").strip():
        _, trace = sessions.continue_session(thread_id, text)
        for message in trace["새 메시지"]:
            print(message)


def main() -> None:
    try:
        with open_sessions() as sessions:
            while command := input("\n1 새 세션 | 2 목록 보기 | 3 이어 하기 | 4 목록 등록 다시 시도 | Enter 종료: ").strip():
                try:
                    if command == "1":
                        session = sessions.create_session(
                            input("회사: "), input("직무: "), input("원하는 면접관: ")
                        )
                        print(f"세션 ID: {session.thread_id}")
                        _chat(sessions, session.thread_id)
                    elif command == "2":
                        listed = sessions.list_sessions()
                        for session in listed:
                            print(
                                f"{session.thread_id} | {session.company} · {session.job_role}"
                                f" · {session.interviewer} | {session.created_at}"
                            )
                        if not listed:
                            print("저장된 면접 세션이 없어요.")
                    elif command == "3":
                        _chat(sessions, input("세션 ID: ").strip())
                    elif command == "4":
                        session = sessions.register_saved_session(input("세션 ID: ").strip())
                        print(f"목록 등록 완료: {session.thread_id}")
                    else:
                        print("1~4 중 하나를 입력해 주세요.")
                except (SessionError, ChoiceRequestError) as error:
                    print(error)
                except sqlite3.Error:
                    print("세션 DB를 읽거나 쓰지 못했어요.")
    except EOFError:
        return
    except sqlite3.Error:
        print("세션 DB를 열지 못했어요.")


if __name__ == "__main__":
    main()
