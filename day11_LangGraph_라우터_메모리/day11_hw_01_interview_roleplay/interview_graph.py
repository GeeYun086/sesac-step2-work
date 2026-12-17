"""면접 롤플레잉 3단계의 StateGraph와 콘솔 확인 예시."""

import argparse
import json
import os
from functools import cache, partial
from pathlib import Path
from typing import Annotated, Literal, NotRequired, TypedDict, cast

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_typesafe import Choice, ChoiceAnswer, TypeSafeClassifier
from langchain_typesafe.client import TypeSafeError
from langchain_upstage import ChatUpstage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from interview_solar import (
    MAX_ROUNDS,
    FinalReport,
    Interviewer,
    ReportPoint,
    RoundResult,
    SolarRequestError,
    request_final_report,
    request_grade,
    request_question,
    round_focus,
)

HERE = Path(__file__).resolve().parent
JEV_URL = "https://api.timelyrouter.ai"

InterviewerChoice = Literal["기술", "인성", "압박", "선택 불명확"]
Intent = Literal["답변", "결과 요청", "면접관 변경 요청", "잡담", "불명확한 발화"]


class InterviewState(TypedDict):
    event: Literal["new_session", "chat"]
    messages: Annotated[list, add_messages]
    company: NotRequired[str]
    job_role: NotRequired[str]
    interviewer_choice: NotRequired[InterviewerChoice]
    interviewer: NotRequired[Interviewer]
    current_question: NotRequired[str | None]
    round_results: NotRequired[list[RoundResult]]
    final_report: NotRequired[FinalReport | None]
    intent: NotRequired[Intent]
    intent_probabilities: NotRequired[dict[str, float]]
    interviewer_probabilities: NotRequired[dict[str, float]]


INTERVIEWER_QUESTION = Choice(
    instructions=(
        "새 모의 면접의 설정 단계이다. 현재 발화에서 사용자가 긍정적으로 요청한 면접관이 정확히 하나인지 판단하라. "
        "단어가 언급됐다는 이유로 고르지 말고 부정 표현과 조건을 읽어라. 유형을 고르지 않았거나 특정 유형을 제외하기만 했거나 "
        "여러 유형을 똑같이 허용하거나 면접과 무관하면 '선택 불명확'을 고른다."
    ),
    criteria={
        "기술": "기술 면접 또는 직무 기술·지식·기술적 문제 해결을 평가하는 면접관을 한 가지 선택했다.",
        "인성": "인성 면접 또는 경험·협업·가치관을 평가하는 면접관을 한 가지 선택했다.",
        "압박": "압박 면접 또는 압박 상황에서의 대처와 답변 근거를 집중적으로 묻는 면접관을 한 가지 선택했다.",
        "선택 불명확": "선택 없음, 관련 없는 발화, 특정 유형에 대한 반대만 있음, 여러 후보 중 선호가 하나로 정해지지 않음.",
    },
)

INTENT_QUESTION = Choice(
    instructions=(
        "모의 면접의 진행 상태, 질문과 사용자의 최신 발화를 보고 가장 맞는 유형 한 개를 고른다. "
        "면접이 끝났어도 결과 조회와 면접관 변경 요청을 구분한다. "
        "완료 후 마지막 질문에 대한 추가 답변은 답변으로 분류한다. "
        "질문에 대한 응답에 포함된 단어만 보고 제어 요청으로 간주하지 않는다. 실제 답변과 명시적인 별도 제어 요청이 한 발화에 "
        "함께 있어 각각 처리해야 하거나 서로 다른 요청을 함께 하면 불명확한 발화로 고른다."
    ),
    criteria={
        "답변": "대기 중인 질문이나 완료된 면접의 마지막 질문에 답한다. 질문에 대한 '잘 모르겠습니다'도 답변이다.",
        "결과 요청": "점수, 진행 현황, 리포트를 보여 달라는 분명한 요청이다.",
        "면접관 변경 요청": "현재 세션의 면접관을 다른 유형으로 바꿔 달라는 분명한 요청이다.",
        "잡담": "면접 응답이나 제어와 무관하지만 의미가 명확한 인사나 일상 대화다.",
        "불명확한 발화": "맥락을 봐도 무엇을 하길 원하는지 모호하거나, 한 턴에서 두 가지 행위를 동시에 요구한다.",
    },
)

INTERVIEWERS = {"기술", "인성", "압박"}
INTENT_ROUTES = {
    "답변": "답변 상태 확인",
    "결과 요청": "결과 조회",
    "면접관 변경 요청": "변경 안내",
    "잡담": "잡담 응답",
    "불명확한 발화": "추가 확인",
}
PLACEHOLDER_REPLIES = {
    "잡담 응답": "[잡담 응답 자리 표시] 잡담으로 분류했어요.",
    "추가 확인": "[추가 확인 자리 표시] 어떤 요청인지 하나씩 다시 말해 주세요.",
}


class ChoiceRequestError(RuntimeError):
    """이번 턴의 Jev 선택을 사용할 수 없을 때 발생하는 실행 오류."""


@cache
def load_project_env() -> None:
    root = next(folder for folder in HERE.parents if (folder / "pyproject.toml").is_file())
    load_dotenv(root / ".env", override=True)


@cache
def load_jev() -> TypeSafeClassifier:
    load_project_env()
    api_key = os.environ.get("TIMELY_API_KEY")
    if not api_key:
        raise ChoiceRequestError("TIMELY_API_KEY를 실행 환경에서 찾을 수 없어요.")
    return TypeSafeClassifier(model="jev", api_key=api_key, base_url=JEV_URL, timeout=12)


@cache
def load_solar() -> ChatUpstage:
    load_project_env()
    api_key = os.environ.get("UPSTAGE_API_KEY")
    if not api_key:
        raise SolarRequestError("UPSTAGE_API_KEY를 실행 환경에서 찾을 수 없어요.")
    return ChatUpstage(
        model="solar-mini-4-5", api_key=api_key, temperature=0, timeout=25, max_retries=0
    )


def ask_choice(
    jev: TypeSafeClassifier, question: Choice, context: dict[str, str]
) -> ChoiceAnswer:
    try:
        response = jev.invoke({"state": context, "questions": {"choice": question}})
        answer = response.choices["choice"]
    except TypeSafeError as error:
        raise ChoiceRequestError(f"Jev 호출 실패 ({type(error).__name__})") from None
    except KeyError:
        raise ChoiceRequestError("Jev 응답에 요청한 선택 결과가 없어요.") from None

    if answer.choice not in question.criteria:
        raise ChoiceRequestError("Jev가 등록되지 않은 선택지를 반환했어요.")
    return answer


def latest_user_text(state: InterviewState) -> str:
    messages = state.get("messages", [])
    if not messages or not isinstance(messages[-1], HumanMessage):
        raise ValueError("이번 턴의 사용자 메시지 한 건을 전달해 주세요.")
    content = messages[-1].content
    if not isinstance(content, str):
        raise ValueError("사용자 메시지는 문자열로 전달해 주세요.")
    return content.strip()


def validate_session_input(state: InterviewState) -> dict[str, object]:
    return {
        "company": state.get("company", "").strip(),
        "job_role": state.get("job_role", "").strip(),
    }


def session_input_complete(state: InterviewState) -> bool:
    return bool(state.get("company") and state.get("job_role"))


def choose_interviewer(
    state: InterviewState, *, jev: TypeSafeClassifier | None = None
) -> dict[str, object]:
    text = latest_user_text(state)
    if not text:
        return {}
    answer = ask_choice(
        jev if jev is not None else load_jev(),
        INTERVIEWER_QUESTION,
        {"사용자 발화": text},
    )
    return {
        "interviewer_choice": cast(InterviewerChoice, answer.choice),
        "interviewer_probabilities": answer.probabilities,
    }


def confirm_session(state: InterviewState) -> dict[str, object]:
    choice = state.get("interviewer_choice")
    if choice not in INTERVIEWERS:
        raise ValueError("면접관을 확정하기 전에 유효한 선택이 필요해요.")
    return {
        "interviewer": cast(Interviewer, choice),
        "current_question": None,
        "round_results": [],
        "final_report": None,
    }


def request_session_input(state: InterviewState) -> dict[str, object]:
    missing = [
        label
        for field, label in (("company", "회사"), ("job_role", "직무"))
        if not state.get(field)
    ]
    if missing:
        reply = f"{'와 '.join(missing)} 항목을 입력해 주세요."
    else:
        reply = "기술·인성·압박 면접관 중 원하는 한 유형을 알려 주세요."
    return {"messages": [AIMessage(content=reply)]}


def classify_utterance(
    state: InterviewState, *, jev: TypeSafeClassifier | None = None
) -> dict[str, object]:
    context = {"사용자 발화": latest_user_text(state)}
    if interview_complete(state):
        context["면접 상태"] = "5라운드 면접 종료"
        context["완료된 면접의 마지막 질문"] = state["round_results"][-1]["question"]
    elif question := state.get("current_question"):
        context["현재 질문"] = question
    answer = ask_choice(jev if jev is not None else load_jev(), INTENT_QUESTION, context)
    return {
        "intent": cast(Intent, answer.choice),
        "intent_probabilities": answer.probabilities,
    }


def route_entry(state: InterviewState) -> Literal["new_session", "chat"]:
    text = latest_user_text(state)
    event = state.get("event")
    if event == "new_session":
        if state.get("interviewer"):
            raise ValueError("새 면접은 새 세션에서 시작해 주세요.")
    elif event == "chat":
        if state.get("interviewer") not in INTERVIEWERS:
            raise ValueError("채팅 전에 면접관을 확정해 주세요.")
        if not text:
            raise ValueError("채팅 메시지를 입력해 주세요.")
    else:
        raise ValueError("입력 종류는 new_session 또는 chat이어야 해요.")
    return event


def route_session_input(state: InterviewState) -> str:
    return "입력 완료" if session_input_complete(state) else "회사·직무 누락"


def route_interviewer(state: InterviewState) -> str:
    if latest_user_text(state) and state.get("interviewer_choice") in INTERVIEWERS:
        return "유효한 면접관"
    return "빈 입력·선택 불명확"


def route_intent(state: InterviewState) -> Intent:
    return state["intent"]


def check_answer_state(state: InterviewState) -> dict[str, object]:
    """답변 경로에서 공백뿐인 질문도 없는 것으로 처리한다."""
    question = state.get("current_question")
    if question is not None and not question.strip():
        return {"current_question": None}
    return {}


def route_answer(state: InterviewState) -> str:
    if interview_complete(state):
        return "면접 완료"
    return "채점할 질문 있음" if state.get("current_question") else "채점할 질문 없음"


def generate_question(
    state: InterviewState, *, solar: ChatUpstage | None = None
) -> dict[str, object]:
    history = state.get("round_results", [])
    if state.get("current_question") or len(history) >= MAX_ROUNDS:
        return {}
    try:
        question = request_question(
            solar if solar is not None else load_solar(),
            company=state["company"],
            job_role=state["job_role"],
            interviewer=state["interviewer"],
            round_no=len(history) + 1,
            history=history,
        )
    except SolarRequestError as error:
        return {"messages": [AIMessage(content=f"질문을 만들지 못했어요. {error}")]}

    return {"current_question": question, "messages": [AIMessage(content=question)]}


def grade_answer(
    state: InterviewState, *, solar: ChatUpstage | None = None
) -> dict[str, object]:
    question = state.get("current_question")
    history = state.get("round_results", [])
    if not question or len(history) >= MAX_ROUNDS:
        return {}
    answer = latest_user_text(state)
    try:
        grade = request_grade(solar if solar is not None else load_solar(), question=question, answer=answer)
    except SolarRequestError as error:
        return {"messages": [AIMessage(content=f"채점을 완료하지 못했어요. {error}")]}

    round_no = len(history) + 1
    record: RoundResult = {
        "round_no": round_no,
        "focus": round_focus(state["interviewer"], round_no),
        "question": question,
        "answer": answer,
        "score": grade.score,
        "strength": grade.strength,
        "improvement": grade.improvement,
    }
    feedback = (
        f"{round_no}라운드 피드백\n"
        f"점수: {grade.score}/5\n"
        f"잘한 점: {grade.strength}\n"
        f"고칠 점: {grade.improvement}"
    )
    return {
        "round_results": [*history, record],
        "current_question": None,
        "messages": [AIMessage(content=feedback)],
    }


def route_after_grade(state: InterviewState) -> str:
    if state.get("current_question"):
        return "채점 실패"
    if interview_complete(state):
        return "5라운드 완료"
    return "1~4라운드 완료"


def interview_complete(state: InterviewState) -> bool:
    return len(state.get("round_results", [])) >= MAX_ROUNDS


def final_score(history: list[RoundResult]) -> int:
    if [record.get("round_no") for record in history] != list(range(1, MAX_ROUNDS + 1)):
        raise ValueError("1~5라운드 기록이 순서대로 한 건씩 있어야 합니다.")
    if any(
        type(record.get("round_no")) is not int
        or type(record.get("score")) is not int
        or not 1 <= record["score"] <= 5
        for record in history
    ):
        raise ValueError("라운드 번호와 점수는 1~5 사이의 정수여야 합니다.")
    return sum(record["score"] for record in history)


def format_final_report(report: FinalReport) -> str:
    lines = [f"최종 리포트 · 총점 {report['total_score']}/{MAX_ROUNDS * 5}점"]
    for label, key in (
        ("강점", "strengths"),
        ("약점", "weaknesses"),
        ("다음에 연습할 것", "next_practice"),
    ):
        lines.extend(("", label))
        for point in report[key]:
            rounds = ", ".join(f"{number}라운드" for number in point["rounds"])
            lines.append(f"- [{rounds}] {point['text']}")
    return "\n".join(lines)


def generate_final_report(
    state: InterviewState, *, solar: ChatUpstage | None = None
) -> dict[str, object]:
    if saved := state.get("final_report"):
        return {"messages": [AIMessage(content=format_final_report(saved))]}

    history = state.get("round_results", [])
    try:
        total = final_score(history)
    except ValueError as error:
        return {"messages": [AIMessage(content=f"채점 기록을 확인해 주세요. {error}")]}

    try:
        draft = request_final_report(
            solar if solar is not None else load_solar(),
            company=state["company"],
            job_role=state["job_role"],
            history=history,
        )
    except SolarRequestError:
        scores = ", ".join(f"{record['round_no']}라운드 {record['score']}점" for record in history)
        return {"messages": [AIMessage(content=(
            f"라운드 점수: {scores}\n"
            f"확정 총점: {total}/{MAX_ROUNDS * 5}점\n"
            "리포트를 만들지 못했어요. ‘결과 보여 줘’라고 입력하면 리포트만 다시 만들어요."
        ))]}

    report: FinalReport = {
        "total_score": total,
        "strengths": [cast(ReportPoint, point.model_dump()) for point in draft.strengths],
        "weaknesses": [cast(ReportPoint, point.model_dump()) for point in draft.weaknesses],
        "next_practice": [cast(ReportPoint, point.model_dump()) for point in draft.next_practice],
    }
    return {"final_report": report, "messages": [AIMessage(content=format_final_report(report))]}


def lookup_result(state: InterviewState) -> dict[str, object]:
    if interview_complete(state):
        if report := state.get("final_report"):
            return {"messages": [AIMessage(content=format_final_report(report))]}
        # 재시도 결과는 리포트 생성 노드에서 한 번만 안내한다.
        return {}

    history = state.get("round_results", [])
    completed = len(history)
    points = sum(item["score"] for item in history)
    return {"messages": [AIMessage(content=(
        f"현재 {completed}/{MAX_ROUNDS}라운드 완료, {MAX_ROUNDS - completed}라운드 남았어요. "
        f"지금까지의 점수 합은 {points}점이에요."
    ))]}


def route_result_lookup(state: InterviewState) -> str:
    if interview_complete(state) and state.get("final_report") is None:
        return "완료·리포트 없음"
    return "조회 완료"


def show_interview_status(state: InterviewState) -> dict[str, object]:
    if interview_complete(state):
        reply = "5라운드 면접이 끝났어요. ‘결과 보여 줘’라고 입력하면 리포트를 확인할 수 있어요."
    else:
        reply = "지금은 대기 중인 질문이 없어요."
    return {"messages": [AIMessage(content=reply)]}


def show_change_notice(state: InterviewState) -> dict[str, object]:
    return {"messages": [AIMessage(content=(
        f"이 세션의 {state['interviewer']} 면접관 설정은 유지돼요. "
        "다른 면접관으로 연습하려면 새 세션을 열어 주세요."
    ))]}


def placeholder(_state: InterviewState, *, reply: str) -> dict[str, object]:
    return {"messages": [AIMessage(content=reply)]}


def build_graph(
    jev: TypeSafeClassifier | None = None,
    solar: ChatUpstage | None = None,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
):
    builder = StateGraph(InterviewState)
    builder.add_node("세션 입력 확인", validate_session_input)
    builder.add_node("면접관 고르기", partial(choose_interviewer, jev=jev))
    builder.add_node("세션 확정", confirm_session)
    builder.add_node("입력 보완 안내", request_session_input)
    builder.add_node("발화 분류", partial(classify_utterance, jev=jev))
    builder.add_node("답변 상태 확인", check_answer_state)
    builder.add_node("질문 생성", partial(generate_question, solar=solar))
    builder.add_node("답변 채점", partial(grade_answer, solar=solar))
    builder.add_node("최종 리포트 생성", partial(generate_final_report, solar=solar))
    builder.add_node("결과 조회", lookup_result)
    builder.add_node("면접 상태 안내", show_interview_status)
    builder.add_node("변경 안내", show_change_notice)
    for name, reply in PLACEHOLDER_REPLIES.items():
        builder.add_node(name, partial(placeholder, reply=reply))

    builder.add_conditional_edges(
        START, route_entry, {"new_session": "세션 입력 확인", "chat": "발화 분류"}
    )
    builder.add_conditional_edges(
        "세션 입력 확인", route_session_input,
        {"입력 완료": "면접관 고르기", "회사·직무 누락": "입력 보완 안내"},
    )
    builder.add_conditional_edges(
        "면접관 고르기", route_interviewer,
        {"유효한 면접관": "세션 확정", "빈 입력·선택 불명확": "입력 보완 안내"},
    )
    builder.add_edge("세션 확정", "질문 생성")
    builder.add_conditional_edges("발화 분류", route_intent, INTENT_ROUTES)
    builder.add_conditional_edges(
        "답변 상태 확인", route_answer,
        {
            "채점할 질문 있음": "답변 채점",
            "채점할 질문 없음": "면접 상태 안내",
            "면접 완료": "면접 상태 안내",
        },
    )
    builder.add_conditional_edges(
        "답변 채점", route_after_grade,
        {"채점 실패": END, "5라운드 완료": "최종 리포트 생성", "1~4라운드 완료": "질문 생성"},
    )
    builder.add_conditional_edges(
        "결과 조회", route_result_lookup,
        {"완료·리포트 없음": "최종 리포트 생성", "조회 완료": END},
    )

    for name in ("입력 보완 안내", "질문 생성", "최종 리포트 생성", "면접 상태 안내", "변경 안내", *PLACEHOLDER_REPLIES):
        builder.add_edge(name, END)
    return builder.compile(checkpointer=checkpointer)


def new_session_input(company: str, job_role: str, text: str) -> InterviewState:
    return {
        "event": "new_session",
        "company": company,
        "job_role": job_role,
        "messages": [HumanMessage(content=text)],
    }


def chat_input(session: InterviewState, text: str) -> InterviewState:
    # 체크포인터를 연결하기 전에는 이전 실행의 상태를 이어 전달한다.
    return {
        **session,
        "event": "chat",
        "messages": [*session["messages"], HumanMessage(content=text)],
    }


def trace_turn(
    graph, inputs: InterviewState, config: RunnableConfig | None = None
) -> tuple[InterviewState, dict]:
    visited = []
    new_messages = []
    final_state = inputs
    decision = {}
    for part in graph.stream(inputs, config, stream_mode=["updates", "values"], version="v2"):
        if part["type"] == "values":
            final_state = part["data"]
        elif part["type"] == "updates":
            for name, update in part["data"].items():
                visited.append(name)
                if update:
                    new_messages.extend(message.content for message in update.get("messages", []))
                if name == "발화 분류":
                    decision = {
                        "choice": update["intent"],
                        "probabilities": update["intent_probabilities"],
                    }
                elif name == "면접관 고르기" and update and "interviewer_choice" in update:
                    decision = {
                        "choice": update["interviewer_choice"],
                        "probabilities": update["interviewer_probabilities"],
                    }

    rounds = final_state.get("round_results", [])
    return final_state, {
        "입력": latest_user_text(inputs),
        "choice": decision.get("choice"),
        "probabilities": decision.get("probabilities"),
        "지난 노드": visited,
        "새 메시지": new_messages,
        "State의 면접관": final_state.get("interviewer"),
        "State의 완료 라운드": len(rounds),
        "State의 대기 라운드": len(rounds) + 1 if final_state.get("current_question") else None,
        "State의 라운드별 점수": [
            {"라운드": result["round_no"], "점수": result["score"]} for result in rounds
        ],
        "State의 최종 리포트": final_state.get("final_report"),
    }


def save_compiled_diagram(graph) -> Path:
    path = HERE / "outputs" / "3단계_컴파일_그래프.md"
    mermaid = graph.get_graph().draw_mermaid()
    path.write_text(
        "# 3단계 컴파일 그래프\n\n"
        "`interview_graph.py`에서 컴파일한 StateGraph가 내보낸 Mermaid 그림입니다.\n\n"
        f"```mermaid\n{mermaid.rstrip()}\n```\n",
        encoding="utf-8",
    )
    return path


def run_demo(graph) -> None:
    company = "네이버"
    job_role = "검색 백엔드 개발자"
    session, result = trace_turn(
        graph, new_session_input(company, job_role, "압박 면접으로 할래")
    )
    print(json.dumps({"회사": company, "직무": job_role, "새 세션": result}, ensure_ascii=False), flush=True)
    if not session.get("interviewer"):
        raise ChoiceRequestError("예시 입력에서 면접관을 확정하지 못했어요.")

    while session.get("current_question") or interview_complete(session):
        if session.get("current_question"):
            print(f"질문: {session['current_question']}", flush=True)
        try:
            text = input("면접 채팅을 입력하세요 (빈 줄은 종료): ")
        except EOFError:
            break
        if not text.strip():
            break
        session, result = trace_turn(graph, chat_input(session, text))
        print(json.dumps(result, ensure_ascii=False), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagram-only", action="store_true", help="모델 호출 없이 컴파일 구조도만 저장")
    args = parser.parse_args()
    graph = build_graph()
    print(f"컴파일 구조도: {save_compiled_diagram(graph)}")
    if not args.diagram_only:
        try:
            run_demo(graph)
        except ChoiceRequestError as error:
            print(f"실행 오류: {error}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
