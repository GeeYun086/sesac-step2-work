"""실제 MCP 목록과 가짜 전송을 이용해 정책과 중단을 확인합니다."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from fastmcp import ClientGroup
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
from tool_policy import POLICY, SEND_TOOL, make_interrupt_on, select_tools, validate_policy, validate_resume_channel
from test_discord_client_group import load_token

ALERT = "test-alert-channel"
OTHER = "test-study-channel"


def expect_error(label, function):
    try:
        function()
    except ValueError:
        print(f"{label}: 오류 확인", flush=True)
    else:
        raise AssertionError(f"{label}: 오류가 발생하지 않았습니다")


def graph_for(interrupt_on, calls):
    middleware = HumanInTheLoopMiddleware(interrupt_on=interrupt_on)

    def review(state: MessagesState, runtime: Runtime):
        return middleware.after_model(state, runtime) or {}

    def fake_send(state: MessagesState):
        handled = {message.tool_call_id for message in state["messages"] if isinstance(message, ToolMessage)}
        for message in reversed(state["messages"]):
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    if call["id"] not in handled:
                        calls.append(call["args"])
                break
        return {}

    builder = StateGraph(MessagesState)
    builder.add_node("review", review)
    builder.add_node("fake_send", fake_send)
    builder.add_edge(START, "review")
    builder.add_edge("review", "fake_send")
    builder.add_edge("fake_send", END)
    return builder.compile(checkpointer=InMemorySaver())


def exercise_send(label, channel_id, alert_id=ALERT, bad_name=False):
    calls = []
    interrupt_on = make_interrupt_on(alert_id)
    if bad_name:
        interrupt_on["discord_send"] = interrupt_on.pop(SEND_TOOL)
    graph = graph_for(interrupt_on, calls)
    args = {"message": "테스트 메시지"}
    if channel_id is not None:
        args["channelId"] = channel_id
    message = AIMessage(content="", tool_calls=[{"name": SEND_TOOL, "args": args, "id": "call-test"}])
    config = {"configurable": {"thread_id": "policy-test"}}
    result = graph.invoke({"messages": [message]}, config=config)
    paused = bool(result.get("__interrupt__"))
    print(f"{label}: {'승인 대기' if paused else '바로 실행'}, 가짜 전송 {len(calls)}회", flush=True)
    return graph, config, paused, calls


async def main():
    config = json.loads((PROJECT_DIR / "mcp.json").read_text(encoding="utf-8"))
    for server in config["mcpServers"].values():
        server["cwd"] = str(PROJECT_DIR)
    config["mcpServers"]["discord"]["env"] = {"DISCORD_TOKEN": load_token()}
    async with ClientGroup.from_config(config) as group:
        tools = await group.list_tools()
        selected = select_tools(tools)
        interrupts = make_interrupt_on(ALERT)
        names = {tool.name for tool in selected}
        print("[에이전트에 넘길 도구]", flush=True)
        for tool in selected:
            print(tool.name, flush=True)
        print("\n[승인 설정 도구]", flush=True)
        for name in interrupts:
            print(name + (" (알림 채널 외 승인)" if name == SEND_TOOL else " (항상 승인)"), flush=True)
        forbidden = {name for name, value in POLICY if value == "금지"}
        assert not names & forbidden
        assert all(name in {key for key, value in POLICY if value != "금지"} for name in names)
        print("\n금지 도구와 표에 없는 도구 제외: 통과", flush=True)

        print("\n[정책 검증]", flush=True)
        expect_error("허용 도구 누락", lambda: validate_policy([tool for tool in tools if tool.name != SEND_TOOL]))
        expect_error("실제 도구 이름 중복", lambda: validate_policy([*tools, tools[0]]))
        expect_error("정책 항목 중복", lambda: validate_policy(tools, [*POLICY, POLICY[0]]))
        expect_error("알 수 없는 정책", lambda: validate_policy(tools, [*POLICY, ("unknown", "잘못된 정책")]))
        assert validate_resume_channel(ALERT, ALERT) == ALERT
        expect_error("재개 시 채널 ID 불일치", lambda: validate_resume_channel(ALERT, OTHER))
        expect_error("재개 시 저장된 채널 ID 없음", lambda: validate_resume_channel(None, ALERT))

    print("\n[모델 없는 가짜 전송 및 승인 테스트]", flush=True)
    _, _, paused, calls = exercise_send("알림 채널", ALERT)
    assert not paused and len(calls) == 1
    graph, config, paused, calls = exercise_send("다른 채널", OTHER)
    assert paused and not calls
    graph.invoke(Command(resume={"decisions": [{"type": "reject"}]}), config=config)
    assert not calls
    print("다른 채널 전송 거절 후: 가짜 전송 0회", flush=True)
    _, _, paused, calls = exercise_send("채널 ID 없음", None)
    assert paused and not calls
    _, _, paused, calls = exercise_send("알림 채널 설정 없음", ALERT, alert_id=None)
    assert paused and not calls
    _, _, paused, calls = exercise_send("서버 접두사 누락 (잘못된 설정)", OTHER, bad_name=True)
    assert not paused and len(calls) == 1
    print("서버 접두사가 없으면 이름이 일치하지 않아 승인을 건너뜁니다.", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
