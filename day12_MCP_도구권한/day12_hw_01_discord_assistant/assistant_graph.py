"""할 일과 디스코드 요청을 분류하고 승인 정책을 적용하는 그래프."""

import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, TypedDict
from xml.sax.saxutils import escape

from dotenv import get_key
from fastmcp import ClientGroup
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.mcp import MCPAdapter
from langchain_core.messages import HumanMessage
from langchain_typesafe import Choice, TypeSafeClassifier
from langchain_upstage import ChatUpstage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command

from tool_policy import make_interrupt_on, select_tools, validate_resume_channel

HERE = Path(__file__).resolve().parent
GUILD_ID = "1584464372401709139"
ROUTES = {"할 일·일정": "schedule", "디스코드": "discord", "일반 대화": "chat"}
QUESTIONS = {"유형": Choice(instructions="사용자 요청을 내용과 목적에 따라 가장 알맞은 한 유형으로 분류하세요.", criteria={
    "할 일·일정": "할 일 등록, 조회, 수정, 삭제, 공휴일 조회, 오늘 할 일 추천. 추천한 할 일을 디스코드 채널에 보내 달라는 복합 요청도 포함.",
    "디스코드": "채널 메시지 조회, 요약, 반응 추가, 메시지 전송처럼 디스코드 채널 작업이 중심인 요청.",
    "일반 대화": "할 일이나 디스코드 도구를 사용할 필요가 없는 인사와 질문.",
})}
SCHEDULE_TOOLS = {"assistant_add_todo", "assistant_list_todos", "assistant_update_todo", "assistant_delete_todo", "assistant_find_public_holidays", "assistant_days_until", "discord_discord_get_server_info", "discord_discord_send"}
DISCORD_TOOLS = {"discord_discord_get_server_info", "discord_discord_read_messages", "discord_discord_add_reaction", "discord_discord_send"}


class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    route: str
    route_probabilities: dict[str, float]
    alert_channel_id: str


def settings():
    folders = [HERE, *HERE.parents]
    roots = [p for p in folders if (p / ".env").is_file() and (p / "pyproject.toml").is_file()]
    if not roots:
        raise RuntimeError("저장소 최상위 .env를 찾지 못했습니다.")
    names = ("TIMELY_API_KEY", "UPSTAGE_API_KEY", "DISCORD_TOKEN", "DISCORD_ALERT_CHANNEL_ID")
    values = {name: os.environ.get(name) or get_key(roots[0] / ".env", name) for name in names}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise RuntimeError("설정이 필요합니다: " + ", ".join(missing))
    return values


def build_graph(tools, checkpointer, alert_id, timely_key, upstage_key):
    allowed = select_tools(tools)
    jev = TypeSafeClassifier(model="jev", api_key=timely_key, base_url="https://api.timelyrouter.ai")
    llm = ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1", api_key=upstage_key, temperature=0)

    def agent_for(names, prompt):
        selected = [tool for tool in allowed if tool.name in names]
        chosen = {tool.name for tool in selected}
        interrupt_on = {name: value for name, value in make_interrupt_on(alert_id).items() if name in chosen}
        middleware = [HumanInTheLoopMiddleware(interrupt_on=interrupt_on)] if interrupt_on else []
        return create_agent(llm, tools=selected, middleware=middleware, system_prompt=prompt)

    common = f"오늘 날짜는 {date.today().isoformat()}입니다. 연습 서버 ID는 {GUILD_ID}, 알림 채널 ID는 {alert_id}입니다. 한국어로 정확하게 답하세요."
    schedule_agent = agent_for(SCHEDULE_TOOLS, common + " 할 일과 공휴일을 관리하세요. 사용자가 추천을 전송해 달라고 하면 도구로 조회한 할 일을 추천하고 요청한 채널에 실제로 보내세요. 도구 실행이 거절되면 실행하지 않았다고 알려 주세요.")
    discord_agent = agent_for(DISCORD_TOOLS, common + " 채널 이름을 알면 서버 정보에서 ID를 확인하세요. 메시지를 요약하면 읽은 메시지에 👀 반응을 추가하세요. 삭제나 관리 도구는 제공되지 않으므로 불가능하다고 답하고 다른 도구로 우회하지 마세요. 전송이 거절되면 전송하지 않았다고 답하세요.")
    chat_agent = agent_for(set(), common + " 일반 대화에 답하세요.")

    async def classify(state):
        humans = [str(m.content) for m in state["messages"] if isinstance(m, HumanMessage)]
        previous = "\n".join(humans[-4:-1]) or "없음"
        text = f"앞선 사용자 요청: {previous}\n이번 요청: {humans[-1]}"
        result = await asyncio.to_thread(jev.invoke, {"state": text, "questions": QUESTIONS})
        answer = result.choices["유형"]
        if answer.choice not in ROUTES:
            raise ValueError("분류 결과가 선택지에 없습니다.")
        return {"route": answer.choice, "route_probabilities": answer.probabilities}

    def agent_node(agent):
        async def run(state):
            result = await agent.ainvoke({"messages": state["messages"]})
            return {"messages": result["messages"][len(state["messages"]):]}
        return run

    builder = StateGraph(State)
    builder.add_node("classify", classify)
    builder.add_node("schedule", agent_node(schedule_agent))
    builder.add_node("discord", agent_node(discord_agent))
    builder.add_node("chat", agent_node(chat_agent))
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", lambda state: state["route"], ROUTES)
    for name in ("schedule", "discord", "chat"):
        builder.add_edge(name, END)
    return builder.compile(checkpointer=checkpointer)


class AssistantSession:
    def __init__(self, graph, alert_id):
        self.graph = graph
        self.alert_id = alert_id

    async def invoke(self, value, thread_id):
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
        saved = await self.graph.aget_state(config)
        if saved.values:
            validate_resume_channel(saved.values.get("alert_channel_id"), self.alert_id)
        if isinstance(value, Command):
            if not saved.values:
                raise ValueError("재개할 체크포인트가 없습니다.")
            data = value
        else:
            if saved.next:
                raise ValueError("승인 대기 중인 요청을 먼저 처리해야 합니다.")
            data = {"messages": [HumanMessage(content=value)], "alert_channel_id": self.alert_id}
        return await self.graph.ainvoke(data, config=config)


@asynccontextmanager
async def open_assistant(todo_db=None, checkpoint_db=None):
    values = settings()
    config = json.loads((HERE / "mcp.json").read_text(encoding="utf-8"))
    config["mcpServers"]["assistant"] = {"command": sys.executable, "args": [str(HERE / "assistant_server.py")], "cwd": str(HERE)}
    if todo_db:
        config["mcpServers"]["assistant"]["env"] = {"ASSISTANT_TODO_DB": str(todo_db)}
    config["mcpServers"]["discord"]["cwd"] = str(HERE)
    config["mcpServers"]["discord"]["env"] = {"DISCORD_TOKEN": values["DISCORD_TOKEN"]}
    async with AsyncExitStack() as stack:
        checkpointer = await stack.enter_async_context(AsyncSqliteSaver.from_conn_string(str(checkpoint_db or HERE / "checkpoint.db")))
        adapter = await stack.enter_async_context(MCPAdapter(ClientGroup.from_config(config)))
        tools = await adapter.list_tools()
        graph = build_graph(tools, checkpointer, values["DISCORD_ALERT_CHANNEL_ID"], values["TIMELY_API_KEY"], values["UPSTAGE_API_KEY"])
        yield AssistantSession(graph, values["DISCORD_ALERT_CHANNEL_ID"]), adapter


def save_graph_svg(graph, path):
    """컴파일된 그래프의 실제 노드와 엣지를 읽어 SVG로 그립니다."""
    diagram = graph.get_graph()
    labels = {"__start__": "START", "classify": "분류", "schedule": "할 일·일정", "discord": "디스코드", "chat": "일반 대화", "__end__": "END"}
    positions = {"__start__": (450, 60), "classify": (450, 150), "schedule": (170, 275), "discord": (450, 275), "chat": (730, 275), "__end__": (450, 420)}
    expected = {("__start__", "classify"), ("classify", "schedule"), ("classify", "discord"), ("classify", "chat"), ("schedule", "__end__"), ("discord", "__end__"), ("chat", "__end__")}
    edges = {(edge.source, edge.target) for edge in diagram.edges}
    if set(diagram.nodes) != set(labels) or edges != expected:
        raise ValueError("컴파일된 그래프가 선택한 노드와 엣지에 맞지 않습니다.")
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="480" viewBox="0 0 900 480">', '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 0L10 5L0 10z" fill="#7185a0"/></marker></defs>', '<rect width="900" height="480" fill="#f6f8fc"/>']
    for edge in diagram.edges:
        x1, y1 = positions[edge.source]; x2, y2 = positions[edge.target]
        parts.append(f'<path d="M{x1} {y1+25} L{x2} {y2-25}" fill="none" stroke="#7185a0" stroke-width="2" marker-end="url(#a)"/>')
    for name, (x, y) in positions.items():
        parts.append(f'<rect x="{x-100}" y="{y-25}" width="200" height="50" rx="14" fill="#ffffff" stroke="#7185a0" stroke-width="2"/><text x="{x}" y="{y+7}" text-anchor="middle" font-family="Malgun Gothic, sans-serif" font-size="19" fill="#20324d">{escape(labels[name])}</text>')
    parts.append('</svg>')
    Path(path).write_text("\n".join(parts), encoding="utf-8")
    return edges
