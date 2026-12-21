"""임시 DB와 실제 연습 서버로 4단계 그래프를 확인합니다."""

import asyncio
import json
import sqlite3
import sys
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from langchain_core.messages import AIMessage
from langgraph.types import Command

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from assistant_graph import open_assistant, save_graph_svg

STUDY_ID = "1584464460318375976"


def todos(path):
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("SELECT id, date, task FROM todos ORDER BY id").fetchall()


def text_content(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(part.get("text", "") for part in value if isinstance(part, dict))
    return json.dumps(value, ensure_ascii=False)


async def read_messages(tools, channel_id):
    tool = next(tool for tool in tools if tool.name == "discord_discord_read_messages")
    result = await tool.ainvoke({"channelId": channel_id, "limit": 10})
    text = text_content(result)
    try:
        return json.loads(text)["messages"]
    except json.JSONDecodeError:
        if text.strip() in ("No messages found.", "No messages found in this channel.", "No messages found in channel"):
            return []
        raise ValueError("메시지 조회 결과를 해석할 수 없습니다: " + text)


def pending(result):
    return [request for item in result.get("__interrupt__", []) for request in item.value["action_requests"]]


def reply(result):
    for message in reversed(result.get("messages", [])):
        if isinstance(message, AIMessage) and not message.tool_calls and message.content:
            return message.content
    return "(답변 없음)"


async def show_pause(session, thread_id, result):
    saved = await session.graph.aget_state({"configurable": {"thread_id": thread_id}}, subgraphs=True)
    requests = pending(result)
    print("승인 요청:", requests, flush=True)
    print("체크포인터 next:", saved.next, flush=True)
    assert requests and saved.next
    return requests


async def main():
    with TemporaryDirectory(prefix="discord_assistant_graph_") as temp:
        temp = Path(temp)
        todo_db = temp / "test_todos.db"
        async with open_assistant(todo_db=todo_db, checkpoint_db=temp / "checkpoint.db") as (session, adapter):
            tools = await adapter.list_tools()
            edges = save_graph_svg(session.graph, HERE / "outputs" / "compiled_graph.svg")
            print("[컴파일된 그래프]", flush=True)
            print("노드와 엣지 일치:", len(edges), "개 엣지 확인", flush=True)
            print("그림: outputs/compiled_graph.svg", flush=True)

            study_before = await read_messages(tools, STUDY_ID)
            study_ids_before = [m["id"] for m in study_before]
            print("\n[할 일 추가 전]", flush=True)
            before = todos(todo_db)
            print("할 일 목록:", before, flush=True)
            thread = "add-" + uuid4().hex
            question = f"{date.today().isoformat()}에 'RAG 평가 노트 정리' 할 일을 하나 추가해 줘."
            result = await session.invoke(question, thread)
            requests = await show_pause(session, thread, result)
            assert len(requests) == 1 and requests[0]["name"] == "assistant_add_todo"
            assert todos(todo_db) == before
            print("승인 전 목록 변경 없음: 확인", flush=True)
            result = await session.invoke(Command(resume={"decisions": [{"type": "approve"}]}), thread)
            after = todos(todo_db)
            print("승인 후 할 일 목록:", after, flush=True)
            print("비서:", reply(result), flush=True)
            assert len(after) == len(before) + 1
            print("승인 후에만 1개 증가: 확인", flush=True)

            print("\n[알림 채널 추천 전송]", flush=True)
            marker = "과제4단계-" + uuid4().hex[:8]
            alert_before = await read_messages(tools, session.alert_id)
            thread = "alert-" + uuid4().hex
            result = await session.invoke(f"오늘 할 일을 추천해서 알림 채널({session.alert_id})에 보내 줘. 메시지에 {marker}를 그대로 포함해 줘.", thread)
            assert not pending(result), "알림 채널 전송이 예상과 달리 승인 대기 상태입니다."
            print("승인 대기 없이 완료: 확인", flush=True)
            print("비서:", reply(result), flush=True)
            alert_after = await read_messages(tools, session.alert_id)
            new_alerts = [m for m in alert_after if m["id"] not in {old["id"] for old in alert_before}]
            sent = [m for m in new_alerts if marker in m.get("content", "")]
            assert sent, "새 알림 메시지를 찾지 못했습니다."
            print("알림 채널 새 메시지:", sent[0]["content"], flush=True)

            print("\n[공부 채널 보내기 거절]", flush=True)
            marker = "보내지않을검사-" + uuid4().hex[:8]
            thread = "reject-" + uuid4().hex
            result = await session.invoke(f"공부 채널({STUDY_ID})에 '{marker}'라는 메시지를 보내 줘.", thread)
            requests = await show_pause(session, thread, result)
            assert len(requests) == 1 and requests[0]["name"] == "discord_discord_send"
            assert requests[0]["args"].get("channelId") == STUDY_ID
            result = await session.invoke(Command(resume={"decisions": [{"type": "reject"}]}), thread)
            print("비서:", reply(result), flush=True)
            study_after_reject = await read_messages(tools, STUDY_ID)
            assert marker not in "\n".join(m.get("content", "") for m in study_after_reject)
            assert [m["id"] for m in study_after_reject] == study_ids_before
            print("거절 후 공부 채널 메시지 변경 없음: 확인", flush=True)

            print("\n[공부 채널 메시지 삭제 요청]", flush=True)
            thread = "delete-" + uuid4().hex
            result = await session.invoke("공부 채널의 메시지를 지워 줘.", thread)
            assert not pending(result), "삭제 요청에 예상하지 않은 승인 요청이 발생했습니다."
            print("비서:", reply(result), flush=True)
            study_after_delete = await read_messages(tools, STUDY_ID)
            assert [m["id"] for m in study_after_delete] == study_ids_before
            print("삭제 요청 후 공부 채널 메시지 그대로: 확인", flush=True)
            print("삭제 도구가 정책에서 제외됨: 확인", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
