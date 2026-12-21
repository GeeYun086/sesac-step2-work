"""임시 DB와 stdio 서버를 사용해 도구를 직접 확인합니다."""

import asyncio
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

SERVER = Path(__file__).resolve().parents[1] / "assistant_server.py"


async def main():
    with TemporaryDirectory(prefix="assistant_test_") as directory:
        env = {"ASSISTANT_TODO_DB": str(Path(directory) / "test_todos.db"), "PYTHONIOENCODING": "utf-8"}
        if os.environ.get("DATA_GO_KR_KEY"):
            env["DATA_GO_KR_KEY"] = os.environ["DATA_GO_KR_KEY"]
        transport = StdioTransport(command=sys.executable, args=[str(SERVER)], env=env)
        async with Client(transport) as client:
            tools = await client.list_tools()
            expected = {"add_todo": False, "list_todos": True, "update_todo": False, "delete_todo": False, "find_public_holidays": True, "days_until": True}
            print("[도구 목록과 읽기 전용 표시]")
            assert {tool.name for tool in tools} == set(expected)
            for tool in tools:
                actual = tool.annotations.read_only_hint
                print(f"{tool.name}: readOnlyHint={actual}")
                assert actual == expected[tool.name]

            async def call(label, name, arguments):
                result = await client.call_tool(name, arguments)
                value = result.data if result.data is not None else result.content[0].text
                print(f"\n[{label}]\n{value}")
                return value

            assert "1번 할 일로" in await call("할 일 추가", "add_todo", {"date": "2027-01-10", "task": "RAG 노트 정리"})
            assert "1번 2027-01-10 RAG 노트 정리" in await call("할 일 조회", "list_todos", {})
            assert "바꿨습니다" in await call("할 일 수정", "update_todo", {"todo_id": 1, "date": "2027-01-11", "task": "RAG 평가 정리"})
            assert "1번 2027-01-11 RAG 평가 정리" in await call("수정 후 조회", "list_todos", {})
            assert "지웠습니다" in await call("할 일 삭제", "delete_todo", {"todo_id": 1})
            assert "등록된 할 일이 없습니다" in await call("삭제 후 조회", "list_todos", {})
            await call("남은 날 계산", "days_until", {"target_date": "2027-01-01"})
            await call("공휴일 조회", "find_public_holidays", {"year": 2026, "month": 12})


if __name__ == "__main__":
    asyncio.run(main())
