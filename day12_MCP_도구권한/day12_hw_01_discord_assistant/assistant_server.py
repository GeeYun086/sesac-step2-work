"""할 일과 공휴일을 다루는 stdio MCP 서버."""

import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import requests
from dotenv import get_key
from fastmcp import FastMCP
from mcp.types import ToolAnnotations

DB_PATH = Path(os.environ.get("ASSISTANT_TODO_DB", Path(__file__).resolve().parent / "todos.db"))
HOLIDAY_URL = "https://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService/getRestDeInfo"
mcp = FastMCP("assistant")


@contextmanager
def db_connection():
    conn = sqlite3.connect(DB_PATH)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db():
    with db_connection() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS todos (id INTEGER PRIMARY KEY, date TEXT, task TEXT)")


def holiday_api_key():
    key = os.environ.get("DATA_GO_KR_KEY")
    if key:
        return key
    folders = list(Path(__file__).resolve().parents)
    roots = [folder for folder in folders if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()]
    if not roots:
        roots = [folder for folder in folders if (folder / ".env").is_file()]
    return get_key(roots[0] / ".env", "DATA_GO_KR_KEY") if roots else None


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False))
def add_todo(date: str, task: str) -> str:
    """날짜(YYYY-MM-DD)에 할 일을 등록하고 번호를 알려줍니다."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        return "날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식이 필요합니다."
    with db_connection() as conn:
        cursor = conn.execute("INSERT INTO todos (date, task) VALUES (?, ?)", (date, task))
        return f"{cursor.lastrowid}번 할 일로 {date}에 '{task}'를 등록했습니다."


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def list_todos(date: str = "") -> str:
    """날짜를 주면 해당 날짜의 할 일, 비우면 전체 할 일을 번호와 함께 조회합니다."""
    with db_connection() as conn:
        if date:
            rows = conn.execute("SELECT id, date, task FROM todos WHERE date = ? ORDER BY id", (date,)).fetchall()
        else:
            rows = conn.execute("SELECT id, date, task FROM todos ORDER BY date, id").fetchall()
    return "\n".join(f"{number}번 {day} {task}" for number, day, task in rows) if rows else "등록된 할 일이 없습니다."


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True))
def update_todo(todo_id: int, date: str = "", task: str = "") -> str:
    """번호로 할 일을 찾아 날짜나 내용을 바꿉니다. 빈 항목은 유지합니다."""
    if date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        return "날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식이 필요합니다."
    with db_connection() as conn:
        row = conn.execute("SELECT date, task FROM todos WHERE id = ?", (todo_id,)).fetchone()
        if row is None:
            return f"{todo_id}번 할 일이 없습니다. list_todos 로 번호 확인이 필요합니다."
        new_date, new_task = date or row[0], task or row[1]
        conn.execute("UPDATE todos SET date = ?, task = ? WHERE id = ?", (new_date, new_task, todo_id))
    return f"{todo_id}번 할 일을 {new_date} '{new_task}'로 바꿨습니다."


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True))
def delete_todo(todo_id: int) -> str:
    """번호로 할 일을 삭제합니다."""
    with db_connection() as conn:
        deleted = conn.execute("DELETE FROM todos WHERE id = ?", (todo_id,)).rowcount
    return f"{todo_id}번 할 일을 지웠습니다." if deleted else f"{todo_id}번 할 일이 없습니다. list_todos 로 번호 확인이 필요합니다."


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def find_public_holidays(year: int, month: int) -> str:
    """특일 정보 API에서 해당 연도와 월의 공휴일 날짜와 이름을 조회합니다."""
    if not 1 <= month <= 12:
        return "월은 1 이상 12 이하 정수입니다."
    key = holiday_api_key()
    if not key:
        return "특일 정보를 받지 못했습니다. DATA_GO_KR_KEY 설정이 필요합니다."
    try:
        response = requests.get(HOLIDAY_URL, params={"solYear": year, "solMonth": f"{month:02d}", "ServiceKey": key, "_type": "json", "numOfRows": 50}, timeout=10)
        response.raise_for_status()
        payload = response.json()["response"]
        if payload.get("header", {}).get("resultCode") not in (None, "00", "0000"):
            return "특일 정보를 받지 못했습니다. API 인증 및 서비스 신청 상태를 확인해 주세요."
        items = payload["body"]["items"] or {"item": []}
        found = items["item"]
        found = found if isinstance(found, list) else [found]
        lines = []
        for item in found:
            day = str(item["locdate"])
            lines.append(f"{day[:4]}-{day[4:6]}-{day[6:]} {item['dateName']}")
        return "\n".join(lines) if lines else f"{year}년 {month}월에는 공휴일이 없습니다."
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return "특일 정보를 받지 못했습니다. 네트워크와 API 인증 상태를 확인해 주세요."


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def days_until(target_date: str) -> str:
    """오늘부터 목표 날짜(YYYY-MM-DD)까지 남은 날을 계산합니다."""
    text = target_date.strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return "날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식이 필요합니다."
    try:
        target = date.fromisoformat(text)
    except ValueError:
        return f"{text}은 존재하지 않는 날짜입니다. 날짜 확인이 필요합니다."
    left = (target - date.today()).days
    return f"{text}은 이미 지난 날짜입니다." if left < 0 else f"오늘부터 {text}까지 {left}일 남았습니다."


if __name__ == "__main__":
    init_db()
    mcp.run(transport="stdio")
