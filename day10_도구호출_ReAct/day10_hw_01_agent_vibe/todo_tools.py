"""할 일을 SQLite에 등록하고 조회하는 도구."""

import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, Field


DB_PATH = Path(__file__).resolve().parent / "todos.db"


class AddTodoInput(BaseModel):
    """등록할 할 일의 내용과 마감 날짜."""

    content: str = Field(description="할 일 내용")
    due_date: str = Field(description="마감 날짜(YYYY-MM-DD 형식)")


class ListTodosInput(BaseModel):
    """조회할 날짜. 생략하면 전체 할 일을 조회한다."""

    due_date: str | None = Field(
        default=None,
        description="조회할 날짜(YYYY-MM-DD 형식). 생략하면 전체 할 일을 조회",
    )


def _is_valid_date(value: str) -> bool:
    try:
        return len(value) == 10 and date.fromisoformat(value).isoformat() == value
    except (TypeError, ValueError):
        return False


def _create_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS todos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            due_date TEXT NOT NULL
        )
        """
    )


@tool(args_schema=AddTodoInput)
def add_todo(content: str, due_date: str) -> str:
    """할 일 하나를 내용과 마감 날짜로 등록합니다."""
    content = content.strip()
    if not content:
        return "할 일 내용을 비워 둘 수 없습니다. 내용을 입력해 주세요."
    if not _is_valid_date(due_date):
        return "날짜를 YYYY-MM-DD 형식의 올바른 날짜로 입력해 주세요."

    try:
        with closing(sqlite3.connect(DB_PATH)) as connection:
            with connection:
                _create_table(connection)
                cursor = connection.execute(
                    "INSERT INTO todos (content, due_date) VALUES (?, ?)",
                    (content, due_date),
                )
                todo_id = cursor.lastrowid
        return f"할 일을 등록했습니다. (번호: {todo_id}, 날짜: {due_date}, 내용: {content})"
    except sqlite3.Error:
        return "할 일을 저장하지 못했습니다. 데이터베이스를 확인해 주세요."


@tool(args_schema=ListTodosInput)
def list_todos(due_date: str | None = None) -> str:
    """저장된 할 일을 조회합니다. 날짜를 주면 해당 날짜만, 생략하면 전체를 보여 줍니다."""
    if due_date is not None and not _is_valid_date(due_date):
        return "날짜를 YYYY-MM-DD 형식의 올바른 날짜로 입력해 주세요."

    try:
        with closing(sqlite3.connect(DB_PATH)) as connection:
            with connection:
                _create_table(connection)
                if due_date is None:
                    rows = connection.execute(
                        "SELECT id, content, due_date FROM todos ORDER BY due_date, id"
                    ).fetchall()
                else:
                    rows = connection.execute(
                        "SELECT id, content, due_date FROM todos "
                        "WHERE due_date = ? ORDER BY id",
                        (due_date,),
                    ).fetchall()
    except sqlite3.Error:
        return "할 일을 조회하지 못했습니다. 데이터베이스를 확인해 주세요."

    if not rows:
        if due_date is None:
            return "등록된 할 일이 없습니다."
        return f"{due_date}에 등록된 할 일이 없습니다."

    lines = ["등록된 할 일:"]
    lines.extend(f"- {todo_date} | {content} (번호: {todo_id})" for todo_id, content, todo_date in rows)
    return "\n".join(lines)
