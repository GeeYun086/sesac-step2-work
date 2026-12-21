"""두 MCP 서버를 연결해 연습 서버의 채널과 메시지를 읽습니다."""

import asyncio
import json
import sys
from pathlib import Path

from dotenv import get_key
from fastmcp import ClientGroup

PROJECT_DIR = Path(__file__).resolve().parents[1]
GUILD_ID = "1584464372401709139"
STUDY_CHANNEL_ID = "1584464460318375976"


def load_token():
    folders = list(PROJECT_DIR.parents)
    roots = [folder for folder in folders if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()]
    if not roots:
        roots = [folder for folder in folders if (folder / ".env").is_file()]
    token = get_key(roots[0] / ".env", "DISCORD_TOKEN") if roots else None
    if not token:
        raise RuntimeError("루트 .env의 DISCORD_TOKEN 설정이 필요합니다.")
    return token


def content_text(result):
    return "\n".join(block.text for block in result.content if hasattr(block, "text"))


async def main():
    config = json.loads((PROJECT_DIR / "mcp.json").read_text(encoding="utf-8"))
    config["mcpServers"]["assistant"]["cwd"] = str(PROJECT_DIR)
    config["mcpServers"]["discord"]["cwd"] = str(PROJECT_DIR)
    config["mcpServers"]["discord"]["env"] = {"DISCORD_TOKEN": load_token()}

    async with ClientGroup.from_config(config) as group:
        tools = await group.list_tools()
        names = [tool.name for tool in tools]
        print("[도구 목록]", flush=True)
        for tool in tools:
            annotations = tool.annotations
            read_only = annotations.read_only_hint if annotations else None
            destructive = annotations.destructive_hint if annotations else None
            print(f"{tool.name}\t{read_only}\t{destructive}", flush=True)
        assert any(name.startswith("assistant_") for name in names)
        assert any(name.startswith("discord_") for name in names)
        assert all(name.startswith(("assistant_", "discord_")) for name in names)
        print(f"\n서버 접두사 확인: 통과 ({len(names)}개)", flush=True)
        if "--tools-only" in sys.argv:
            return

        print("\n[텍스트 채널 이름과 ID]", flush=True)
        info = await group.call_tool("discord_discord_get_server_info", {"guildId": GUILD_ID})
        channels = json.loads(content_text(info))["channels"]["details"]["text"]
        for channel in channels:
            print(f"{channel['name']}: {channel['id']}", flush=True)
        assert any(channel["name"] == "공부" and channel["id"] == STUDY_CHANNEL_ID for channel in channels)

        print("\n[공부 채널 최근 메시지 10개]", flush=True)
        messages = await group.call_tool("discord_discord_read_messages", {"channelId": STUDY_CHANNEL_ID, "limit": 10})
        data = json.loads(content_text(messages))
        assert data["channelId"] == STUDY_CHANNEL_ID
        print(f"메시지 수: {data['messageCount']}", flush=True)
        for message in data["messages"]:
            print(message["content"], flush=True)


if __name__ == "__main__":
    asyncio.run(main())
