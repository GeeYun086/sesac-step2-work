"""일정과 공부 도우미 에이전트의 Streamlit 대화 화면."""

import re

import streamlit as st

from agent import run_agent


YOUTUBE_URL_PATTERN = re.compile(r"https://www\.youtube\.com/watch\?v=[A-Za-z0-9_-]+")


def _message_text(message) -> str:
    """LangChain 메시지 내용을 화면에 쓸 문자열로 바꾼다."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item["text"] for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    return str(content)


def make_reply(question: str, agent_messages: list) -> dict:
    """질문과 전체 에이전트 기록을 넘겨 답, 도구 실행, 영상을 모은다."""
    result = run_agent(agent_messages + [{"role": "user", "content": question}])
    messages = result["messages"]
    new_messages = messages[len(agent_messages):]

    tool_calls = {}
    tool_runs = []
    for message in new_messages:
        for call in getattr(message, "tool_calls", []):
            run = {
                "name": call["name"],
                "args": call["args"],
                "result": "",
            }
            tool_calls[call.get("id")] = run
            tool_runs.append(run)
        if getattr(message, "type", "") == "tool":
            run = tool_calls.get(getattr(message, "tool_call_id", None))
            if run is not None:
                run["result"] = _message_text(message)

    answer = ""
    for message in reversed(new_messages):
        if getattr(message, "type", "") == "ai" and not getattr(message, "tool_calls", []):
            answer = _message_text(message)
            break

    observed_video_urls = set()
    for run in tool_runs:
        if run["name"] == "search_youtube_videos":
            observed_video_urls.update(YOUTUBE_URL_PATTERN.findall(run["result"]))
    answer_video_urls = set(YOUTUBE_URL_PATTERN.findall(answer))
    video_urls = sorted(observed_video_urls & answer_video_urls)

    return {
        "messages": messages,
        "answer": answer,
        "tools": tool_runs,
        "videos": video_urls,
    }


def _render_assistant_message(message: dict) -> None:
    """답 말풍선, 확인된 영상, 도구 기록을 표시한다."""
    st.markdown(message["content"])
    for video_url in message.get("videos", []):
        st.video(video_url)
    tool_runs = message.get("tools", [])
    if tool_runs:
        with st.expander("사용한 도구 보기"):
            for index, run in enumerate(tool_runs, start=1):
                st.markdown(f"**{index}. {run['name']}**")
                st.markdown("인자")
                st.json(run["args"])
                st.markdown("결과")
                st.code(run["result"], language=None)


st.set_page_config(page_title="내 일정과 공부 도우미", page_icon=":material/event:")
st.title("내 일정과 공부 도우미")
st.caption("공휴일, 할 일, 공부할 영상을 물어보세요.")

if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.chat_message("assistant"):
    st.markdown("공휴일, 할 일, 공부할 영상을 물으면 도구를 사용해 답합니다.")

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            _render_assistant_message(message)
        else:
            st.markdown(message["content"])

question = st.chat_input("예: 이번 달 공휴일에 볼 면접 준비 영상 하나 찾아 줘")
if question:
    st.session_state.chat_history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):
            reply = make_reply(question, st.session_state.agent_messages)
        st.session_state.agent_messages = reply["messages"]
        assistant_message = {
            "role": "assistant",
            "content": reply["answer"],
            "videos": reply["videos"],
            "tools": reply["tools"],
        }
        st.session_state.chat_history.append(assistant_message)
        _render_assistant_message(assistant_message)
