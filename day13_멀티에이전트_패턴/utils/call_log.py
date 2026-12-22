"""노트북이 가져와 씁니다. 이 파일은 고치지 않습니다.

13일차 실행 기록 출력 함수 show_calls 입니다. 노트북은 from utils.call_log import show_calls 꼴로 가져옵니다.
"""


def show_calls(messages):
    """실행 기록에서 스페셜리스트를 부른 줄, 받은 답, 최종 답을 출력합니다."""
    for message in messages:
        if message.type == "ai" and message.tool_calls:  # 수퍼바이저가 도구를 부른 메시지입니다
            for call in message.tool_calls:
                request = call["args"].get("request", call["args"])  # 에이전트 도구는 요청 문장, 보통 도구는 인자 딕셔너리입니다
                print(f"[부름] {call['name']} | 요청: {request}")
        elif message.type == "tool":  # 도구가 돌려준 글입니다. 에이전트 도구면 스페셜리스트의 마지막 답입니다
            print(f"[받은 답] {message.name} | {message.content}")
        elif message.type == "ai":  # 도구 요청이 없는 ai 메시지는 수퍼바이저의 최종 답입니다
            print(f"[최종 답] {message.content}")
