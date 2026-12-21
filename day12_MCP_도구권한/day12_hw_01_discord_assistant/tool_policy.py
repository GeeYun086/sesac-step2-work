"""README 3단계 권한 정책을 도구 목록과 승인 설정으로 변환합니다."""

from collections import Counter

POLICY = [
    ("assistant_list_todos", "바로 실행"),
    ("assistant_find_public_holidays", "바로 실행"),
    ("assistant_days_until", "바로 실행"),
    ("assistant_add_todo", "승인 후 실행"),
    ("assistant_update_todo", "승인 후 실행"),
    ("assistant_delete_todo", "승인 후 실행"),
    ("discord_discord_get_server_info", "바로 실행"),
    ("discord_discord_read_messages", "바로 실행"),
    ("discord_discord_add_reaction", "바로 실행"),
    ("discord_discord_send", "바로 실행"),
    ("discord_discord_delete_message", "금지"),
    ("discord_discord_delete_channel", "금지"),
    ("discord_discord_set_channel_permissions", "금지"),
    ("discord_discord_send_dm", "금지"),
]
SEND_TOOL = "discord_discord_send"
VALID_POLICIES = {"바로 실행", "승인 후 실행", "금지"}


def validate_policy(tools, policy=POLICY):
    """정책과 실제 도구 이름에 중복·누락·잘못된 정책이 없는지 확인합니다."""
    counts = Counter(tool.name for tool in tools)
    duplicates = [name for name, count in counts.items() if count > 1]
    entries = Counter(name for name, _ in policy)
    duplicates.extend(name for name, count in entries.items() if count > 1)
    if duplicates:
        raise ValueError("중복된 도구 이름 또는 정책 항목: " + ", ".join(sorted(set(duplicates))))
    invalid = [(name, value) for name, value in policy if value not in VALID_POLICIES]
    if invalid:
        raise ValueError("알 수 없는 정책: " + ", ".join(name for name, _ in invalid))
    required = {name for name, value in policy if value != "금지"}
    missing = required - counts.keys()
    if missing:
        raise ValueError("허용 도구가 실제 목록에 없습니다: " + ", ".join(sorted(missing)))


def select_tools(tools, policy=POLICY):
    """허용 정책에 있는 도구만 기존 도구 객체 그대로 반환합니다."""
    validate_policy(tools, policy)
    allowed = {name for name, value in policy if value in {"바로 실행", "승인 후 실행"}}
    return [tool for tool in tools if tool.name in allowed]


def validate_resume_channel(saved_id, current_id):
    """재개 시 저장된 알림 채널과 현재 설정이 같은지 확인합니다."""
    if not isinstance(saved_id, str) or not saved_id.strip() or saved_id != current_id:
        raise ValueError("저장된 알림 채널 ID가 없거나 현재 설정과 다릅니다.")
    return saved_id


def make_interrupt_on(alert_channel_id, policy=POLICY):
    """승인 목록과 알림 채널 외 전송에 대한 조건을 만듭니다."""
    fixed_id = alert_channel_id if isinstance(alert_channel_id, str) and alert_channel_id.strip() else None

    def needs_send_approval(request):
        channel_id = request.tool_call.get("args", {}).get("channelId")
        return not (fixed_id is not None and isinstance(channel_id, str) and channel_id == fixed_id)

    interrupts = {name: {"allowed_decisions": ["approve", "reject"]} for name, value in policy if value == "승인 후 실행"}
    if (SEND_TOOL, "바로 실행") not in policy:
        raise ValueError("메시지 전송의 조건부 정책이 없습니다.")
    interrupts[SEND_TOOL] = {"allowed_decisions": ["approve", "reject"], "when": needs_send_approval}
    return interrupts
