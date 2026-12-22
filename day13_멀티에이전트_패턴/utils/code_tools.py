"""13일차 노트북 03 제공 파일: 에이전트가 파이썬 코드를 써서 실행하게 하는 재료

- open_python(): 코드 실행 MCP 서버(12일차 실습 05 와 같은 mcp-python-interpreter)를 띄워 연결합니다. 코드는 outputs/ 폴더에서 실행됩니다.
- python_tool(session): 에이전트에 붙일 도구 run_python 을 만듭니다. 실행 전에 check_code 로 코드를 검사하고, 통과한 코드만 MCP 서버의 run_python_code 로 보냅니다.
- stop_repeat: 이미 실행한 코드를 모델이 또 요청하면 실행하지 않고 바로 답하게 하는 미들웨어입니다. solar-mini-4-5 는 결과를 받고도 같은 코드를 되풀이해 요청하는 일이 있고, 되풀이한 기록이 대화에 남으면 solar-pro-4 도 따라 하므로 기록에 남기지 않습니다.
- check_table(file, source, ...): 전처리 노드가 저장한 파일을 원본과 비교해 문제(지나치게 줄어든 행, 남은 중복, 늘어난 빈칸, 섞인 꼴)를 찾습니다.
- run_agent(agent, question, check): 에이전트를 실행하고, check 가 문제를 찾으면 알려 주고 다시 시킵니다.
- code_runs(messages, node): 에이전트가 실행한 코드와 출력을 목록으로 꺼냅니다.

check_code 는 위험해 보이는 코드를 거르는 검사일 뿐 격리가 아닙니다. 코드를 격리해 실행하는 방법(컨테이너)은 19일차에 다룹니다.
"""

import ast
import re
from pathlib import Path

import pandas as pd
from fastmcp.client.transports import StdioTransport
from langchain.agents.middleware import wrap_model_call
from langchain.mcp import MCPAdapter
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

WORK_DIR = Path("outputs")  # 코드를 실행하는 폴더. 원본의 사본과 전처리한 데이터가 여기에 있습니다
MAX_RUNS = 8  # 에이전트가 한 번 일하는 동안 코드를 실행하는 횟수의 상한
MAX_OUTPUT = 6000  # 모델에게 돌려주는 출력의 최대 글자 수

# 서버 설정: 12일차 실습 05 의 python 서버와 같고, 한국어 형태소 분석기 kiwipiepy 를 더했습니다
PYTHON_SERVER = {
    "command": "uvx",
    "args": ["--python", "3.12", "--from", "mcp-python-interpreter==1.2.3", "--with", "mcp==1.30.0", "--with", "fastmcp==3.4.16",
             "--with", "pandas==3.1.2", "--with", "kiwipiepy==0.26.0",
             "python", "-c", "import pandas, kiwipiepy, mcp_python_interpreter.main as server; server.main()", "--dir", "."],  # Windows 에서 멈추지 않게 pandas 와 kiwipiepy 를 서버보다 먼저 가져옵니다
    "env": {"PYTHONUTF8": "1"},  # Windows 에서도 한글 출력이 깨지지 않게 합니다
}
SERVER = {}  # open_python 이 받은 도구를 담아 둡니다
UNITS = {None: 1, "천": 1_000, "만": 10_000, "억": 100_000_000}  # 숫자 뒤에 붙는 단위
FAILED = ("실행하지 않았습니다", "--- Error")  # 실패한 실행 결과의 첫머리
STOPPED = []  # stop_repeat 이 요청을 막은 까닭을 차례로 담습니다

ALLOWED_IMPORTS = {"pandas", "ast", "numpy", "kiwipiepy", "re", "math", "statistics", "collections", "itertools", "datetime", "json", "unicodedata"}
BLOCKED_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "getattr", "os", "sys", "subprocess", "environ", "system", "popen", "builtins"}


async def open_python():
    """코드 실행 MCP 서버를 띄우고 도구 이름을 돌려줍니다. 다시 부르면 새 서버를 띄웁니다."""
    WORK_DIR.mkdir(exist_ok=True)
    transport = StdioTransport(**PYTHON_SERVER, cwd=str(WORK_DIR.resolve()),  # 서버의 작업 폴더: outputs/
                               log_file=Path("mcp_server.log").resolve())  # 서버가 표준 오류에 쓰는 기록을 모을 파일
    tools = await MCPAdapter(transport).list_tools()
    SERVER["run"] = next(item for item in tools if item.name == "run_python_code")  # 코드 실행 도구만 씁니다
    return [item.name for item in tools]


def check_code(code):
    """실행하면 안 되는 코드이면 까닭을, 괜찮으면 빈 글을 돌려줍니다."""
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return f"문법 오류: {error}"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):  # 데이터 분석에 쓰는 모듈만 가져올 수 있습니다
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [alias.name for alias in node.names]
            for name in names:
                if name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"{name} 모듈은 쓸 수 없습니다. 쓸 수 있는 모듈: {', '.join(sorted(ALLOWED_IMPORTS))}"
        name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""
        if name in BLOCKED_NAMES or (name.startswith("__") and name not in ("__name__", "__version__")):
            return f"{name} 은 쓸 수 없습니다. 파일은 pandas 의 read_csv 와 to_csv 로 읽고 씁니다."
        if isinstance(node, ast.Constant) and isinstance(node.value, str):  # 작업 폴더 밖을 가리키는 경로
            text = node.value
            if ".env" in text or "../" in text or "..\\" in text or (len(text) > 1 and text[0] in "/~") or text[1:3] == ":\\":
                return "작업 폴더 밖의 파일은 쓸 수 없습니다. 파일 이름만 적습니다."
    return ""


def read_table(path):
    """CSV 를 읽습니다. utf-8 로 읽히지 않으면 다른 인코딩으로 읽습니다."""
    for encoding in ("utf-8", "cp949", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue


def to_number(text):
    """"1.2만", "3,400" 같은 글자를 숫자로 바꿉니다. 바꿀 수 없으면 None 입니다."""
    found = re.fullmatch(r"([\d,]*\.?\d+)\s*(천|만|억)?", str(text).strip())
    return float(found[1].replace(",", "")) * UNITS[found[2]] if found else None


def swapped_dates(before, after):
    """날짜를 고치면서 월과 일이 뒤바뀐 행이 있는지 봅니다. before 는 원본 열, after 는 연-월-일 꼴로 고친 열입니다."""
    pattern = r"^(\d{1,4})[-./](\d{1,2})[-./](\d{1,4})"
    old, new = (column.astype(str).str.extract(pattern).astype(float) for column in (before, after))
    for year_first in (True, False):  # 연도가 앞에 있는 행과 뒤에 있는 행을 따로 봅니다
        rows = old.notna().all(axis=1) & (new[0] > 31) & ((old[0] > 31) == year_first)
        first, second = (old[1], old[2]) if year_first else (old[0], old[1])
        same = ((first == new[1]) & (second == new[2]))[rows].all()  # 모든 행이 월, 일 차례
        flipped = ((first == new[2]) & (second == new[1]))[rows].all()  # 모든 행이 일, 월 차례
        if not same and not flipped:
            return True
    return False


def check_table(file, source, number_columns=(), text_columns=()):
    """전처리 노드가 저장한 file 의 문제를 글로 돌려줍니다. 문제가 없으면 빈 글입니다. source 는 원본 파일 이름입니다."""
    if not (WORK_DIR / file).exists():
        return f"{file} 가 저장되지 않았습니다. 더 확인하지 말고, 고칠 값이 없어도 표를 to_csv 로 {file} 에 저장합니다."
    raw, table = read_table(WORK_DIR / source), read_table(WORK_DIR / file)
    problems = []
    once = raw.drop_duplicates().reset_index(drop=True)  # 완전히 같은 행을 하나만 남긴 원본
    unique = len(once)
    if len(table) < unique:
        problems.append(f"행이 {len(table)}개로 너무 많이 줄었습니다. 완전히 같은 행만 지우면 {unique}개입니다. 빈칸이 있는 행을 지우는 코드(dropna)를 뺍니다.")
    elif len(table) > unique:
        problems.append(f"모든 열이 같은 중복 행이 {len(table) - unique}개 남아 있습니다. 표시만 하지 말고 drop_duplicates() 로 지웁니다.")
    for name in table.columns:
        values = table[name].dropna().astype(str)
        before, after = once[name].isna().sum() if name in raw.columns else 0, table[name].isna().sum()  # 전과 뒤의 빈칸 수
        if name in raw.columns and after > before:  # 바꾸지 못한 값이 빈칸이 된 경우
            lost = once[name][table[name].isna() & once[name].notna()].unique()[:3] if len(table) == unique else []  # 바꾸지 못한 원본 값의 예
            problems.append(f"{name}: 빈칸이 원본 {before}개에서 {after}개로 늘었습니다. 바꾸지 못한 값의 예: {', '.join(map(str, lost))}. 이 값도 읽히게 고칩니다(날짜이면 일/월/연도 차례를 확인하고 format 을 적음).")
        elif len(table) == unique and after < before:
            problems.append(f"{name}: 빈칸 {before}개를 채우지 말고 그대로 둡니다.")
        if len(table) == unique and name in raw.columns and swapped_dates(once[name], table[name]):
            problems.append(f"{name}: 월과 일이 뒤바뀐 행이 있습니다. 원본이 일/월/연도 차례인지 확인하고 pd.to_datetime 에 format 을 적어 모든 행을 같은 차례로 읽습니다.")
        numeric = pd.to_numeric(values, errors="coerce").notna().mean()
        if 0.5 < numeric < 1 and file == "numeric.csv":  # 수치 전처리 뒤에도 숫자가 아닌 값이 남은 경우
            problems.append(f"{name}: 숫자로 읽히지 않는 값이 남아 있습니다. 새 열을 만들지 말고 {name} 열에 고친 값을 넣습니다.")
        elif len(table) == unique and numeric == 1 and name in raw.columns and raw[name].astype(str).str.contains(r"\d\s*[천만억]$").any():  # 단위를 숫자로 바꾼 열
            expected = once[name].map(to_number).sum()
            if abs(pd.to_numeric(values).sum() - expected) > 1:
                problems.append(f"{name}: '1.2만' 같은 값은 12000 이 되어야 합니다(천 1,000, 만 10,000, 억 100,000,000 을 곱함).")
        if len(set(values.str.extract(r"^\d{4}([-./])\d{1,2}[-./]\d{1,2}")[0].dropna())) > 1:  # 날짜 구분 기호가 섞인 경우
            problems.append(f"{name}: 날짜 꼴이 섞여 있습니다. 새 열을 만들지 말고 {name} 열의 구분 기호(-, ., /)를 글자 바꾸기로 하나로 고칩니다.")
    if file == "clean.csv" and len(table) == unique:  # 숫자 열과 글 열은 뒤의 전처리 노드가 맡습니다
        changed = [name for name in [*number_columns, *text_columns] if name in raw.columns and name in table.columns and not table[name].equals(once[name])]
        if changed:
            problems.append(f"{', '.join(changed)} 열은 고치지 말고 원본 그대로 둡니다.")
    if file == "text.csv":
        if "words" not in table.columns:
            problems.append("words 열이 없습니다.")
        left = [name for name in number_columns if name in table.columns]
        if left:  # 수치 전처리를 거치지 않은 숫자 열을 분석에 쓰지 않게 합니다
            problems.append(f"숫자 열 {', '.join(left)} 을 뺍니다. 숫자는 numeric.csv 에 있습니다.")
    if file != "clean.csv" and len(table) == unique:  # 두 파일을 나란히 붙여 쓸 수 있게 행의 순서가 그대로인지 봅니다
        clean = read_table(WORK_DIR / "clean.csv")
        mixed = [name for name in clean.columns if pd.to_numeric(clean[name], errors="coerce").notna().mean() > 0.5]  # 값이 거의 숫자인 열
        mine = [*mixed, *number_columns, *(text_columns if file == "text.csv" else [])]  # 이 노드가 고치거나 빼는 열
        changed = [name for name in clean.columns if name not in mine and (name not in table.columns or not table[name].equals(clean[name]))]
        if changed:
            problems.append(f"{', '.join(changed)} 열이 clean.csv 와 다릅니다. 행의 순서와 다른 열은 clean.csv 그대로 둡니다.")
    return f"{file}\n" + "\n".join(problems) if problems else ""


async def run_agent(agent, question, check=None):
    """에이전트를 끝까지 실행하고 메시지를 돌려줍니다. check 가 문제를 찾으면 까닭을 알려 두 번까지 다시 시킵니다."""
    messages = [HumanMessage(question)]
    for _ in range(3):
        messages = (await agent.ainvoke({"messages": messages}, {"recursion_limit": 40}))["messages"]
        problem = check() if check else ""
        if not problem:
            return messages
        messages = [*messages, HumanMessage(f"저장한 파일을 검사했더니 문제가 있습니다. 앞에서 저장한 코드에서 아래 문제를 모두 고친 전체 코드를 실행해 파일을 다시 저장합니다.\n{problem}")]
    raise RuntimeError(f"세 번 시도했지만 고치지 못했습니다: {problem}")


def python_tool(session):
    """에이전트에 붙일 도구 run_python 을 만듭니다. session 이 다르면 서버 안에서 변수가 섞이지 않습니다."""

    @tool
    async def run_python(code: str) -> str:
        """파이썬 코드를 실행하고 print 로 출력한 글을 돌려줍니다. pandas 와 kiwipiepy 를 쓸 수 있고, 앞 실행에서 만든 변수는 그대로 남아 있습니다."""
        problem = check_code(code)
        if problem:
            return f"실행하지 않았습니다. {problem}"
        blocks = await SERVER["run"].ainvoke({"code": code, "session_id": session})  # MCP 서버가 코드를 실행합니다
        text = blocks if isinstance(blocks, str) else "\n".join(block.get("text", "") for block in blocks)
        text = text.split("(inline mode):", 1)[-1].replace("--- Output ---", "").strip()  # 서버가 앞에 붙인 안내 글을 뺍니다
        if text == "(No output)":
            return "출력이 없습니다. 볼 값은 print 로 출력합니다."
        return text if len(text) <= MAX_OUTPUT else text[:MAX_OUTPUT] + "\n(출력이 길어 뒤를 잘랐습니다)"

    return run_python


def same_code(code):
    """주석과 빈칸만 다른 코드를 같은 코드로 보도록 바꿉니다."""
    try:
        return ast.dump(ast.parse(code))
    except SyntaxError:
        return code.strip()


@wrap_model_call
async def stop_repeat(request, handler):
    """이미 실행한 코드를 또 요청하거나 실행 횟수가 상한에 닿으면, 그 요청을 대화에 남기지 않고 도구 없이 다시 불러 답을 받습니다."""
    response = await handler(request)
    if "<|tool_call" in str(response.result[-1].content):  # 코드가 너무 길어 도구 요청이 깨지고 글로 나온 경우
        STOPPED.append("깨진 도구 요청")
        response = await handler(request.override(messages=[*request.messages, HumanMessage("코드가 너무 깁니다. 짧게 줄여 다시 실행합니다.")]))
    calls = response.result[-1].tool_calls  # 모델이 이번에 요청한 도구
    last = max(i for i, message in enumerate(request.messages) if isinstance(message, HumanMessage))  # 마지막 지시의 자리
    runs = code_runs(request.messages[last:], "")  # 이 지시 뒤에 실행한 코드와 출력
    outputs = {same_code(run["code"]): str(run["output"]) for run in runs}
    same = [outputs[same_code(call["args"].get("code", ""))] for call in calls if same_code(call["args"].get("code", "")) in outputs]  # 같은 코드의 앞 출력
    if calls and len(runs) < MAX_RUNS and any(output.startswith(FAILED) for output in same):  # 실패한 코드를 그대로 또 요청하면 고쳐 쓰게 합니다
        STOPPED.append("실패한 코드 되풀이")
        return await handler(request.override(messages=[*request.messages, HumanMessage("방금 실패한 코드와 같습니다. 오류를 고친 다른 코드를 실행합니다.")]))
    if calls and (same or len(runs) >= MAX_RUNS):  # 이미 결과가 있거나 상한에 닿으면 도구를 빼고 답을 받습니다
        STOPPED.append("같은 코드" if same else "실행 횟수 상한")
        note = HumanMessage("코드 실행은 끝났습니다. 위 실행 결과만으로 지금 답합니다.")
        return await handler(request.override(tools=[], messages=[*request.messages, note]))
    return response


def code_runs(messages, node):
    """에이전트의 메시지에서 실행한 코드와 출력을 꺼내 {node, code, output} 목록으로 돌려줍니다."""
    outputs = {message.tool_call_id: message.content for message in messages if isinstance(message, ToolMessage)}
    return [{"node": node, "code": call["args"].get("code", ""), "output": outputs.get(call["id"], "")}
            for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]
