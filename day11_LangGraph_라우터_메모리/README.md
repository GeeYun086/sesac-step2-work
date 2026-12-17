# 11일차 LangGraph Router 그래프와 체크포인터

이 폴더에서 하는 일은 아래와 같습니다.

1. State, Node, Edge 로 그래프를 만듭니다. 분류 노드와 라우팅 함수로 질문을 유형별 노드로 보내는 Router 를 만들고, 근거가 없으면 확인 불가로 답하는 Response 노드를 연결해 커리어 메이트 그래프를 완성합니다.
2. 질문으로 문서를 찾는 검색 노드, 안에 `create_agent` 를 둔 노드, 순서를 정해 둔 유튜브 영상 분석 그래프를 만들며 노드마다 맡을 일을 나눕니다.
3. 체크포인터(SQLite, Supabase)에 대화를 저장하고 thread_id 로 구분해 앞 대화에 이어 묻습니다.

실습은 `내작업/`에 복사된 이 폴더에서 합니다. 실습 순서와 과제 안내는 강의 사이트의 "11일차 함께 따라 하기 실습", "11일차 과제형 실습" 문서에 있습니다. API 키와 DB 접속 주소(Connection string)는 저장소 맨 위 `.env` 하나에만 둡니다. 노트북과 과제는 실행한 폴더에서 위로 올라가 그 `.env` 를 읽습니다. 오늘은 `UPSTAGE_API_KEY`, 분류 노드의 Jev 를 부르는 `TIMELY_API_KEY`, `SUPABASE_DB_URL`, `YOUTUBE_API_KEY` 를 씁니다.

## 파일 안내

| 구분 | 파일 또는 폴더 | 하는 일 |
|---|---|---|
| 함께 따라 하기 실습 | `day11_01_graph_router.ipynb` | 모델 노드 하나로 첫 그래프를 만들고, Jev(6일차 분류 모델)가 유형을 고르는 Router, 유형별 FAQ 를 모으는 갈래 노드와 최종 답을 쓰는 Response 노드, 문서를 찾는 검색 노드를 익힙니다. 갈래 노드 안의 에이전트와 유튜브 영상 분석 그래프를 만든 뒤 커리어 메이트 그래프를 완성합니다(먼저 엽니다) |
| 함께 따라 하기 실습 | `day11_02_memory.ipynb` | `SqliteSaver` 체크포인터와 thread_id 로 대화를 저장하고 저장된 상태와 이력을 읽습니다. 유튜브 분석 결과에 이어 묻고, Supabase 에 저장하는 체크포인터(`PostgresSaver`)로 할 일 에이전트와 이어서 대화한 뒤 커리어 메이트와 여러 턴 대화합니다 |
| 부록(선택) | `day11_appendix_user_threads.ipynb` | 사용자마다 대화 목록을 테이블에 두고, 목록에서 고른 thread_id 로 앞 대화를 불러와 이어 갑니다 |
| 과제형 실습 | `day11_hw_01_interview_roleplay/` | 과제 01 바이브코딩: 사용자의 말을 유형(면접관 고르기, 답변, 결과 보기 등)으로 나누는 Router, 답변마다 점수를 매기는 채점 노드, 5라운드 뒤 결과 리포트를 Codex 와 함께 만들어 Streamlit 화면에 연결하는 면접 롤플레잉입니다. 세션마다 회사, 직무와 면접관 셋(기술, 인성, 압박) 가운데 하나를 골라 5라운드를 진행하고, 체크포인터에 저장한 세션을 목록에서 골라 이어 합니다. 안내는 폴더의 `README.md` |
| 과제형 실습 | `day11_hw_02_career_router.ipynb` | 과제 02 코드 과제: 일정, 용어, 면접 연습 세 유형으로 나누는 취업 준비 도우미 Router 를 단계마다 채우고 채점 셀로 확인합니다 |
| 노트북이 쓰는 도구 | `utils/` 폴더(제공 모듈, 고치지 않음): `env_tools.py`, `router_graph.py`, `career_graph.py`, `question_router.py`, `career_tools.py`, `career_data.py`, `doc_search.py`, `db_tools.py`, `rag_tools.py`, `grounded_tools.py` | 저장소 맨 위 `.env` 읽기, 그래프 실행과 Jev 분류 노드, 커리어 메이트 완성 그래프, 커리어 메이트의 라우팅 함수(노트북 01 함께 따라 하기와 같은 본문), 공시 조회와 D-day 도구, 문서 검색 도구, DB 연결과 검색, 확인 불가 글입니다 |
| 노트북이 쓰는 도구 | `utils/` 폴더(제공 모듈, 고치지 않음): `holiday_tools.py`, `wiki_tools.py`, `youtube_tools.py`, `youtube_graph.py`, `todo_tools.py` | 날짜와 공휴일 도구, 위키백과 검색 도구(10일차와 같은 도구), 유튜브 영상 검색과 상세 조회 도구, 유튜브 영상 분석 그래프(노트북 01 응용 2 와 같은 본문), 할 일 등록, 조회, 수정, 삭제 도구입니다 |
| 읽기만 | `data/my_postings.json`, `data/my_disclosures.json`, `images/` | 수업용 가상 공고 3건, 카카오 공시, 노트북 그림입니다 |
| 노트북이 만드는 파일 | `checkpoint.db`, `todos.db` | 체크포인터가 저장한 대화와 할 일 에이전트가 등록한 할 일입니다. `.gitignore` 에 있어 GitHub 에 올라가지 않습니다 |
| 주말 과제 | `weekend/`, `utils/answer_tools.py`, `utils/evidence_tools.py` | 미니 앱 저장소로 복사할 텍스트 적재 도구와 예시 글, 검색된 문서로 답하고 근거를 보여 주는 도구입니다 |

## 제출할 내용

과제를 마치면 아래를 채웁니다. 마감은 12-17(목) 18:00이고, 못 끝내면 12-21(월) 09:00 전까지 올립니다.

### 과제 01 바이브코딩 과제

- 마친 단계　0단계 전체 설계부터 5단계 Streamlit 대화 화면과 세션 이어 하기까지 마쳤다.
- 내 말의 유형과 보낼 노드　Jev Choice로 다섯 가지 발화를 분류했다. 답변은 답변 상태 확인, 결과 요청은 결과 조회, 면접관 변경 요청은 변경 안내, 잡담은 잡담 응답, 불명확한 발화는 추가 확인으로 보냈다. 새 세션에서 기술·인성·압박 중 하나를 고르는 일은 면접관 고르기 노드에서 따로 처리했다. [발화 분기 코드 (line 87)](C:/Users/HOME/Desktop/sesac/sesac-step2-practice/내작업/day11_LangGraph_라우터_메모리/day11_hw_01_interview_roleplay/interview_graph.py:87)
- 5라운드 뒤 조건 분기를 둔 곳과 까닭　답변 채점 노드 바로 뒤에 조건 분기를 뒀다. 채점에 성공해 round_results에 기록이 추가된 뒤 개수를 확인한다. 완료 기록이 1~4개면 다음 질문을 만들고, 5개면 최종 리포트를 만든다. 이 위치에서 확인하면 실패한 채점을 완료로 세지 않고, 마지막 답변의 점수까지 리포트에 넣을 수 있다. [채점 뒤 라우팅 코드 (line 326)](C:/Users/HOME/Desktop/sesac/sesac-step2-practice/내작업/day11_LangGraph_라우터_메모리/day11_hw_01_interview_roleplay/interview_graph.py:326)
- 질문·채점·리포트에 세션 설정을 반영한 방법　세션을 시작할 때 회사·직무·면접관을 State에 확정했다. 질문 생성에는 회사와 직무를 전달하고, 면접관에 맞춰 Solar의 역할과 라운드별 평가 관점을 정했다. 채점에는 이렇게 만든 현재 질문과 지원자의 이번 답변을 전달해 적합성·구체성·판단 근거를 평가했다. 리포트에는 회사·직무와 라운드별 질문·답변·점수·피드백을 전달해 강점, 약점, 다음 연습 항목을 받았다. 면접관의 관점은 라운드 기록에 담기고, 총점은 코드에서 점수를 더해 계산했다. [Solar 호출 코드 (line 88)](C:/Users/HOME/Desktop/sesac/sesac-step2-practice/내작업/day11_LangGraph_라우터_메모리/day11_hw_01_interview_roleplay/interview_solar.py:88)
- 앱을 다시 켠 뒤 이어진 라운드와 점수　기본 checkpoint.db에서 현대자동차 / 차량 임베디드 소프트웨어 개발자 / 기술을 고르니 2라운드 완료, 3번 질문 대기, 점수 **4점·3점(합계 7점)**이 복원됐다. 네이버 / 검색 백엔드 개발자 / 압박은 3라운드 완료, 4번 질문 대기, 점수 **4점·1점·4점(합계 9점)**이 복원됐다. [과제 README의 5단계 기록 (line 823)](C:/Users/HOME/Desktop/sesac/sesac-step2-practice/내작업/day11_LangGraph_라우터_메모리/day11_hw_01_interview_roleplay/README.md:823)

### 과제 02 코드 과제

- 기초 2 질문 6건이 지난 경로:
- 기초 3 일정 질문의 도구 호출 순서:
- 응용 1 위키백과에 없는 낱말을 물었을 때의 답:
- 응용 2 같은 thread_id 와 다른 thread_id 로 물었을 때의 메시지 수:

### 핵심 개념

노트북과 과제의 코드와 실행 결과를 보고 내 말로 답합니다.

1. 검색 노드(질문으로 늘 문서를 찾는 노드), 에이전트 노드(안에 `create_agent` 를 둔 노드), 프롬프트 노드(도구 없이 시스템 프롬프트로 답하는 노드)는 그래프에서 각각 언제 쓰면 좋습니까? 노트북이나 과제에서 만든 노드를 하나씩 예로 들어 답합니다.
   - 답:
   - 검색 노드는 답변 전에 문서 근거를 항상 가져와야 할 때 쓴다. 수업 노트북의 retrieve_node는 State의 질문으로 문서 3개를 검색하고, 검색 결과를 documents에 담아 다음 노드로 보냈다. [검색 노드 예제 (line 1046)](C:/Users/HOME/Desktop/sesac/sesac-step2-practice/내작업/day11_LangGraph_라우터_메모리/day11_01_graph_router.ipynb:1046)
   - 에이전트 노드는 질문에 따라 어떤 도구를 어떤 순서로 쓸지 달라질 때 쓴다. 수업 노트북의 research_company는 create_agent로 만든 기업 조사 에이전트를 호출했다. 에이전트는 질문에 따라 문서 검색이나 공시 조회 도구를 골라 쓸 수 있다. [기업 조사 노드 예제 (line 1523)](C:/Users/HOME/Desktop/sesac/sesac-step2-practice/내작업/day11_LangGraph_라우터_메모리/day11_01_graph_router.ipynb:1523)
   - 프롬프트 노드는 State에 있는 정보와 시스템 프롬프트만으로 글을 만들 수 있을 때 쓴다. 면접 앱의 질문 생성 노드는 회사·직무·이전 질문을 읽고, 선택한 면접관의 역할 지시를 Solar에 전달해 도구 없이 다음 질문 하나를 만들었다. [면접 질문 생성 노드 (line 269)](C:/Users/HOME/Desktop/sesac/sesac-step2-practice/내작업/day11_LangGraph_라우터_메모리/day11_hw_01_interview_roleplay/interview_graph.py:269)
2. State 와 체크포인터는 무엇이 다르고, thread_id 가 같을 때와 다를 때 앞 대화를 이어 가는 데 어떤 차이가 있습니까? SQLite 체크포인터(`SqliteSaver`)와 Supabase 체크포인터(`PostgresSaver`)는 무엇이 다릅니까?
   - 답: State는 그래프의 노드가 읽고 갱신하는 데이터다. 내 앱에서는 회사·직무·면접관, 대화, 대기 질문, 라운드별 채점 기록이 들어 있다. 체크포인터는 그래프가 실행되는 동안 State의 스냅샷을 저장하고, 다음 실행에서 다시 불러오는 역할을 한다. 같은 저장소에서 **같은 thread_id**를 쓰면 그 세션의 대화와 점수부터 이어진다. **다른 thread_id**를 쓰면 해당 ID의 기록을 읽고, 처음 쓰는 ID라면 새 세션으로 시작한다. LangGraph 체크포인터 문서

## 제출 전 확인

마친 항목은 `[ ]` 안에 알파벳 `v`를 적어 `[v]`로 바꿉니다.

- [v] 과제 01 바이브코딩 과제의 README 05절에 1~5단계마다 기술적 의사결정을 적고, 5단계에 회사나 직무가 다른 세션 둘 이상의 회사, 직무, 라운드 점수를 적고, 그래프 구조 그림과 결과 리포트가 보이는 화면 캡처를 `outputs/` 에 저장했습니다
- [ ] 과제 02 코드 과제를 끝까지 실행했고 채점 셀이 모두 "통과!"를 출력합니다
- [v] 제출할 내용과 핵심 개념의 답을 적었습니다
- [v] API 키와 DB 접속 주소를 노트북과 README 에 적지 않았습니다
- [v] commit 하고 push 했습니다

## 데이터 출처

- `utils/holiday_tools.py` 의 공휴일(`HOLIDAYS`): 2026년 12월 25일과 2027년 관공서 공휴일(대체공휴일 포함) 모두 25건의 날짜와 이름입니다. 출처: 우주항공청 "2027년 월력요항"(한국천문연구원 천문우주지식정보 누리집의 달력자료), 확인일 2026-12-09
- 유튜브 영상 정보: YouTube Data API v3 로 실행할 때마다 검색하므로 결과가 그때마다 달라질 수 있습니다(키 필요).
- 위키백과 검색 결과(과제 02): 한국어 위키백과(CC BY-SA 4.0)를 실행할 때마다 API 로 검색하므로 결과가 그때마다 달라질 수 있습니다.
- `data/my_disclosures.json`: 카카오가 제출한 공시의 제목과 날짜 6건입니다. 출처: 금융감독원 전자공시시스템(DART), 수집일 2026-12-03
- `data/my_postings.json`: 수업용 가상 공고 3건입니다. 실제 공고가 아닙니다.
- 노트북의 쇼핑몰 문의와 FAQ 는 수업용으로 만든 가상의 글입니다.
- `weekend/sample_job_intro.txt`: 수업용으로 만든 가상 직무 소개 글입니다.
