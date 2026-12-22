"""노트북이 가져와 씁니다. 이 파일은 고치지 않습니다.

13일차 노트북 02 의 분석 도구 4개입니다. 노트북은 from utils.video_tools import NUMERIC_TOOLS, TEXT_TOOLS 꼴로 가져옵니다.

- 네 도구는 utils/youtube_tools.py 가 가장 최근에 모은 영상(COLLECTED)을 읽어 계산합니다. 모델이 코드를 짜서 실행하지 않습니다.
- 유튜브 API 정책이 여러 채널의 숫자를 합치거나 새 지표를 만드는 것을 막으므로, 조회수와 좋아요 수를 받은 그대로 보여 주고 합계, 평균, 좋아요율은 계산하지 않습니다.
- 수치 도구 2개(top_videos, short_videos), 텍스트 도구 2개(titles_with, common_words)입니다.
- 제목의 낱말은 9일차에 쓴 형태소 분석기 Kiwi 로 나눕니다. "에이전트를"은 "에이전트"로 셉니다.
"""

from collections import Counter
from typing import Literal

from kiwipiepy import Kiwi
from langchain_core.tools import tool

from utils.youtube_tools import COLLECTED

KIWI = Kiwi()  # 한국어 형태소 분석기

NO_VIDEOS = "모은 영상이 없습니다. 유튜브에서 영상을 먼저 모아야 합니다."


def source_line():
    """도구 결과의 첫 줄에 적을 검색어와 영상 수입니다."""
    return f"검색어 '{COLLECTED['query']}' 로 모은 영상 {len(COLLECTED['videos'])}개 기준"


def title_words(text):
    """글에서 두 글자 이상 명사와 영어 낱말을 뽑아 겹치지 않게 돌려줍니다. 영어는 대문자로 맞춥니다."""
    return {token.form.upper() for token in KIWI.tokenize(text) if token.tag in ("NNG", "NNP", "SL") and len(token.form) >= 2}


def video_lines(videos):
    """영상마다 순위, 제목, 채널, 조회수, 좋아요 수, 길이를 한 줄로 적습니다."""
    return "\n".join(f"{rank}. {video['title']} | {video['channel']} | 조회수 {video['views']:,} | 좋아요 {video['likes']:,} | {video['seconds'] // 60}분 {video['seconds'] % 60}초"
                     for rank, video in enumerate(videos, 1))


@tool
def top_videos(by: Literal["views", "likes"], n: int = 3) -> str:
    """조회수(views)나 좋아요 수(likes) 가운데 by 로 고른 기준으로 상위 n개 영상의 제목, 채널, 조회수, 좋아요 수, 길이를 돌려줍니다."""
    if not COLLECTED["videos"]:
        return NO_VIDEOS
    ranked = sorted(COLLECTED["videos"], key=lambda video: video[by], reverse=True)[:n]  # by 기준으로 큰 것부터 n개
    return f"{source_line()}, {by} 상위 {len(ranked)}개\n" + video_lines(ranked)


@tool
def short_videos(minutes: int = 10, n: int = 3) -> str:
    """길이가 minutes 분 이하인 영상만 골라, 조회수가 높은 n개의 제목, 채널, 조회수, 좋아요 수, 길이를 돌려줍니다."""
    if not COLLECTED["videos"]:
        return NO_VIDEOS
    found = [video for video in COLLECTED["videos"] if video["seconds"] <= minutes * 60]
    ranked = sorted(found, key=lambda video: video["views"], reverse=True)[:n]
    return f"{source_line()}, {minutes}분 이하 영상 {len(found)}개 가운데 조회수 상위 {len(ranked)}개\n" + video_lines(ranked)


@tool
def titles_with(word: str) -> str:
    """제목에 word 가 든 영상의 수와 제목을 돌려줍니다. 영어는 대문자와 소문자를 구별하지 않습니다."""
    if not COLLECTED["videos"]:
        return NO_VIDEOS
    titles = [video["title"] for video in COLLECTED["videos"] if word.lower() in video["title"].lower()]
    return f"{source_line()}, 제목에 '{word}'이(가) 든 영상 {len(titles)}개\n" + "\n".join(titles)


@tool
def common_words(n: int = 5) -> str:
    """영상 제목에 자주 나온 낱말(두 글자 이상 명사와 영어 낱말) n개와, 그 낱말이 제목에 든 영상 수를 돌려줍니다. 검색어에 든 낱말은 거의 모든 제목에 있으므로 뺍니다."""
    if not COLLECTED["videos"]:
        return NO_VIDEOS
    counter = Counter()
    for video in COLLECTED["videos"]:
        counter.update(title_words(video["title"]) - title_words(COLLECTED["query"]))  # 한 제목에서 같은 낱말은 한 번만 셉니다
    return f"{source_line()}, 제목에 자주 나온 낱말(검색어에 든 낱말은 뺌)\n" + "\n".join(f"{word}: 영상 {count}개" for word, count in counter.most_common(n))


NUMERIC_TOOLS = [top_videos, short_videos]  # 수치 스페셜리스트의 도구
TEXT_TOOLS = [titles_with, common_words]  # 텍스트 스페셜리스트의 도구
