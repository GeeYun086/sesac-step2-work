"""명시된 OpenStreetMap 객체의 실내 및 운영 시간 태그를 확인합니다."""

import json
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal

import requests
from langchain_core.tools import tool

from travel_tools import USER_AGENT


@lru_cache(maxsize=64)
def get_osm_tags(object_type: str, object_id: int) -> dict:
    """정확한 OSM 객체의 태그와 출처를 반환합니다."""
    if object_type not in {"node", "way", "relation"} or object_id <= 0:
        raise ValueError("OSM 객체 유형과 양수 ID를 확인하세요.")
    url = f"https://api.openstreetmap.org/api/0.6/{object_type}/{object_id}"
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=20)
    response.raise_for_status()
    element = ET.fromstring(response.content).find(object_type)
    if element is None or element.get("id") != str(object_id):
        raise ValueError("요청한 OSM 객체를 찾지 못했습니다.")
    tags = {tag.get("k"): tag.get("v") for tag in element.findall("tag")}
    return {"osm_url": f"https://www.openstreetmap.org/{object_type}/{object_id}",
            "조회일시_utc": datetime.now(timezone.utc).isoformat(),
            "name": tags.get("name"), "indoor": tags.get("indoor"),
            "opening_hours": tags.get("opening_hours"), "website": tags.get("website"),
            "주의": "태그 누락은 미확인이며 실외나 휴업을 뜻하지 않습니다. 객체와 실제 방문 장소가 일치하는지 확인하고, 운영 시간은 방문일의 공식 안내를 다시 확인하세요.",
            "출처": "© OpenStreetMap contributors (ODbL)"}


@tool
def check_osm_place(object_type: Literal["node", "way", "relation"], object_id: int) -> str:
    """사용자가 확인한 OSM 객체 ID의 실내 및 운영 시간 태그를 조회합니다."""
    try:
        return json.dumps(get_osm_tags(object_type, object_id), ensure_ascii=False)
    except (requests.RequestException, ValueError, ET.ParseError) as exc:
        return json.dumps({"error": f"OSM 조회 실패: {type(exc).__name__}", "status": "미확인"}, ensure_ascii=False)


def main() -> None:
    """명령행의 객체 유형과 ID를 받아 조회 결과를 출력합니다."""
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 3 or not sys.argv[2].isdigit():
        raise SystemExit("사용법: uv run python osm_place_info.py way 172598657")
    print(check_osm_place.invoke({"object_type": sys.argv[1], "object_id": int(sys.argv[2])}))


if __name__ == "__main__":
    main()
