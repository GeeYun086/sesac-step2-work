"""Parse the youth welfare guide into element-level LangChain Documents."""

import json
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_upstage import UpstageDocumentParseLoader


PDF_PATH = Path(__file__).parent / "data" / "youth_welfare_2026.pdf"
OUTPUT_PATH = Path(__file__).parent / "outputs" / "parsed_documents.jsonl"


def load_elements():
    load_dotenv()
    loader = UpstageDocumentParseLoader(
        str(PDF_PATH),
        split="element",
        output_format="html",
    )
    return loader.load()


def load_page_documents():
    return PyPDFLoader(str(PDF_PATH)).load()


def find_page_labels(documents, page_documents):
    pages = {}
    for document in documents:
        parser_page = document.metadata["page"]
        pages.setdefault(parser_page, []).append(document)

    parser_pages = sorted(pages)
    if len(parser_pages) != len(page_documents):
        raise ValueError(
            f"Upstage와 PyPDF 파싱 쪽 수가 다릅니다 "
            f"(Upstage {len(parser_pages)}, PyPDF {len(page_documents)})."
        )

    labels = {}
    for parser_page, page_document in zip(parser_pages, page_documents):
        lines = [line.strip() for line in page_document.page_content.splitlines() if line.strip()]
        header = lines[0]
        footer = lines[-1]

        page_match = re.match(r"^(?:청년층\s+)?(\d{1,3})(?:\s+2026\b|$)", header)
        section_match = re.fullmatch(r"\d+\s+(.+)", footer)
        if not page_match:
            raise ValueError(
                f"인쇄된 쪽 번호를 파싱 결과에서 찾지 못했습니다 "
                f"(파서 페이지 {parser_page}, 머리글={header!r}, 바닥글={footer!r})."
            )

        labels[parser_page] = {
            "page": int(page_match.group(1)),
            "section": section_match.group(1).strip() if section_match else None,
        }

    for index, parser_page in enumerate(parser_pages):
        if labels[parser_page]["section"] is not None:
            continue

        previous = next(
            (labels[parser_pages[i]]["section"] for i in range(index - 1, -1, -1)
             if labels[parser_pages[i]]["section"] is not None),
            None,
        )
        following = next(
            (labels[parser_pages[i]]["section"] for i in range(index + 1, len(parser_pages))
             if labels[parser_pages[i]]["section"] is not None),
            None,
        )
        if previous is None or previous != following:
            raise ValueError(
                f"바닥글에서 절 이름을 찾지 못했고 앞뒤 페이지의 절 이름도 일치하지 않습니다 "
                f"(파서 페이지 {parser_page})."
            )
        labels[parser_page]["section"] = previous

    return labels


def add_metadata(documents, labels):
    for document in documents:
        parser_page = document.metadata["page"]
        document.metadata["parser_page"] = parser_page
        document.metadata["page"] = labels[parser_page]["page"]
        document.metadata["section"] = labels[parser_page]["section"]
    return documents


def save_documents(documents):
    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for document in documents:
            record = {
                "page_content": document.page_content,
                "metadata": document.metadata,
            }
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    documents = load_elements()
    page_documents = load_page_documents()
    labels = find_page_labels(documents, page_documents)
    documents = add_metadata(documents, labels)
    save_documents(documents)

    print(f"요소 수: {len(documents)}")
    print(f"쪽 수: {len(labels)}")
    print(f"저장 파일: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
