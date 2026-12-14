"""Split parsed document elements into retrieval-sized chunks."""

import html
import json
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).parent
INPUT_PATH = BASE_DIR / "outputs" / "parsed_documents.jsonl"
OUTPUT_PATH = BASE_DIR / "outputs" / "chunks.jsonl"


def load_documents():
    documents = []
    with INPUT_PATH.open(encoding="utf-8") as input_file:
        for line in input_file:
            record = json.loads(line)
            content = record["page_content"]
            content = re.sub(r"<br\s*/?>", "\n", content, flags=re.IGNORECASE)
            content = re.sub(r"</t[dh]\s*>", " | ", content, flags=re.IGNORECASE)
            content = re.sub(r"</tr\s*>", "\n", content, flags=re.IGNORECASE)
            content = re.sub(
                r"</(?:p|h[1-6]|li|div|header|footer)\s*>",
                "\n",
                content,
                flags=re.IGNORECASE,
            )
            content = re.sub(r"<[^>]+>", " ", content)
            content = html.unescape(content)
            content = re.sub(r"[^\S\n]+", " ", content)
            content = "\n".join(line.strip() for line in content.splitlines() if line.strip())

            if content:
                documents.append(
                    Document(page_content=content, metadata=dict(record["metadata"]))
                )

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n", "。", "！", "？", "!", "?", ";", ":", " ", ""],
    )
    return splitter.split_documents(documents)


def save_documents(documents):
    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for document in documents:
            record = {
                "page_content": document.page_content,
                "metadata": document.metadata,
            }
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    documents = load_documents()
    chunks = split_documents(documents)
    save_documents(chunks)

    lengths = [len(chunk.page_content) for chunk in chunks]
    print(f"불러온 텍스트 요소: {len(documents)}")
    print(f"생성한 청크: {len(chunks)}")
    print(f"청크 글자 수 범위: {min(lengths)}-{max(lengths)}")
    print(f"저장 파일: {OUTPUT_PATH}")
    for chunk in chunks[:3]:
        print(
            f"예시: page={chunk.metadata['page']}, "
            f"section={chunk.metadata['section']}, "
            f"길이={len(chunk.page_content)}"
        )


if __name__ == "__main__":
    main()
