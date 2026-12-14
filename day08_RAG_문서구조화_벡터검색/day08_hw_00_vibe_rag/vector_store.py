"""Load the prepared chunks into a persistent Chroma vector store."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from embedding_model import create_embeddings


BASE_DIR = Path(__file__).parent
INPUT_PATH = BASE_DIR / "outputs" / "chunks.jsonl"
PERSIST_DIRECTORY = BASE_DIR / "chroma_db"
COLLECTION_NAME = "youth_welfare_chunks"
SOURCE_NAME = "youth_welfare_2026.pdf"


def load_chunks():
    documents = []
    with INPUT_PATH.open(encoding="utf-8") as input_file:
        for line in input_file:
            record = json.loads(line)
            metadata = dict(record["metadata"])
            metadata["coordinates"] = json.dumps(
                metadata["coordinates"], ensure_ascii=False, separators=(",", ":")
            )
            documents.append(
                Document(page_content=record["page_content"], metadata=metadata)
            )
    return documents


def make_chunk_ids(documents):
    occurrence_by_source = defaultdict(int)
    chunk_ids = []

    for document in documents:
        metadata = document.metadata
        source_key = (
            metadata["page"],
            metadata["parser_page"],
            metadata["id"],
        )
        chunk_index = occurrence_by_source[source_key]
        occurrence_by_source[source_key] += 1

        stable_key = json.dumps(
            [SOURCE_NAME, *source_key, chunk_index],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        chunk_ids.append(hashlib.sha256(stable_key.encode("utf-8")).hexdigest())

    return chunk_ids


def create_vector_store():
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=create_embeddings(),
        persist_directory=str(PERSIST_DIRECTORY),
        collection_metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(vector_store, documents, chunk_ids):
    vector_store.add_documents(documents=documents, ids=chunk_ids)
    return vector_store._collection.count()


def main():
    documents = load_chunks()
    chunk_ids = make_chunk_ids(documents)
    vector_store = create_vector_store()
    stored_count = upsert_chunks(vector_store, documents, chunk_ids)

    print(f"청크 파일의 청크 수: {len(documents)}")
    print(f"벡터 DB에 저장된 청크 수: {stored_count}")
    print(f"저장 경로: {PERSIST_DIRECTORY}")


if __name__ == "__main__":
    main()
