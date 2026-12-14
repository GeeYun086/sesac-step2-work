import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_upstage import UpstageEmbeddings


def load_documents_into_chroma():
    load_dotenv()
    api_key = os.getenv("UPSTAGE_API_KEY")
    print(f"UPSTAGE_API_KEY 설정 여부: {'설정됨' if api_key else '없음'}")

    if not api_key:
        raise ValueError("UPSTAGE_API_KEY가 설정되지 않았습니다.")

    folder = Path(__file__).parent
    input_path = folder / "outputs" / "movie_documents.json"
    documents_data = json.loads(input_path.read_text(encoding="utf-8"))
    documents = [
        Document(page_content=item["page_content"], metadata=item["metadata"])
        for item in documents_data
    ]
    ids = [str(document.metadata["movie_id"]) for document in documents]

    embeddings = UpstageEmbeddings(model="solar-embedding-2")
    vector_store = Chroma(
        collection_name="movie_vibe_2026",
        embedding_function=embeddings,
        persist_directory=str(folder / "chroma_db"),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    vector_store.add_documents(documents, ids=ids)

    stored_count = len(vector_store.get(include=[])["ids"])
    print(f"만든 Document 수: {len(documents)}")
    print(f"벡터 DB 영화 수: {stored_count}")
    print(f"Document 수와 벡터 DB 영화 수가 같음: {stored_count == len(documents)}")


if __name__ == "__main__":
    load_documents_into_chroma()
