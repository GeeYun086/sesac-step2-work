from functools import lru_cache

import torch
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

RERANKER_MODEL = "dragonkue/bge-reranker-v2-m3-ko"


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(
        RERANKER_MODEL,
        max_length=512,
        activation_fn=torch.nn.Sigmoid(),
    )


def rerank_movies(
    question: str,
    candidates: list[Document],
    k: int = 3,
) -> list[tuple[Document, float]]:
    if not candidates or k <= 0:
        return []

    scores = get_reranker().predict(
        [(question, document.page_content) for document in candidates],
        batch_size=10,
    )
    ranked = sorted(
        zip(candidates, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [(document, float(score)) for document, score in ranked[:k]]
