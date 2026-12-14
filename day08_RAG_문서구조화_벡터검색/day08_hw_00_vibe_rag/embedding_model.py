"""Create the Upstage Solar Embedding 2 model object."""

from dotenv import load_dotenv
from langchain_upstage import UpstageEmbeddings


MODEL_NAME = "solar-embedding-2"


def create_embeddings():
    load_dotenv()
    return UpstageEmbeddings(model=MODEL_NAME)


def main():
    create_embeddings()
    print(f"임베딩 객체 생성 완료: {MODEL_NAME}")


if __name__ == "__main__":
    main()
