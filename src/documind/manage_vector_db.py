import os

from dotenv import load_dotenv

load_dotenv()
from pinecone import Pinecone, ServerlessSpec

pc = Pinecone()


def create_index(index_name: str, dimension: int, metric: str = "cosine"):

    if pc.has_index(index_name):
        print(f"Index {index_name} already exists.")
    else:
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric=metric,
            vector_type="dense",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        print(f"Index {index_name} created newly.")


def delete_index(index_name: str):

    if not pc.has_index(index_name):
        print(f"Index {index_name} does not exist.")
    else:
        pc.delete_index(index_name)
        print(f"Existing index {index_name} deleted.")


if __name__ == "__main__":
    pass
