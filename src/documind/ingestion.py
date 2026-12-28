import asyncio
import os
import re

from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()
from typing import Any, Dict, List

import manage_vector_db as vb
import requests
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyExtract
from langchain_text_splitters import RecursiveCharacterTextSplitter

pc = Pinecone()

url = os.getenv("URL")

t_extract = TavilyExtract(tavily_api_key=os.getenv("TAVILY_API_KEY"))

index = pc.Index(str(os.getenv("PINECONE_INDEX_NAME")))

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = PineconeVectorStore(
    index=index,
    embedding=embeddings,
    namespace=str(os.getenv("PINECONE_INDEX_NAMESPACE")),
)


def get_documentation_urls(url: str) -> List[str]:

    content = requests.get(url).text
    pattern = re.compile(r"https://[^\s()<>\[\]]+\.md")

    urls = pattern.findall(content)
    return urls


def chunk_urls(urls: List[str], batch_size: int = 20) -> List[List[str]]:

    if batch_size <= 0:
        raise ValueError("Batch size must be a positive integer.")

    return [urls[i : i + batch_size] for i in range(0, len(urls), batch_size)]


def chunk_docs(docs: List[Document], batch_size: int = 20) -> List[List[Document]]:
    if batch_size <= 0:
        raise ValueError("Batch size must be a positive integer.")

    return [docs[i : i + batch_size] for i in range(0, len(docs), batch_size)]


async def orchestrate_fetch(
    batches: List[List[str]], max_concurrency: int = 3
) -> List[Document]:

    if max_concurrency <= 0:
        raise ValueError("max_concurrency must be positive.")

    results: List[Document] = []

    semaphore = asyncio.Semaphore(max_concurrency)

    async def fetch_content(batch_num: int, batch: List[str]) -> List[Dict[str, Any]]:

        async with semaphore:

            print(f"Fetching batch: {batch_num + 1}")

            result = await t_extract.ainvoke({"urls": batch})

            return result.get("results") or []

    coros = [fetch_content(i, batch) for i, batch in enumerate(batches)]

    print("=" * 20, "Fetching contents", "=" * 20)

    batch_results = await asyncio.gather(*coros, return_exceptions=True)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )

    for i, batch_result in enumerate(batch_results):

        if isinstance(batch_result, Exception):
            print(f"Error fetching batch {i + 1}: {batch_result!r}")
            continue

        documents = [
            Document(
                page_content=r["raw_content"],
                metadata={"source": r.get("url", "")},
            )
            for r in batch_result
            if r.get("raw_content", "").strip()
        ]

        split_docs = text_splitter.split_documents(documents)

        print(
            f"Batch {i + 1}: "
            f"{len(documents)} pages converted into "
            f"{len(split_docs)} chunks."
        )

        results.extend(split_docs)

    print(f"Total document chunks fetched: {len(results)}")

    return results


async def orchestrate_store(
    documents: List[Document], batch_size: int = 20, max_concurrency: int = 3
) -> List[str]:

    print()

    if batch_size <= 0 or max_concurrency <= 0:
        raise ValueError("batch_size and max_concurrency must be positive.")

    semaphore = asyncio.Semaphore(max_concurrency)

    async def add(batch: List[Document]) -> List[str]:
        async with semaphore:
            return await asyncio.to_thread(vector_store.add_documents, batch)

    batches = chunk_docs(documents, batch_size)

    print("=" * 20, "Storing documents", "=" * 20)

    batch_ids = await asyncio.gather(
        *(add(batch) for batch in batches), return_exceptions=True
    )

    ids = []

    for i, result in enumerate(batch_ids, 1):

        if isinstance(result, Exception):
            print(f"Error adding batch {i}: {result!r}")
            continue

        ids.extend(result)

    print(f"Total documents stored: {len(ids)}")

    return ids


async def main():

    urls = get_documentation_urls(str(url))

    url_batches = chunk_urls(urls)

    documents = await orchestrate_fetch(url_batches)

    if not documents:
        raise RuntimeError("No documents fetched")

    ids = await orchestrate_store(documents)


if __name__ == "__main__":

    index_name = str(os.getenv("PINECONE_INDEX_NAME"))

    if pc.has_index(index_name):
        vb.delete_index(index_name)

    vb.create_index(index_name, dimension=384)

    asyncio.run(main())
