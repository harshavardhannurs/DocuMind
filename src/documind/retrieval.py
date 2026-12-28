from typing import Tuple, List

from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from dotenv import load_dotenv
load_dotenv()
from pinecone import Pinecone
import os

pc = Pinecone(api_key=str(os.getenv("PINECONE_API_KEY")))
index = pc.Index(str(os.getenv("PINECONE_INDEX_NAME")))
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = PineconeVectorStore(
    index=index,
    embedding=embeddings,
    namespace=str(os.getenv("PINECONE_INDEX_NAMESPACE")),
)


@tool(response_format="content_and_artifact")
def document_retriever(query: str) -> Tuple[str, List[Document]]:

    """
    A tool to retrieve relevant documentations for a given query.

    Args:
        The query to search for.
    """

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 5
        }
    )

    documents = retriever.invoke(query)

    response = "\n\n".join([f"Source:{doc.metadata.get("source", "UNKNOWN")} \n Content:{doc.page_content}" for doc in documents])

    return response, documents

def run_agent(query: str):

    tools_dict = {"document_retriever": document_retriever}

    model = init_chat_model(model="qwen3:14b", model_provider="ollama")

    model = model.bind_tools([document_retriever])

    messages: List[SystemMessage | HumanMessage | AIMessage | ToolMessage] = [
        SystemMessage(content="""You are a helpful assistant which takes in the user query and return the answer using the relevant documentations
          You have access to the tool that retrieves relevant documentation.
          Use the tool before answering.
          Always cite the resources you use in your answers.
          If you cannot find the answer in the documentation, use your own knowledge to answer the question and cite the sources as "Pre-trained LLM knowledge".
        """),
        HumanMessage(content=query)
    ]

    MAX_ITERATIONS = 10

    for iteration in range(1, MAX_ITERATIONS + 1):

        print(f"\n-----Iteration {iteration}-----")

        # --------THOUGHT---------

        ai_message = model.invoke(
            messages
        )

        tool_calls = ai_message.tool_calls

        # --------FINAL ANSWER -------------
        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content, messages
        # --------EXIT----------------

        # --------ACTION---------

        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args")
        tool_call_id = tool_call.get("id")

        tool_to_use = tools_dict.get(tool_name)

        if tool_to_use is None:
            raise ValueError(f"Tool {tool_name} not found in the tools dictionary.")

        content, artifacts = tool_to_use.func(**tool_args)

        print(f"[Tool Result] {content}")

        # --------OBSERVATION AND REFLECTION---------

        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(content), tool_call_id=tool_call_id, artifact=artifacts)
        )


    print(f"ERROR: Agent did not converge after {MAX_ITERATIONS} iterations.")
    return None, None

def query_llm(query: str):

    response, messages = run_agent(query)

    sources = []

    for message in messages:
        if isinstance(message, ToolMessage) and hasattr(message, "artifact"):
            if isinstance(message.artifact, list):
                sources.extend(message.artifact)

    sources = [doc.metadata.get("source") for doc in sources if doc.metadata.get("source")]

    return response, sources

if __name__ == "__main__":

    pass



