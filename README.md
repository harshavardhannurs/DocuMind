# DocuMind

DocuMind is an AI-powered documentation assistant that uses Retrieval-Augmented Generation (RAG) to provide accurate answers based on specific project documentation. It is currently configured to support **PyTorch documentation**.

## Features

-   **RAG-Powered Conversations**: Augments user queries with relevant context from documentation.
-   **Multi-Source Retrieval**: Uses Pinecone as a vector database for efficient semantic search.
-   **Agentic Workflow**: Powered by LangChain agents to intelligently retrieve and synthesize information.
-   **Streamlit UI**: A clean and simple web interface for interacting with the assistant.
-   **Automated Content Extraction**: Uses Tavily to extract clean content from documentation webpages.
-   **Asynchronous Processing**: Leverages Python's `asyncio` for high-performance concurrent content extraction and vector storage.

## Tech Stack

-   **Framework**: [LangChain](https://github.com/langchain-ai/langchain)
-   **Vector Database**: [Pinecone](https://www.pinecone.io/)
-   **Content Extraction**: [Tavily](https://tavily.com/)
-   **Concurrency**: [Python asyncio](https://docs.python.org/3/library/asyncio.html)
-   **Embeddings**: HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`)
-   **LLM**: Qwen 3 (14b) via [Ollama](https://ollama.com/)
-   **UI**: [Streamlit](https://streamlit.io/)

## Limitations

-   **Content Extraction Requirement**: The system relies on a specific documentation format. The target documentation must provide an `llms.txt` file (or a similar registry) that contains direct links to `.md` files for the entire documentation set.
-   **Current Scope**: Presently specialized for PyTorch documentation.

## Getting Started

### Prerequisites

-   Python 3.10+
-   An Ollama instance running `qwen3:14b` (or your preferred model).
-   API keys for Pinecone and Tavily.

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/yourusername/DocuMind.git
    cd DocuMind
    ```

2.  Install dependencies (using `uv` or `pip`):
    ```bash
    uv sync
    # OR
    pip install .
    ```

3.  Configure environment variables in a `.env` file:
    ```env
    PINECONE_API_KEY=your_pinecone_api_key
    PINECONE_INDEX_NAME=your_index_name
    PINECONE_INDEX_NAMESPACE=pytorch
    TAVILY_API_KEY=your_tavily_api_key
    URL=https://path-to-your/llms.txt
    ```

### Usage

#### 1. Ingest Documentation
To crawl and index the documentation into Pinecone (uses `asyncio` for concurrent fetching and storage):
```bash
python src/documind/ingestion.py
```

#### 2. Run the UI
Start the Streamlit application:
```bash
streamlit run main.py
```

## Project Structure

-   `main.py`: Streamlit entry point.
-   `src/documind/`:
    -   `ingestion.py`: Handles fetching, splitting, and storing documentation chunks.
    -   `retrieval.py`: Implements the LangChain agent and retrieval logic.
    -   `manage_vector_db.py`: Utilities for Pinecone index management.
