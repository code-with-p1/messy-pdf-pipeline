import os
from openai import Client
from langsmith.wrappers import wrap_openai
from langsmith import traceable
import logging
from typing import List
from dotenv import load_dotenv

# Parsing and Chunking
from llama_cloud import LlamaCloud
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Vector Store and Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

# Resilience and Observability
from tenacity import retry, stop_after_attempt, wait_exponential
from langfuse.langchain import CallbackHandler
from langfuse import get_client

# Setup basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

client = wrap_openai(Client())

# --- Configuration ---
PDF_FILE_PATH = "./messy_financial_report.pdf"
QDRANT_COLLECTION_NAME = "pdf_tables_collection"

# 2. Define the traceable generation function
@traceable(run_type="chain", name="RAG_Generation_Step") 
def generate_answer(user_query: str, retrieved_docs: list) -> str:
    """Combines retrieved documents into context and generates an answer."""
    
    # Extract the clean markdown text from the retrieved Document objects
    context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    system_prompt = "You are a financial analyst. Answer the user's question using ONLY the provided context."
    user_prompt = f"Context:\n{context_text}\n\nQuestion: {user_query}"
    
    # Auto-traced LLM call
    response = client.chat.completions.create(
        model="gpt-4o-mini", # Standardizing to the newer model
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    )
    
    return response.choices[0].message.content

class PDFIngestionPipeline:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        # In production, connect to your Qdrant Docker container: QdrantClient(url="http://localhost:6333")
        self.qdrant_client = QdrantClient(location=":memory:") 
        self.langfuse_handler = CallbackHandler()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def parse_pdf_to_markdown(self, file_path: str) -> str:
        """Uses vision models to convert PDF (and its tables) into clean Markdown."""
        logger.info(f"Starting vision parsing for {file_path}. This may take a moment...")
        
        client = LlamaCloud(api_key=os.environ.get("LLAMA_CLOUD_API_KEY"))
        
        result = client.parsing.parse(
            upload_file=file_path,
            tier="agentic",
            version="latest",
            expand=["markdown_full"] 
        )
        
        logger.info("Successfully parsed PDF to Markdown.")
        return result.markdown_full

    def chunk_markdown(self, markdown_text: str) -> List[Document]:
        """Chunks the document semantically based on Markdown headers."""
        logger.info("Starting structural chunking...")
        
        # 1. Split by headers to keep sections together
        headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on,
            strip_headers=False # Keep headers in the text so the LLM knows the context
        )
        header_splits = markdown_splitter.split_text(markdown_text)

        # 2. For sections that are still too long, split by character, 
        # but prioritize keeping tables and paragraphs intact.
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""] 
        )
        
        final_chunks = text_splitter.split_documents(header_splits)
        logger.info(f"Created {len(final_chunks)} semantic chunks.")
        return final_chunks

    def ingest_to_qdrant(self, chunks: List[Document]):
        """Loads the chunks into the Vector DB."""
        logger.info("Ingesting chunks into Qdrant...")
        
        # Ensure collection exists
        if not self.qdrant_client.collection_exists(QDRANT_COLLECTION_NAME):
            self.qdrant_client.create_collection(
                collection_name=QDRANT_COLLECTION_NAME,
                vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
            )

        # Load documents into the vector store
        self.vector_store = QdrantVectorStore(
            client=self.qdrant_client,
            collection_name=QDRANT_COLLECTION_NAME,
            embedding=self.embeddings,
        )
        self.vector_store.add_documents(chunks)
        logger.info("Ingestion complete.")

    def get_retriever(self):
        """Returns a configured retriever with observability."""
        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

# --- Execution ---
if __name__ == "__main__":
    # Create a dummy PDF if you don't have one to test the pipeline flow
    if not os.path.exists(PDF_FILE_PATH):
        logger.error(f"Please place a PDF named {PDF_FILE_PATH} in the directory.")
        exit(1)

    pipeline = PDFIngestionPipeline()
    
    try:
        # 1. Extract
        raw_markdown = pipeline.parse_pdf_to_markdown(PDF_FILE_PATH)
        
        # 2. Transform
        processed_chunks = pipeline.chunk_markdown(raw_markdown)
        
        # 3. Load
        pipeline.ingest_to_qdrant(processed_chunks)
        
        # 4. Retrieve (Test the pipeline)
        retriever = pipeline.get_retriever()
        query = "What is the total revenue reported in the Q3 financial table?"
        
        logger.info(f"Testing retrieval for query: '{query}'")
        
        # Pass the Langfuse handler to observe the retrieval performance
        results = retriever.invoke(
            query,
            config={"callbacks": [pipeline.langfuse_handler]}
        )

        # 3. Call the new LangSmith-traced generation function
        final_answer = generate_answer(query, results)

        print("\n=== Final Agent Answer ===")
        print(final_answer)
        
        # for i, doc in enumerate(results):
        #     print(f"\n--- Result {i+1} (Headers: {doc.metadata}) ---")
        #     print(doc.page_content[:250] + "...\n")
            
        get_client().flush()

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")