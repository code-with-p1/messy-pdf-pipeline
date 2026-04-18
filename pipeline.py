import os
import logging
from typing import List
from dotenv import load_dotenv

from llama_cloud import LlamaCloud
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

PDF_FILE_PATH = "./messy_financial_report.pdf"
QDRANT_COLLECTION_NAME = "pdf_tables_collection"
QDRANT_DB_PATH = "./qdrant_data" # <-- NEW: Local disk storage path

class PDFIngestionPipeline:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.qdrant_client = QdrantClient(path=QDRANT_DB_PATH) 

    def parse_pdf_to_markdown(self, file_path: str) -> str:
        logger.info(f"Starting vision parsing for {file_path}...")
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
        logger.info("Starting structural chunking...")
        headers_to_split_on = [("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")]
        markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on, strip_headers=False)
        header_splits = markdown_splitter.split_text(markdown_text)

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""])
        final_chunks = text_splitter.split_documents(header_splits)
        logger.info(f"Created {len(final_chunks)} semantic chunks.")
        return final_chunks

    def ingest_to_qdrant(self, chunks: List[Document]):
        logger.info("Ingesting chunks into local Qdrant database...")
        
        # Check if collection exists to avoid overwriting data unnecessarily
        if not self.qdrant_client.collection_exists(QDRANT_COLLECTION_NAME):
            self.qdrant_client.create_collection(
                collection_name=QDRANT_COLLECTION_NAME,
                vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
            )

        self.vector_store = QdrantVectorStore(
            client=self.qdrant_client,
            collection_name=QDRANT_COLLECTION_NAME,
            embedding=self.embeddings,
        )
        self.vector_store.add_documents(chunks)
        logger.info(f"Ingestion complete! Data saved permanently to {QDRANT_DB_PATH}/")

if __name__ == "__main__":
    if not os.path.exists(PDF_FILE_PATH):
        logger.error(f"Please place a PDF named {PDF_FILE_PATH} in the directory.")
        exit(1)

    pipeline = PDFIngestionPipeline()
    try:
        print("\n=== Pipeline Started ===")
        raw_markdown = pipeline.parse_pdf_to_markdown(PDF_FILE_PATH)
        processed_chunks = pipeline.chunk_markdown(raw_markdown)
        pipeline.ingest_to_qdrant(processed_chunks)
        pipeline.qdrant_client.close()
        print("\n=== Pipeline Completed ===")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")