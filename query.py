import os
import logging
from dotenv import load_dotenv

# Database & Embeddings
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings

# Observability
from openai import Client
from langsmith.wrappers import wrap_openai
from langsmith import traceable
from langfuse.langchain import CallbackHandler
from langfuse import get_client as get_langfuse_client

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

QDRANT_COLLECTION_NAME = "pdf_tables_collection"
QDRANT_DB_PATH = "./qdrant_data"

# 1. Initialize Dual Observability
# LangSmith for the LLM
openai_client = wrap_openai(Client())
# Langfuse for the Retriever
langfuse_handler = CallbackHandler()

# 2. Connect to the Permanent Local Database
if not os.path.exists(QDRANT_DB_PATH):
    logger.error("Database not found! Please run pipeline.py first.")
    exit(1)

qdrant_client = QdrantClient(path=QDRANT_DB_PATH)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = QdrantVectorStore(
    client=qdrant_client,
    collection_name=QDRANT_COLLECTION_NAME,
    embedding=embeddings,
)

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)

# 3. Define the Traceable Generation Step
@traceable(run_type="chain", name="RAG_Generation_Step") 
def generate_answer(user_query: str, retrieved_docs: list) -> str:
    """Combines retrieved documents into context and generates an answer."""
    
    # Extract markdown text from chunks
    context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    system_prompt = "You are a highly accurate financial analyst. Answer the user's question using ONLY the provided context."
    user_prompt = f"Context:\n{context_text}\n\nQuestion: {user_query}"
    
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    )
    
    return response.choices[0].message.content

# --- Execution ---
if __name__ == "__main__":
    query = "What is the total revenue reported in the Q3 financial table for all the region except Latin America?"
    query = "Tell me about Agentic Workflow Orchestration"
    logger.info(f"Executing query: '{query}'")
    
    try:
        # Step 1: Retrieve with Langfuse Tracing
        logger.info("Retrieving documents...")
        results = retriever.invoke(
            query,
            config={"callbacks": [langfuse_handler]}
        )
        
        # Step 2: Generate with LangSmith Tracing
        logger.info("Generating answer...")
        final_answer = generate_answer(query, results)
        
        print("\n==============================")
        print("🤖 AGENT RESPONSE:")
        print("==============================")
        print(final_answer)
        print("==============================\n")
        
        # Flush observability queues before exiting
        get_langfuse_client().flush()
        qdrant_client.close()
        
    except Exception as e:
        logger.error(f"Query failed: {e}")