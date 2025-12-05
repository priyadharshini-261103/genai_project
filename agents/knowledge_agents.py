"""
Knowledge Retrieval Agents using LlamaIndex RouterQueryEngine.

This module provides knowledge retrieval capabilities for the Telecom Service Assistant
following Section 1.4.5 Technical Documentation Queries (Using LlamaIndex) specification.

Flow:
1. User submits technical documentation query via Streamlit
2. LangGraph classifies it as knowledge_retrieval
3. Query routed to llamaindex_node  
4. RouterQueryEngine determines best source:
   - Vector search for conceptual/procedural "how to" questions
   - SQL for factual data (coverage areas, device compatibility) from telecom.db
   - Hybrid behavior when needed
5. Retrieved information goes back to formulate_response and UI

Features:
- Vector embeddings from network_guide.md, technical_support.md, billing_faq.md, service_plans.md, 5G docs
- RouterQueryEngine with LLMSingleSelector for intelligent routing
- Structured answers with step-by-step instructions and bullet points
"""

import logging
from typing import Optional, List, Dict, Any
from pathlib import Path

# LlamaIndex imports
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings, SQLDatabase
from llama_index.core.query_engine import RouterQueryEngine, NLSQLTableQueryEngine
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import QueryEngineTool
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# Local imports
from config.config import OPENAI_API_KEY, OPENAI_MODEL
from utils.database import get_sqlalchemy_engine

# Define paths
BASE_DIR = Path(__file__).parent.parent
DOCS_DIR = BASE_DIR / "data" / "documents"
DATABASE_PATH = BASE_DIR / "data" / "telecom.db"

# Configure logging
logger = logging.getLogger(__name__)

# Module-level cache for the router engine
_ROUTER_ENGINE: Optional[RouterQueryEngine] = None


def create_knowledge_engine() -> RouterQueryEngine:
    """
    Creates and returns a RouterQueryEngine following project specification Section 1.4.5.
    
    Implements:
    1. Vector search for conceptual/procedural "how to" questions
    2. SQL queries for factual data (coverage areas, device compatibility) from telecom.db
    3. LLMSingleSelector with selector prompt for intelligent routing
    
    Returns:
        RouterQueryEngine: Configured router for technical documentation queries
    """
    global _ROUTER_ENGINE
    
    # Return cached engine if it exists
    if _ROUTER_ENGINE is not None:
        logger.info("Returning cached knowledge router engine")
        return _ROUTER_ENGINE
    
    try:
        logger.info("Creating RouterQueryEngine per project specification Section 1.4.5...")
        
        # Initialize OpenAI LLM and embedding model
        llm = OpenAI(
            model=OPENAI_MODEL,
            temperature=0.1,  # Low temperature for factual accuracy
            api_key=OPENAI_API_KEY
        )
        
        embedding_model = OpenAIEmbedding(
            model="text-embedding-ada-002",
            api_key=OPENAI_API_KEY
        )
        
        # Set global settings for LlamaIndex
        Settings.llm = llm
        Settings.embed_model = embedding_model
        
        # 1. Create Vector Search Query Engine for conceptual/procedural questions
        vector_query_engine = _create_vector_query_engine()
        vector_tool = QueryEngineTool.from_defaults(
            query_engine=vector_query_engine,
            name="vector_knowledge_search",
            description=(
                "Use this for conceptual, procedural, and 'how to' questions about telecom services. "
                "Best for: How to enable VoLTE? APN settings configuration? 5G setup procedures? "
                "Network troubleshooting steps? Service plan features? Technical configuration guides? "
                "Billing FAQ answers? Any question requiring step-by-step instructions or explanations."
            )
        )
        
        # 2. Create SQL Query Engine for factual/structured data
        sql_query_engine = _create_sql_query_engine()
        sql_tool = QueryEngineTool.from_defaults(
            query_engine=sql_query_engine,
            name="sql_telecom_database",
            description=(
                "Use this for factual, data-driven questions requiring specific information "
                "from the telecom database. Best for: Which areas have 5G coverage? "
                "Device compatibility lists? Customer usage statistics? Service plan pricing? "
                "Network tower locations? Coverage areas? Technical specifications? "
                "Specific numeric data or lists from the database."
            )
        )
        
        # 3. Create LLMSingleSelector for intelligent routing
        selector = LLMSingleSelector.from_defaults(
            llm=llm
        )
        
        # 4. Create RouterQueryEngine with intelligent routing
        _ROUTER_ENGINE = RouterQueryEngine(
            selector=selector,
            query_engine_tools=[vector_tool, sql_tool],
            verbose=True
        )
        
        logger.info("RouterQueryEngine created successfully with vector + SQL routing")
        return _ROUTER_ENGINE
        
    except Exception as e:
        logger.error(f"Failed to create RouterQueryEngine: {str(e)}")
        raise RuntimeError(f"Could not initialize knowledge engine: {str(e)}")


def _create_vector_query_engine():
    """Create vector search query engine from documents."""
    try:
        # Load documents from the documents directory
        docs_path = Path(DOCS_DIR)
        if not docs_path.exists():
            raise FileNotFoundError(f"Documents directory not found: {docs_path}")
        
        # Load documents using SimpleDirectoryReader
        reader = SimpleDirectoryReader(
            input_dir=str(docs_path),
            recursive=True,
            filename_as_id=True
        )
        documents = reader.load_data()
        
        if not documents:
            raise ValueError(f"No documents found in {docs_path}")
        
        logger.info(f"Loaded {len(documents)} documents for vector indexing")
        
        # Create vector index
        vector_index = VectorStoreIndex.from_documents(documents)
        
        # Create query engine with appropriate settings
        vector_query_engine = vector_index.as_query_engine(
            similarity_top_k=3,
            response_mode="compact"
        )
        
        return vector_query_engine
        
    except Exception as e:
        logger.error(f"Failed to create vector query engine: {str(e)}")
        raise


def _create_sql_query_engine():
    """Create SQL query engine from telecom database."""
    try:
        # Get SQLAlchemy engine from utils
        engine = get_sqlalchemy_engine()
        
        # Create LlamaIndex SQL database wrapper
        sql_database = SQLDatabase(engine, include_tables=None)
        
        # Create NL-to-SQL query engine
        sql_query_engine = NLSQLTableQueryEngine(
            sql_database=sql_database,
            tables=None,  # Use all tables
            verbose=True
        )
        
        logger.info("SQL query engine created successfully")
        return sql_query_engine
        
    except Exception as e:
        logger.error(f"Failed to create SQL query engine: {str(e)}")
        raise


def process_knowledge_query(query: str) -> str:
    """
    Process a knowledge retrieval query using the RouterQueryEngine.
    
    Args:
        query: Natural language query from the user
        
    Returns:
        str: Clean response string ready for display to user
    """
    try:
        # Ensure router engine exists
        router_engine = create_knowledge_engine()
        
        logger.info(f"Processing knowledge query: {query[:100]}...")
        
        # Query the router engine
        response = router_engine.query(query)
        
        # Extract clean response text
        if hasattr(response, 'response') and response.response:
            answer = str(response.response).strip()
        else:
            answer = str(response).strip()
        
        # Add a helpful prefix if the response seems too technical
        if answer and not answer.startswith(("Here's", "Based on", "According to")):
            if len(answer) > 50:  # Only add prefix for substantial answers
                answer = f"Here's what I found: {answer}"
        
        logger.info("Knowledge query processed successfully")
        return answer if answer else "I couldn't find specific information about that. Please try rephrasing your question or contact support."
        
    except Exception as e:
        logger.error(f"Error processing knowledge query: {str(e)}")
        return (
            "I'm having trouble accessing the knowledge base right now. "
            "Please try again later or contact support for assistance."
        )


def reset_knowledge_engine() -> None:
    """
    Reset the cached knowledge engine (useful for testing or reloading).
    """
    global _ROUTER_ENGINE
    _ROUTER_ENGINE = None
    logger.info("Knowledge engine cache reset")


# Optional: Health check function
def health_check() -> bool:
    """
    Check if the knowledge engine can be created and is working.
    
    Returns:
        bool: True if engine is healthy, False otherwise
    """
    try:
        engine = create_knowledge_engine()
        # Try a simple test query
        test_response = engine.query("What is 5G?")
        return bool(test_response)
    except Exception as e:
        logger.error(f"Knowledge engine health check failed: {str(e)}")
        return False
