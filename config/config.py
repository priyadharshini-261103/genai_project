"""
Configuration module for the Telecom Service Assistant project.
Handles environment variables, paths, and directory setup.
"""

import os
from pathlib import Path
from typing import Optional

# Disable ChromaDB telemetry to prevent hanging
os.environ["ANONYMIZED_TELEMETRY"] = "False"

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


# Detect the base directory (project root)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "telecom.db"
DOCS_DIR = DATA_DIR / "documents"
CHROMA_DIR = BASE_DIR / "chroma_db"

# Load environment variables from .env file if it exists
_env_file = BASE_DIR / ".env"
if load_dotenv is not None and _env_file.exists():
    load_dotenv(_env_file)

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Validate required environment variables
if not OPENAI_API_KEY:
    raise ValueError(
        "OPENAI_API_KEY environment variable is required. "
        "Please set it in your environment or create a .env file in the project root with: "
        "OPENAI_API_KEY=your_api_key_here"
    )

# Additional configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
VECTOR_STORE_COLLECTION = os.getenv("VECTOR_STORE_COLLECTION", "telecom_docs")


def ensure_directories() -> None:
    """
    Create necessary directories if they don't exist.
    Called automatically when the module is imported.
    """
    directories = [DATA_DIR, DOCS_DIR, CHROMA_DIR]
    for directory in directories:
        if not directory.exists():
            directory.mkdir(parents=True, exist_ok=True)
            print(f"Created directory: {directory}")


def get_project_info() -> dict:
    """
    Get project configuration information.
    
    Returns:
        dict: Configuration details for debugging/logging
    """
    return {
        "base_dir": str(BASE_DIR),
        "data_dir": str(DATA_DIR),
        "db_path": str(DB_PATH),
        "docs_dir": str(DOCS_DIR),
        "chroma_dir": str(CHROMA_DIR),
        "openai_model": OPENAI_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "vector_store_collection": VECTOR_STORE_COLLECTION,
        "has_openai_key": bool(OPENAI_API_KEY),
        "db_exists": DB_PATH.exists(),
        "docs_dir_exists": DOCS_DIR.exists(),
        "chroma_dir_exists": CHROMA_DIR.exists(),
    }


# Ensure directories exist when module is imported
ensure_directories()
