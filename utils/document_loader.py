"""
Document loading utilities for the Telecom Service Assistant project.
Handles loading markdown documents and building/managing Chroma vector store.
"""

import os
from pathlib import Path
from typing import List, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from langchain_community.document_loaders import TextLoader, DirectoryLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document
    from langchain_openai import OpenAIEmbeddings
    from langchain_chroma import Chroma
except ImportError as e:
    logger.error(f"Required packages not installed: {e}")
    raise ImportError(
        "Missing required packages. Please install: "
        "langchain, langchain-openai, langchain-chroma, chromadb"
    )

from config.config import DOCS_DIR, CHROMA_DIR, OPENAI_API_KEY, OPENAI_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, VECTOR_STORE_COLLECTION


def load_all_documents() -> List[Document]:
    """
    Load all documents from the documents directory.
    Supports .md, .txt, and .pdf files.
    
    Returns:
        List[Document]: List of loaded LangChain documents with metadata
    """
    documents = []
    
    if not DOCS_DIR.exists():
        logger.warning(f"Documents directory does not exist: {DOCS_DIR}")
        return documents
    
    # Supported file extensions
    supported_extensions = [".md", ".txt", ".pdf"]
    
    # Find all supported files
    all_files = []
    for ext in supported_extensions:
        pattern = f"**/*{ext}"
        files = list(DOCS_DIR.rglob(pattern))
        all_files.extend(files)
    
    logger.info(f"Found {len(all_files)} document files in {DOCS_DIR}")
    
    # Load each file
    for file_path in all_files:
        try:
            if file_path.suffix.lower() in [".md", ".txt"]:
                # Use TextLoader for markdown and text files
                loader = TextLoader(str(file_path), encoding="utf-8")
                file_documents = loader.load()
                
                # Set metadata for each document
                for doc in file_documents:
                    doc.metadata.update({
                        "source": str(file_path.relative_to(DOCS_DIR)),
                        "file_path": str(file_path),
                        "file_type": file_path.suffix.lower(),
                        "file_name": file_path.name,
                    })
                
                documents.extend(file_documents)
                logger.info(f"Loaded {len(file_documents)} documents from {file_path.name}")
                
            elif file_path.suffix.lower() == ".pdf":
                # For PDFs, we'll use a simple approach
                # In production, you might want to use PyPDFLoader or UnstructuredPDFLoader
                try:
                    from langchain_community.document_loaders import PyPDFLoader
                    loader = PyPDFLoader(str(file_path))
                    file_documents = loader.load()
                    
                    for doc in file_documents:
                        doc.metadata.update({
                            "source": str(file_path.relative_to(DOCS_DIR)),
                            "file_path": str(file_path),
                            "file_type": file_path.suffix.lower(),
                            "file_name": file_path.name,
                        })
                    
                    documents.extend(file_documents)
                    logger.info(f"Loaded {len(file_documents)} pages from PDF: {file_path.name}")
                    
                except ImportError:
                    logger.warning(f"PyPDFLoader not available, skipping PDF: {file_path.name}")
                    continue
                    
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {str(e)}")
            continue
    
    logger.info(f"Total documents loaded: {len(documents)}")
    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Split documents into smaller chunks for better vector search performance.
    
    Args:
        documents: List of documents to split
        
    Returns:
        List[Document]: List of document chunks
    """
    if not documents:
        return []
    
    # Initialize text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    # Split documents
    split_docs = text_splitter.split_documents(documents)
    
    logger.info(f"Split {len(documents)} documents into {len(split_docs)} chunks")
    return split_docs


def get_openai_embeddings() -> OpenAIEmbeddings:
    """
    Get configured OpenAI embeddings instance.
    
    Returns:
        OpenAIEmbeddings: Configured embeddings model
    """
    return OpenAIEmbeddings(
        openai_api_key=OPENAI_API_KEY,
        model="text-embedding-ada-002",  # Standard embedding model
        chunk_size=1000  # Batch size for embedding requests
    )


def build_or_update_chroma_vectorstore() -> Chroma:
    """
    Build or update the Chroma vector store with documents from the documents directory.
    This will recreate the vector store from scratch each time.
    
    Returns:
        Chroma: The vector store instance
    """
    logger.info("Building Chroma vector store...")
    
    # Load documents
    documents = load_all_documents()
    
    if not documents:
        logger.warning("No documents found to build vector store")
        # Create empty vector store
        embeddings = get_openai_embeddings()
        vectorstore = Chroma(
            collection_name=VECTOR_STORE_COLLECTION,
            embedding_function=embeddings,
            persist_directory=str(CHROMA_DIR)
        )
        return vectorstore
    
    # Split documents into chunks
    split_docs = split_documents(documents)
    
    # Initialize embeddings
    embeddings = get_openai_embeddings()
    
    # Remove existing vector store if it exists
    if CHROMA_DIR.exists():
        import shutil
        shutil.rmtree(CHROMA_DIR)
        logger.info("Removed existing Chroma vector store")
    
    # Create vector store
    vectorstore = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        collection_name=VECTOR_STORE_COLLECTION,
        persist_directory=str(CHROMA_DIR)
    )
    
    logger.info(f"Created Chroma vector store with {len(split_docs)} document chunks")
    return vectorstore


def get_chroma_vectorstore() -> Chroma:
    """
    Get the existing Chroma vector store or build it if it doesn't exist.
    
    Returns:
        Chroma: The vector store instance
    """
    embeddings = get_openai_embeddings()
    
    # Check if Chroma DB exists
    chroma_exists = CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir())
    
    if chroma_exists:
        try:
            # Load existing vector store
            vectorstore = Chroma(
                collection_name=VECTOR_STORE_COLLECTION,
                embedding_function=embeddings,
                persist_directory=str(CHROMA_DIR)
            )
            
            # Test if the vector store is accessible
            # Try to get collection info
            collection = vectorstore._collection
            count = collection.count()
            logger.info(f"Loaded existing Chroma vector store with {count} documents")
            
            return vectorstore
            
        except Exception as e:
            logger.warning(f"Failed to load existing vector store: {str(e)}")
            logger.info("Building new vector store...")
            return build_or_update_chroma_vectorstore()
    
    else:
        logger.info("No existing vector store found. Building new one...")
        return build_or_update_chroma_vectorstore()


def search_documents(query: str, k: int = 5, vectorstore: Optional[Chroma] = None) -> List[Document]:
    """
    Search for relevant documents using similarity search.
    
    Args:
        query: Search query string
        k: Number of documents to return
        vectorstore: Optional existing vector store (will load if not provided)
        
    Returns:
        List[Document]: List of relevant documents
    """
    if vectorstore is None:
        vectorstore = get_chroma_vectorstore()
    
    try:
        results = vectorstore.similarity_search(query, k=k)
        logger.info(f"Found {len(results)} relevant documents for query: '{query[:50]}...'")
        return results
        
    except Exception as e:
        logger.error(f"Error searching documents: {str(e)}")
        return []


def get_vectorstore_stats() -> dict:
    """
    Get statistics about the vector store.
    
    Returns:
        dict: Vector store statistics
    """
    try:
        vectorstore = get_chroma_vectorstore()
        collection = vectorstore._collection
        
        stats = {
            "collection_name": VECTOR_STORE_COLLECTION,
            "document_count": collection.count(),
            "chroma_dir": str(CHROMA_DIR),
            "chroma_exists": CHROMA_DIR.exists(),
            "docs_dir": str(DOCS_DIR),
            "docs_dir_exists": DOCS_DIR.exists(),
        }
        
        # Count source files
        if DOCS_DIR.exists():
            md_files = list(DOCS_DIR.rglob("*.md"))
            txt_files = list(DOCS_DIR.rglob("*.txt"))
            pdf_files = list(DOCS_DIR.rglob("*.pdf"))
            
            stats.update({
                "source_md_files": len(md_files),
                "source_txt_files": len(txt_files),
                "source_pdf_files": len(pdf_files),
                "total_source_files": len(md_files) + len(txt_files) + len(pdf_files)
            })
        
        return stats
        
    except Exception as e:
        return {"error": f"Failed to get vector store stats: {str(e)}"}


def process_and_store_documents(file_paths: List[str]) -> bool:
    """
    Process and store documents from file paths into the vector store.
    
    Args:
        file_paths: List of file paths to process and store
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        documents = []
        
        # Load documents from the provided file paths
        for file_path in file_paths:
            if os.path.exists(file_path):
                try:
                    loader = TextLoader(file_path, encoding="utf-8")
                    file_docs = loader.load()
                    documents.extend(file_docs)
                    logger.info(f"Loaded document: {file_path}")
                except Exception as e:
                    logger.error(f"Failed to load {file_path}: {e}")
            else:
                logger.warning(f"File not found: {file_path}")
        
        if not documents:
            logger.warning("No documents were loaded")
            return False
        
        # Split documents into chunks
        chunks = split_documents(documents)
        logger.info(f"Split {len(documents)} documents into {len(chunks)} chunks")
        
        # Get embeddings
        embeddings = get_openai_embeddings()
        
        # Add to existing vector store or create new one
        try:
            # Try to get existing vectorstore
            vectorstore = get_chroma_vectorstore()
            # Add documents to existing vectorstore
            vectorstore.add_documents(chunks)
            logger.info(f"Added {len(chunks)} chunks to existing vector store")
        except Exception:
            # Create new vectorstore if it doesn't exist
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=str(CHROMA_DIR),
                collection_name=VECTOR_STORE_COLLECTION
            )
            logger.info(f"Created new vector store with {len(chunks)} chunks")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to process and store documents: {e}")
        return False


def get_document_list() -> List[dict]:
    """
    Get a list of documents in the knowledge base.
    
    Returns:
        List[dict]: List of document information
    """
    try:
        # Get documents from the documents directory
        doc_list = []
        
        if DOCS_DIR.exists():
            for file_path in DOCS_DIR.iterdir():
                if file_path.is_file() and file_path.suffix.lower() in ['.txt', '.md', '.pdf']:
                    try:
                        stat = file_path.stat()
                        doc_info = {
                            "Document": file_path.name,
                            "Type": file_path.suffix.upper().replace('.', ''),
                            "Size": f"{stat.st_size // 1024} KB",
                            "Last Modified": f"{stat.st_mtime}",
                            "Status": "Active"
                        }
                        doc_list.append(doc_info)
                    except Exception as e:
                        logger.warning(f"Error getting stats for {file_path}: {e}")
        
        # Try to check vector store status safely
        try:
            # Use a timeout mechanism or simpler check
            if CHROMA_DIR.exists():
                doc_list.append({
                    "Document": "Vector Store Index",
                    "Type": "ChromaDB",
                    "Size": "Vector Database",
                    "Last Modified": "Available",
                    "Status": "Active"
                })
        except Exception as e:
            logger.warning(f"Could not check vector store: {e}")
        
        # If no documents found, return sample structure
        if not doc_list:
            doc_list = [
                {
                    "Document": "Billing FAQs.txt",
                    "Type": "TXT",
                    "Size": "5 KB",
                    "Last Modified": "Recent",
                    "Status": "Available"
                },
                {
                    "Document": "Technical Support Guide.txt",
                    "Type": "TXT", 
                    "Size": "6 KB",
                    "Last Modified": "Recent",
                    "Status": "Available"
                }
            ]
        
        return doc_list
        
    except Exception as e:
        logger.error(f"Failed to get document list: {e}")
        return [
            {
                "Document": "Sample Document",
                "Type": "TXT",
                "Size": "1 KB",
                "Last Modified": "Unknown",
                "Status": "Error"
            }
        ]


if __name__ == "__main__":
    # Test the document loading when run directly
    print("Testing document loading...")
    
    try:
        # Test document loading
        docs = load_all_documents()
        print(f"Loaded {len(docs)} documents")
        
        # Test vector store
        vectorstore = get_chroma_vectorstore()
        print("Vector store ready")
        
        # Get stats
        stats = get_vectorstore_stats()
        print("Vector store statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
            
        # Test search
        if docs:
            results = search_documents("billing", k=2, vectorstore=vectorstore)
            print(f"Test search returned {len(results)} results")
            
    except Exception as e:
        print(f"Document loading test failed: {e}")
