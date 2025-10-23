"""
RAG (Retrieval-Augmented Generation) System

A streamlined implementation of a RAG system demonstrating cloud-based
document indexing and retrieval capabilities.

Features:
- Cloud storage integration for document management
- Vector indexing with embeddings
- Multi-user index support
- Document loading and processing

Skills Demonstrated:
- Cloud infrastructure integration
- Vector database operations
- Document processing and indexing
- Scalable system architecture

Usage:
```python
from rag_utils import RAGSystem

# Initialize RAG system
rag = RAGSystem(bucket_name="my-bucket", credentials=creds)

# Load documents from cloud storage
documents = rag.load_documents_from_gcs("my-bucket", "user123")

# Create index from documents
index = rag.create_index_from_documents(documents)

# Query the index
results = rag.query_index(index, "What is AI?")
```
"""

import os
import datetime
from typing import Optional, Dict, Any, List

from llama_index.core import VectorStoreIndex, Document
from langchain_huggingface import HuggingFaceEmbeddings
from llama_index.core import Settings
import logging

# Configure logging
logger = logging.getLogger(__name__)

class RAGSystem:
    """
    RAG System for document indexing and retrieval.
    """

    def __init__(self, bucket_name: str, credentials: Dict[str, Any]):
        """
        Initialize RAG system with cloud storage.

        Args:
            bucket_name: Cloud storage bucket name
            credentials: Authentication credentials
        """
        self.bucket = bucket_name
        self.credentials = credentials

        # Configure embeddings
        Settings.embed_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    def load_documents_from_gcs(self, bucket: str, user_id: str) -> List[Document]:
        """
        Load documents from Google Cloud Storage for a specific user.

        Args:
            bucket: GCS bucket name
            user_id: User identifier for document isolation

        Returns:
            List of loaded documents
        """
        try:
            # Import GCS filesystem
            from gcsfs import GCSFileSystem

            # Initialize GCS filesystem
            fs = GCSFileSystem(project=os.environ.get("GCS_PROJECT_ID"), token=self.credentials)

            # Define user document prefix
            prefix = f"rag_data/users/{user_id}/"

            logger.info(f"Loading documents from gs://{bucket}/{prefix}")

            # List files in user directory
            file_paths = fs.ls(f"{bucket}/{prefix}")

            documents = []

            for file_path in file_paths:
                # Skip directories and hidden files
                if file_path.endswith('/') or file_path.split('/')[-1].startswith('.'):
                    continue

                try:
                    # Read file content
                    with fs.open(file_path, 'rb') as f:
                        content = f.read()

                    # Extract file key for metadata
                    file_key = file_path.replace(f"{bucket}/", "")

                    # Create document with metadata
                    doc = Document(
                        text=content.decode('utf-8', errors='ignore'),
                        metadata={
                            "file_path": file_key,
                            "file_type": os.path.splitext(file_key)[1].lower(),
                            "user_id": user_id,
                            "bucket": bucket,
                            "added_at": datetime.datetime.now().isoformat()
                        }
                    )

                    documents.append(doc)
                    logger.info(f"Loaded document: {file_key}")

                except Exception as e:
                    logger.error(f"Error loading {file_path}: {str(e)}")
                    continue

            logger.info(f"Successfully loaded {len(documents)} documents for user {user_id}")
            return documents

        except Exception as e:
            logger.error(f"Error loading documents from GCS: {str(e)}")
            return []

    def create_index_from_documents(self, documents: List[Document]) -> Optional[VectorStoreIndex]:
        """
        Create a vector index from a list of documents.

        Args:
            documents: List of documents to index

        Returns:
            Vector index or None if error
        """
        try:
            if not documents:
                logger.warning("No documents provided for indexing")
                return None

            logger.info(f"Creating index from {len(documents)} documents")

            # Create vector index
            index = VectorStoreIndex.from_documents(documents)

            logger.info("Index created successfully")
            return index

        except Exception as e:
            logger.error(f"Error creating index: {str(e)}")
            return None

    def add_document_to_index(self, index: VectorStoreIndex, document: Document) -> bool:
        """
        Add a single document to an existing index.

        Args:
            index: Vector index to update
            document: Document to add

        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Adding document to index: {document.metadata.get('file_path', 'unknown')}")

            # Insert document into index
            index.insert(document)

            logger.info("Document added successfully")
            return True

        except Exception as e:
            logger.error(f"Error adding document to index: {str(e)}")
            return False

    def query_index(self, index: VectorStoreIndex, query: str, top_k: int = 3) -> Optional[str]:
        """
        Query the vector index for relevant documents.

        Args:
            index: Vector index to query
            query: Search query string
            top_k: Number of top results to return

        Returns:
            Query response as string or None if error
        """
        try:
            logger.info(f"Querying index with: '{query}'")

            # Create query engine
            query_engine = index.as_query_engine(similarity_top_k=top_k)

            # Execute query
            response = query_engine.query(query)

            result = str(response)
            logger.info(f"Query completed, response length: {len(result)}")
            return result

        except Exception as e:
            logger.error(f"Error querying index: {str(e)}")
            return None

    def save_index(self, index: VectorStoreIndex, persist_dir: str) -> bool:
        """
        Save index to persistent storage.

        Args:
            index: Vector index to save
            persist_dir: Directory to save index

        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Saving index to {persist_dir}")

            # Create storage context
            from llama_index.core import StorageContext
            from gcsfs import GCSFileSystem

            fs = GCSFileSystem(project=os.environ.get("GCS_PROJECT_ID"), token=self.credentials)
            storage_context = StorageContext.from_defaults(fs=fs)

            # Persist index
            storage_context.persist(persist_dir=persist_dir)

            logger.info("Index saved successfully")
            return True

        except Exception as e:
            logger.error(f"Error saving index: {str(e)}")
            return False

# Convenience functions
def create_rag_system(bucket_name: str, credentials: Dict[str, Any]) -> RAGSystem:
    """
    Create and initialize a RAG system instance.

    Args:
        bucket_name: Cloud storage bucket name
        credentials: Authentication credentials

    Returns:
        Initialized RAG system
    """
    return RAGSystem(bucket_name, credentials)