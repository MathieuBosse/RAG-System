# RAG System Utilities

A comprehensive Python module for implementing Retrieval-Augmented Generation (RAG) systems with Google Cloud Storage integration, vector indexing, and real-time file monitoring.

## Features

- Document loading from GCS with multi-format support
- Vector index management for global and user-specific data
- Asynchronous file operations and real-time synchronization
- Pub/Sub integration for automatic index updates
- Modular architecture with clean separation of concerns

## Skills Demonstrated

- Cloud infrastructure integration (Google Cloud Storage, Pub/Sub)
- Vector database operations (LlamaIndex, embeddings)
- Asynchronous programming and concurrent operations
- File system monitoring and event-driven architecture
- Error handling and robust system design
- Scalable architecture for multi-user applications

## Supported File Formats

- PDF documents
- Word documents (.docx)
- CSV files
- Jupyter notebooks (.ipynb)
- Plain text files

## Usage

```python
from rag_utils import load_or_create_global_index, load_or_create_user_index, GCSFileWatcher

# Initialize global index
global_index = load_or_create_global_index("bucket_name", "index_prefix", credentials)

# Create user-specific index
user_index = load_or_create_user_index("user123", "bucket_name", "index_prefix", credentials)

# Set up file watcher for automatic updates
watcher = GCSFileWatcher(global_index, {"user123": user_index}, "bucket_name", credentials)
watcher.start()

# Query the index
query_engine = global_index.as_query_engine()
response = query_engine.query("What is machine learning?")
```

## Dependencies

```
llama-index>=0.9.0
langchain-huggingface>=0.0.3
gcsfs>=2023.6.0
google-cloud-pubsub>=2.18.0
google-auth>=2.17.0
sentence-transformers>=2.2.0
```

## Installation

```bash
pip install llama-index langchain-huggingface gcsfs google-cloud-pubsub google-auth sentence-transformers
```

## Architecture

### Global Index
- Stores company-wide documents and knowledge
- Accessible to all users
- Persisted in `gs://bucket/index_storage/global/`

### User Indices
- Individual user document collections
- Private data storage per user
- Persisted in `gs://bucket/index_storage/users/{user_id}/`

### File Watcher
- Monitors GCS bucket changes via Pub/Sub
- Automatically updates indices when files are added/removed
- Real-time synchronization

## API Reference

### Core Functions

#### `load_or_create_global_index(bucket, index_prefix, creds)`
Load or create the global document index.

#### `load_or_create_user_index(user_id, bucket, index_prefix, creds)`
Load or create a user-specific document index.

#### `add_file_to_index(file_path, index, bucket, creds, persist_dir)`
Add a file from GCS to the specified index.

#### `remove_file_from_index(file_path, index, bucket, persist_dir)`
Remove a file from the specified index.

### Classes

#### `GCSFileWatcher(global_index, user_indices, bucket, creds)`
File watcher class for automatic index updates.

- `start()`: Begin monitoring for file changes
- `callback(message)`: Handle Pub/Sub messages

## Configuration

Set the following environment variables:

- `GCS_PROJECT_ID`: Google Cloud Project ID
- `PUBSUB_SUBSCRIPTION`: Pub/Sub subscription name
- `HF_HOME`: HuggingFace cache directory (optional)

## Security Considerations

- Credentials are passed securely through service account keys
- File access is controlled through GCS permissions
- User data is isolated in separate indices
- Sensitive configuration is externalized