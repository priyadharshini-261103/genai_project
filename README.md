# Telecom Service Assistant

A comprehensive AI-powered customer service assistant for telecom companies, built with Python, LangChain, and multiple AI frameworks.

## Project Structure

```
telecom_assistant/
├── app.py                      # Main application entry point
├── requirements.txt            # Python dependencies
├── .env.example               # Environment variables template
├── test_modules.py            # Test script for core modules
├── data/
│   ├── telecom.db            # SQLite database with telecom data
│   └── documents/            # Knowledge base documents (markdown)
│       ├── service_plans.md
│       ├── network_guide.md
│       ├── billing_faq.md
│       ├── technical_support.md
│       └── troubleshooting_guide.md
├── config/
│   ├── __init__.py
│   └── config.py             # Central configuration management
├── agents/
│   ├── __init__.py
│   ├── billing_agents.py     # Billing and payment agents
│   ├── network_agents.py     # Network troubleshooting agents
│   ├── service_agents.py     # Service recommendation agents
│   └── knowledge_agents.py   # Knowledge base agents
├── orchestration/
│   ├── __init__.py
│   ├── graph.py             # Agent orchestration graph
│   └── state.py             # Shared state management
├── ui/
│   ├── __init__.py
│   └── streamlit_app.py     # Web interface
├── utils/
│   ├── __init__.py
│   ├── database.py          # Database utilities
│   └── document_loader.py   # Document loading and vector store
└── chroma_db/               # Vector store persistence (auto-created)
```

## Setup Instructions

### 1. Install Dependencies

```bash
# Using pip
pip install -r requirements.txt

# Or using poetry (recommended)
poetry install
```

### 2. Environment Configuration

1. Copy the environment template:
   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and add your OpenAI API key:
   ```
   OPENAI_API_KEY=your_openai_api_key_here
   OPENAI_MODEL=gpt-4o-mini
   ```

### 3. Test the Setup

Run the test script to verify everything is working:

```bash
python test_modules.py
```

This will test:
- Configuration loading
- Database connectivity
- Document loading
- Vector store setup (requires OpenAI API key)

## Core Modules

### Configuration (`config/config.py`)

Centralized configuration management with:
- Automatic directory creation
- Environment variable loading
- Path management
- OpenAI API validation

### Database Utilities (`utils/database.py`)

SQLite database integration with:
- SQLAlchemy engine management
- LangChain SQLDatabase wrapper
- Connection testing
- Database statistics

### Document Loader (`utils/document_loader.py`)

Knowledge base management with:
- Markdown/text/PDF document loading
- ChromaDB vector store
- OpenAI embeddings
- Document chunking and search

## Database Schema

The `telecom.db` contains 13 tables:

- **customers** - Customer profiles and accounts
- **service_plans** - Available service plans
- **network_incidents** - Service outages and issues
- **support_tickets** - Customer support history
- **customer_usage** - Usage and billing data
- **service_areas** - Geographic coverage
- **cell_towers** - Network infrastructure
- **tower_technologies** - 4G/5G technology specs
- **coverage_quality** - Signal quality metrics
- **transportation_routes** - Mobile coverage
- **building_types** - Signal penetration data
- **common_network_issues** - Known problems/solutions
- **device_compatibility** - Device-specific settings

## Knowledge Base

Markdown documents containing:

- **service_plans.md** - Plan descriptions and pricing
- **network_guide.md** - 5G deployment and coverage
- **billing_faq.md** - Billing and payment information
- **technical_support.md** - Account and device configuration
- **troubleshooting_guide.md** - Network issue resolution

## Usage Examples

### Basic Configuration
```python
from config.config import DB_PATH, DOCS_DIR, OPENAI_MODEL
print(f"Database: {DB_PATH}")
print(f"Documents: {DOCS_DIR}")
```

### Database Operations
```python
from utils.database import get_langchain_sqldatabase, test_connection

# Test connection
if test_connection():
    db = get_langchain_sqldatabase()
    # Use with LangChain agents
```

### Document Search
```python
from utils.document_loader import get_chroma_vectorstore, search_documents

vectorstore = get_chroma_vectorstore()
results = search_documents("5G coverage", k=3)
for doc in results:
    print(doc.page_content[:200])
```

## Development

### Running Tests
```bash
python test_modules.py
```

### Adding New Documents
1. Place documents in `data/documents/`
2. Rebuild vector store:
   ```python
   from utils.document_loader import build_or_update_chroma_vectorstore
   vectorstore = build_or_update_chroma_vectorstore()
   ```

### Database Queries
```python
from utils.database import execute_query
results = execute_query("SELECT * FROM customers LIMIT 5")
```

## Next Steps

After setting up the core modules, you can:

1. Implement specific agents in the `agents/` directory
2. Create the orchestration graph in `orchestration/graph.py`
3. Build the Streamlit interface in `ui/streamlit_app.py`
4. Add the main application logic in `app.py`

The core utilities provide a solid foundation for building sophisticated AI agents that can:
- Query the database for customer and network information
- Search the knowledge base for relevant documentation
- Combine structured and unstructured data for intelligent responses

## Troubleshooting

### Common Issues

1. **Import errors**: Ensure all dependencies are installed
2. **Database connection**: Check that `telecom.db` exists in `data/`
3. **Vector store errors**: Verify OpenAI API key is set correctly
4. **Missing directories**: Run the test script to auto-create directories

### Getting Help

Run the test script for diagnostic information:
```bash
python test_modules.py
```

The script will identify specific issues and provide guidance on resolution.
