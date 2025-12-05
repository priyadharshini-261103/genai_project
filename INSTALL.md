# Installation Guide for Telecom Service Assistant

## Prerequisites

- Python 3.10+ (recommended: Python 3.11)
- pip (latest version)
- Virtual environment (venv)

## Step-by-Step Installation

### 1. Create and Activate Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### 2. Upgrade pip and setuptools

```bash
python -m pip install --upgrade pip setuptools wheel
```

### 3. Install All Dependencies

```bash
pip install -r requirements.txt
```

**Alternative: Install in batches if you encounter conflicts**

```bash
# Core dependencies first
pip install python-dotenv==1.0.1 streamlit==1.29.0

# OpenAI and basic LLM support
pip install openai==1.45.0 tiktoken==0.7.0

# Database layer
pip install sqlalchemy==2.0.23 aiosqlite==0.19.0

# Data validation
pip install pydantic==2.5.2 pydantic-settings==2.1.0

# LangChain ecosystem
pip install langchain==0.2.16 langchain-core==0.2.38 langchain-community==0.2.16
pip install langchain-openai==0.1.25 langchain-chroma==0.1.4 langchain-text-splitters==0.2.4

# Vector database
pip install chromadb==0.4.24

# LlamaIndex
pip install llama-index==0.10.68 llama-index-core==0.10.68
pip install llama-index-embeddings-openai==0.1.11 llama-index-llms-openai==0.1.29
pip install llama-index-vector-stores-chroma==0.1.10

# CrewAI
pip install crewai==0.41.1 crewai-tools==0.4.26

# AutoGen
pip install pyautogen==0.2.32

# Document processing
pip install unstructured==0.15.12 pdfminer.six==20231228 pypdf==4.0.1
```

### 4. Verify Installation

Run the test script to verify everything is working:

```bash
python test_modules.py
```

## Environment Setup

1. **Copy environment template:**
   ```bash
   copy .env.example .env
   ```

2. **Edit `.env` file and add your OpenAI API key:**
   ```
   OPENAI_API_KEY=your_openai_api_key_here
   OPENAI_MODEL=gpt-4o-mini
   ```

## Troubleshooting

### Common Installation Issues

1. **ChromaDB compilation errors:**
   - Ensure you have Microsoft Visual C++ Build Tools installed on Windows
   - Or try: `pip install chromadb --no-build-isolation`

2. **Unstructured dependencies:**
   - If installation fails, try: `pip install unstructured[local-inference]`

3. **SQLite issues:**
   - Ensure you're using Python 3.10+ which has better SQLite support

4. **Memory issues during installation:**
   - Install packages one by one instead of all at once
   - Use: `pip install --no-cache-dir -r requirements.txt`

### Package Conflicts

If you encounter version conflicts:

1. **Create fresh virtual environment:**
   ```bash
   deactivate
   rmdir /s venv  # Windows
   rm -rf venv    # macOS/Linux
   python -m venv venv
   venv\Scripts\activate  # Windows
   ```

2. **Install core packages first, then add others incrementally**

### Verification Commands

```bash
# Check Python version
python --version

# Check installed packages
pip list

# Test specific imports
python -c "import streamlit; print('Streamlit OK')"
python -c "import langchain; print('LangChain OK')"
python -c "import llama_index; print('LlamaIndex OK')"
python -c "import crewai; print('CrewAI OK')"
python -c "import autogen; print('AutoGen OK')"
python -c "import chromadb; print('ChromaDB OK')"
```

## Development Mode

For development with hot reloading:

```bash
pip install -e .
```

For additional development tools:

```bash
pip install pytest black flake8 mypy
```

## Docker Alternative (Optional)

If you prefer containerized deployment:

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

EXPOSE 8501
CMD ["streamlit", "run", "ui/streamlit_app.py"]
```

Build and run:
```bash
docker build -t telecom-assistant .
docker run -p 8501:8501 -e OPENAI_API_KEY=your_key telecom-assistant
```
