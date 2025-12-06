# Personal RAG (Retrieval-Augmented Generation) System

A comprehensive Retrieval-Augmented Generation system that vectorizes and intelligently queries personal documents, YouTube history, and Deloitte project data using advanced AI.

## 🎯 Project Overview

This system converts your personal data into searchable vector embeddings, then uses a sophisticated two-stage retrieval process combined with an AI agent (Gemini 2.5 Flash) to answer questions about your data with high accuracy and context awareness.

### Key Features

- 📄 **Multi-format Document Processing**: Text files, CSV data, HTML watch history
- 🧠 **Advanced Vector Search**: Using BGE-M3 multilingual embeddings
- 🎯 **Two-Stage Retrieval**: Fast initial search + precise cross-encoder re-ranking
- 🤖 **AI-Powered Agent**: Context-aware responses using Gemini 2.5 Flash
- 📺 **YouTube Analytics**: Search through your watch history and comments
- ⚡ **Batch Processing**: Optimized encoding with configurable batch sizes

---

## 📁 Project Structure


personal-rag-system/
│
├── main.py                    # Main script to vectorize all data sources
├── Vectorizer.py             # Core vectorization engine (DocumentVectorizer class)
├── query_rag.py               # Query interface with two-stage retrieval
├── context.py                # System prompts and context for Gemini LLM
├── agents.py                 # AI agent framework and conversation management
│
├── .env                      # Environment variables (API keys) - NOT IN GIT
├── .env.example              # Template for environment setup
├── .gitignore                # Git ignore rules
├── requirements.txt          # Python dependencies
├── README.md                 # This file
│
├── Documents/                # Your personal documents - NOT IN GIT
│   ├── *.txt                 # Text files to vectorize
│
├── Google Takeout/           # YouTube data export - NOT IN GIT
│   └── Youtube/
│       ├── comments/         # Your YouTube comments
│       │   └── *.csv
│       └── history/          # Watch history
│           └── watch-history.html
│
├── Vectorized Database/      # Generated vector embeddings - NOT IN GIT
│   ├── vector_db.pkl         # Pickled vector database
│   └── file_metadata.json    # File processing metadata
│
├── Output.md                 # Generated AI responses - NOT IN GIT
└── retrieved_context.md      # Retrieved context chunks - NOT IN GIT

---

## 🔧 Core Components

### 1. **`Vectorizer.py`** - Vectorization Engine

The heart of the system. Contains the `DocumentVectorizer` class with methods for:

**Text Processing:**
- `chunk_text()` - Splits text into overlapping chunks (default: 300 chars, 50 overlap)
- `vectorize_file()` - Processes single .txt files
- `vectorize_multiple_files()` - Batch processes multiple files

**YouTube Data Processing:**
- `vectorize_youtube_comments()` - Processes YouTube comment CSV files
- `vectorize_youtube_watch_history()` - Parses HTML watch history with video titles, channels, timestamps
- `vectorize_youtube_folder()` - Processes entire YouTube Takeout export

**Database Management:**
- `_load_database()` / `_save_database()` - Persistent vector storage
- `_get_file_hash()` - Tracks file modifications
- `_should_process()` - Skips already-processed files
- `get_database_info()` - Shows database statistics

**Optimization Features:**
- Batch encoding (configurable batch size, default 32-40)
- File hash tracking to avoid re-processing unchanged files
- Progress bars for long operations

---

### 2. **`main.py`** - Orchestration Script

Main entry point that coordinates vectorization of all data sources:

Processes in order:
1. Documents/*.txt files
2. Google Takeout/Youtube/ (comments + watch history)

Workflow:

Initialize DocumentVectorizer with chunk_size and overlap
Scan for data sources
Process each source (skips if unchanged)
Display database statistics

Usage:
python main.py

3. context.py - LLM System Context
Defines the system prompt and behavior for Gemini 2.5 Flash:
Contains:

System identity: Defines the AI as a helpful research assistant
Response guidelines: Tone, formatting, citation rules
Context handling: How to use retrieved information
Limitations: What the AI should/shouldn't do

Key Directives (example):

Always cite sources with metadata (filename, video ID, project name)
Be concise but comprehensive
Admit when information isn't in the context
Maintain professional but conversational tone

4. query_rag.py - Query & Retrieval Engine

Two-stage retrieval system with AI agent integration:

Stage 1: Fast Initial Retrieval

Uses cosine similarity (dot product) on BGE-M3 embeddings
Retrieves top-k candidates (default: 20)
Fast but may include some irrelevant results

Stage 2: Cross-Encoder Re-ranking

Uses ms-marco-MiniLM-L6-v2 cross-encoder
Scores query-document relevance pairs
Keeps only top-n most relevant (default: 5)

Query Processing:
query_database(query, top_k=20, rerank_top_n=5)

AI Agent Integration:

Loads Gemini based agent from agents.py (OpenAI Agents SDK)
Passes retrieved context + query to agent
Streams responses in real-time
Saves output to Output.md and context to retrieved_context.md

Usage:
python query_rag.py

🚀 Getting Started
Prerequisites

Python 3.8+
Git
Gemini API key (from Google AI Studio)

Installation
1. Clone the repository:
Bashgit clone https://github.com/<your-username>/personal-rag-system.git
cd personal-rag-system

2. Create virtual environment:
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate

3. Set up environment variables:
Bash# Copy template
cp .env.example .env

# Edit .env and add your API key
# GEMINI_API_KEY=your_actual_key_here

Get your Gemini API key from: https://aistudio.google.com/app/apikey

📊 Usage Workflow
Step 1: Prepare Your Data
Text Documents:
UnknownDocuments/
├── notes.txt
├── research.txt
└── meeting_notes.txt

YouTube Data:

Go to https://takeout.google.com/
Select the data you want to export
Download and extract to project folder

Step 2: Vectorize Your Data
python main.py

What happens:

Scans all data sources
Creates vector embeddings using BGE-M3
Saves to Vectorized Database/vector_db.pkl
Tracks file hashes (only re-processes if files change)
Shows progress bars and statistics

Expected output:
Unknown📄 Found 5 .txt files in 'Documents'
   Processing: Documents/notes.txt
   Created 42 chunks
   ✓ Added 42 chunks to database

📺 Found 1 YouTube watch history files
   Processing: Google Takeout/Youtube/history/watch-history.html
   Found 2340 videos in watch history
   🚀 Encoding 2340 chunks in batch...
   ✓ Added 2340 chunks to database

====================================
VECTORIZED DATABASE INFO
====================================
Total chunks: 2469
Unique documents: 7


Step 3: Query Your Data
python query_rag.py

Example queries:
Pythonqueries = [
    # YouTube queries
    "What AI and machine learning videos did I watch recently?",
    "Which channels do I watch most about Python programming?",
    
    # Document queries
    "Summarize my notes on RAG systems",
    "What research have I done on vector databases?",
    
    # Cross-domain queries
    "Connect my YouTube learning on transformers with my project work",
]

Query process:

User query → Vector embedding
Stage 1: Retrieve 20 similar chunks (cosine similarity)
Stage 2: Re-rank with cross-encoder, keep top 5
Pass context + query to Gemini agent
Stream AI response in real-time
Save results to Output.md and retrieved_context.md

⚙️ Configuration
Chunking Parameters
In main.py:
vectorizer = DocumentVectorizer(
    chunk_size=300,    # Characters per chunk
    overlap=50         # Overlap between chunks
)

Guidelines:

Smaller chunks (200-300): Better for precise factual retrieval
Larger chunks (500-1000): Better for context-heavy documents
Overlap (50-100): Prevents information loss at boundaries


Batch Size Optimization
In Vectorizer.py:
embeddings = self.model.encode(chunks, batch_size=40)

Hardware recommendations:

8GB RAM: batch_size=32
16GB RAM: batch_size=64-128
32GB+ RAM: batch_size=128-256
GPU (8GB VRAM): batch_size=128
GPU (16GB+ VRAM): batch_size=256+


Retrieval Parameters
In query_rag.py:
relevant_chunks = query_database(
    query=query,
    top_k=20,          # Stage 1: Initial candidates
    rerank_top_n=5     # Stage 2: Final results
)

Tuning:

More results: Increase top_k (20-50) and rerank_top_n (5-10)
Faster queries: Decrease both parameters
Precision vs Recall: Higher top_k improves recall, higher rerank_top_n gives more context


🧪 Testing
Quick test of vectorization:
from Vectorizer import DocumentVectorizer

vectorizer = DocumentVectorizer()
vectorizer.vectorize_file("Documents/test.txt")
vectorizer.get_database_info()

Test query without full RAG:
from query_rag import load_database, query_database

db, model = load_database()
results = query_database("test query", top_k=5, rerank_top_n=3)

for chunk, score in results:
    print(f"Score: {score:.3f}")
    print(f"Content: {chunk[:100]}...")
    print()


🛠️ Troubleshooting
"No module named 'sentence_transformers'"
pip install sentence-transformers

"GEMINI_API_KEY not found"
Check .env file exists and contains:
GEMINI_API_KEY=your_key_here

"Database not found"
Run main.py first to create the vector database:
python main.py

Slow vectorization

Increase batch_size in encoder calls
Use GPU if available (CUDA)
Reduce chunk_size to create fewer chunks

Poor retrieval results

Increase top_k (Stage 1 candidates)
Increase rerank_top_n (final results)
Adjust chunk_size and overlap
Verify data was properly vectorized (vectorizer.get_database_info())


📚 Dependencies
sentence-transformers  # BGE-M3 embeddings + cross-encoder
beautifulsoup4         # HTML parsing (YouTube watch history)
openai                 # Gemini API client
python-dotenv          # Environment variable management
numpy                  # Numerical operations


🔐 Security & Privacy

API keys: Never commit .env to Git (protected by .gitignore)
Personal data: Documents/ and Google Takeout/ folders excluded from Git
Vector database: Local storage only, not pushed to remote
Generated outputs: Output.md and retrieved_context.md excluded from Git

Data stays on your machine - nothing is sent to external services except:

Queries to Gemini API (with context, not raw files)
Model downloads from Hugging Face (one-time)


🚀 Future Enhancements

[ ] Web UI
[ ] Support for PDF, DOCX, PPTX files
[ ] Semantic caching for repeated queries
[ ] Multi-agent collaboration (research + summarization agents)
[ ] Graph-based retrieval for relationship queries
[ ] Integration with Slack/Email for automatic archiving
[ ] Fine-tuned embeddings on personal writing style

📄 License
Personal project - for educational and personal use only.

🤝 Contributing
This is a personal project, but suggestions welcome! Open an issue or submit a PR.

🙏 Acknowledgments

BGE-M3 by BAAI for multilingual embeddings
Sentence-Transformers by UKPLab for easy embedding APIs
Google Gemini for powerful AI capabilities
Deloitte for the professional context and use cases