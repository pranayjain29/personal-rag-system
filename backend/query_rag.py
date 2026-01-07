"""
RAG Query Module
Retrieves relevant chunks from vectorized database and passes to AI Agent
"""
import numpy as np
from sentence_transformers import SentenceTransformer, util
import pickle
import os
from openai import AsyncOpenAI
from dotenv import load_dotenv
from agents import Agent, Runner, trace, function_tool, handoff
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from openai.types.responses import ResponseTextDeltaEvent
from datetime import datetime
from context import *
from sentence_transformers import CrossEncoder

class RAGRetriever:
    def __init__(self, db_folder="Vectorized Database", top_k=3):
        self.db_folder = db_folder
        self.top_k = top_k
        self.model = SentenceTransformer('BAAI/bge-m3')

        # Get absolute path to database (relative to query_rag.py location)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.db_folder = os.path.join(script_dir, db_folder)
        
        # Load database
        self.db_path = os.path.join(self.db_folder, "vector_db.pkl")
        self.database = self._load_database()
    
    def _load_database(self):
        """Load vectorized database"""
        if not os.path.exists(self.db_path):
            raise FileNotFoundError(f"Database not found at {self.db_path}. Run vectorize_documents.py first.")
        
        with open(self.db_path, 'rb') as f:
            return pickle.load(f)
    
    def retrieve(self, query):
        """Retrieve top-k most relevant chunks using two-stage retrieval"""
        print(f"\n\n🔍 Query: '{query}'")
        
        # Encode query
        query_embedding = self.model.encode(query)
        
        # Stage 1: Fast retrieval with dot product
        # =========================================
        embeddings_array = np.array(self.database["embeddings"])
        
        # Dot product (faster than cosine for normalized embeddings)
        similarities = np.dot(query_embedding, embeddings_array.T)
        
        # Get top 15 candidates (or 2.5x top_k, whichever is larger)
        initial_k = min(15, max(self.top_k * 2.5, len(self.database["chunks"])))
        top_initial_indices = np.argsort(similarities)[::-1][:initial_k]
        
        print(f"📊 Stage 1: Retrieved {len(top_initial_indices)} candidates with dot product")
        
        # Stage 2: Precise re-ranking with cross-encoder
        # ===============================================
        # Lazy-load reranker (only loaded once)
        if not hasattr(self, 'reranker'):
            print("🔧 Loading cross-encoder (one-time setup)...")
            self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')
        
        # Prepare query-chunk pairs for re-ranking
        candidate_chunks = [self.database["chunks"][idx] for idx in top_initial_indices]
        pairs = [[query, chunk] for chunk in candidate_chunks]
        
        # Get re-ranking scores
        rerank_scores = self.reranker.predict(pairs)
        
        # Get final top-k after re-ranking
        top_k_reranked = np.argsort(rerank_scores)[::-1][:self.top_k]
        top_k_indices = [top_initial_indices[i] for i in top_k_reranked]
        final_scores = [rerank_scores[i] for i in top_k_reranked]
        
        print(f"✨ Stage 2: Re-ranked to top {self.top_k} chunks with cross-encoder")
        
        # Retrieve results
        # ================
        results = []
        # print(f"\n📋 Top {self.top_k} relevant chunks:")
        # print("="*60)
        
        for rank, (idx, score) in enumerate(zip(top_k_indices, final_scores), 1):
            result = {
                "chunk": self.database["chunks"][idx],
                "document": self.database["documents"][idx],
                "score": float(score),  # Cross-encoder score (not dot product)
                "metadata": self.database["metadata"][idx]
            }
            results.append(result)
            
            # print(f"\n{rank}. Score: {result['score']:.4f} | Doc: {result['document']}")
            # print(f"   Chunk: {result['chunk'][:100]}...")
        
        self._save_context_to_markdown(query, results)
        
        return results
    
    def _save_context_to_markdown(self, query, results):
        """Save retrieved chunks to temporary markdown file"""
        md_path = "retrieved_context.md"
        
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(f"# RAG Retrieved Context\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"---\n\n")
            f.write(f"## Query\n\n")
            f.write(f"> {query}\n\n")
            f.write(f"---\n\n")
            f.write(f"## Retrieved Chunks (Top {len(results)})\n\n")
            
            for rank, result in enumerate(results, 1):
                f.write(f"### {rank}. Chunk from `{result['document']}`\n\n")
                f.write(f"**Similarity Score:** `{result['score']:.4f}`\n\n")
                f.write(f"**Content:**\n\n")
                f.write(f"```\n{result['chunk']}\n```\n\n")
                f.write(f"---\n\n")
        
        print(f"📝 Context saved to: {md_path}")

class RAGAgent:
    def __init__(self):
        # Load environment
        load_dotenv()
        GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
        
        # Configure Gemini
        GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
        self.gemini_client = AsyncOpenAI(
            base_url=GEMINI_BASE_URL, 
            api_key=GEMINI_API_KEY, 
            timeout=60.0
        )
        
        self.model = OpenAIChatCompletionsModel(
            model="gemini-3-flash-preview", 
            openai_client=self.gemini_client
        )
        
        # Initialize retriever
        self.retriever = RAGRetriever(top_k=6)
    
    def build_context(self, query, retrieved_chunks):
        """Build context from retrieved chunks"""
        context = system_prompt
        
        for i, result in enumerate(retrieved_chunks, 1):
            context += f"[Source {i} - {result['document']}]\n"
            context += f"{result['chunk']}\n\n"
        
        context += f"\n\nUser Question: {query}\n"
        return context
    
    async def query(self, user_query):
        """Process query through RAG pipeline"""
        # Retrieve relevant chunks
        retrieved_chunks = self.retriever.retrieve(user_query)
        
        # Build context
        context = self.build_context(user_query, retrieved_chunks)

        # Create agent with context
        agent = Agent(
            name="Personal RAG",
            instructions=context,
            model=self.model
        )

        
        
        # Get response
        print("\n🤖 Generating AI response...")
        
        full_response = ""

        with trace("RAG Agent"):
            result = Runner.run_streamed(agent, user_query)

            async for event in result.stream_events():
                if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
                    print(event.data.delta, end="", flush=True)
                    full_response += event.data.delta

            # Append to Output.md with proper formatting
            with open("Output.md", 'a', encoding='utf-8') as f:
                f.write(f"\n\n---\n\n")
                f.write(f"## Query - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                f.write(f"**Question:**\n> {user_query}\n\n")
                f.write(f"**Response:**\n\n")
                f.write(full_response)
                f.write(f"\n\n")
            
            print(f"\n\n💾 Response appended to: Output.md")
        
        return result.final_output, retrieved_chunks

# Usage Example
async def main():
    # Initialize RAG Agent
    rag = RAGAgent()
    
    # Query examples
    queries = [
        "Where does he work?",
        "What does he do?",
        "Tell me about his skills."
    ]
    
    for query in queries:
        response, chunks = await rag.query(query)
        
        # print("\n" + "="*60)
        # print("FINAL RESPONSE")
        # print("="*60)
        # print(response)
        # print()

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())