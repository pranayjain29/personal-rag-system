"""
FastAPI Server for Digital Twin RAG
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
import json
from datetime import datetime
import sys
import os

# Add parent directory to path to import query_rag
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from query_rag import RAGAgent

# =============================================================================
# CONFIGURATION
# =============================================================================

# Get environment
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
PORT = int(os.getenv("PORT", 8000))

# CORS origins
ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,https://yourdomain.com"
).split(",")

if ENVIRONMENT == "development":
    ALLOWED_ORIGINS = ["*"]  # Allow all in dev

# =============================================================================
# FASTAPI APP
# =============================================================================

app = FastAPI(
    title="Digital Twin RAG API",
    description="AI-powered personal knowledge assistant",
    version="1.0.0"
)

# Production-ready CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# MODELS
# =============================================================================

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    response: str
    sources: List[Dict]
    timestamp: str

# =============================================================================
# GLOBAL STATE
# =============================================================================

rag_agent: Optional[RAGAgent] = None

@app.on_event("startup")
async def startup_event():
    """Initialize RAG agent"""
    global rag_agent
    print("🚀 Initializing Digital Twin RAG...")
    print(f"Environment: {ENVIRONMENT}")
    print(f"Port: {PORT}")
    
    try:
        rag_agent = RAGAgent()
        print("✅ RAG Agent ready!")
    except Exception as e:
        print(f"❌ Failed to initialize RAG agent: {e}")
        # Don't crash the server - allow health checks to fail instead

# =============================================================================
# ENDPOINTS
# =============================================================================

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Digital Twin RAG API",
        "status": "running",
        "environment": ENVIRONMENT,
        "docs": "/docs"
    }

@app.get("/health")
async def health_check():
    """Health check"""
    return {
        "status": "healthy" if rag_agent else "initializing",
        "timestamp": datetime.now().isoformat(),
        "rag_initialized": rag_agent is not None,
        "environment": ENVIRONMENT
    }

@app.post("/api/query/stream")
async def query_stream(request: QueryRequest):
    """
    Streaming query endpoint with SSE
    Two-stage process: RAG generates → Reviewer improves → Stream to user
    """
    if not rag_agent:
        raise HTTPException(status_code=503, detail="RAG agent not initialized")
    
    async def event_generator():
        try:
            # Step 1: Retrieve chunks
            retrieved_chunks = rag_agent.retriever.retrieve(request.query)
            
            # Send sources
            sources_data = [
                {
                    "document": chunk["document"],
                    "score": chunk["score"],
                    "preview": chunk["chunk"][:200] + "...",
                    "metadata": chunk["metadata"]
                }
                for chunk in retrieved_chunks
            ]
            
            yield f"data: {json.dumps({'type': 'sources', 'data': sources_data})}\n\n"
            
            # Step 2: Build RAG context
            context = rag_agent.build_context(request.query, retrieved_chunks)
            
            from agents import Agent, Runner, trace
            from openai.types.responses import ResponseTextDeltaEvent
            
            # Step 3: Generate RAG response (collect silently)
            print("🤖 Generating RAG response...")
            rag_agent_obj = Agent(
                name="Personal RAG",
                instructions=context,
                model=rag_agent.model
            )
            
            rag_response = ""
            
            with trace("RAG Agent Generation"):
                rag_result = Runner.run_streamed(rag_agent_obj, request.query)
                
                async for event in rag_result.stream_events():
                    if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
                        chunk_text = event.data.delta
                        rag_response += chunk_text
                        yield f"data: {json.dumps({'type': 'chunk', 'data': chunk_text})}\n\n"
            
            print(f"✅ Reviewed response streamed ({len(rag_response)} chars)")
            yield f"data: {json.dumps({'type': 'done', 'data': rag_response})}\n\n"
            
            
        except Exception as e:
            print(f"❌ Error in stream: {str(e)}")
            import traceback
            traceback.print_exc()
            yield f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    
    print("=" * 70)
    print("🚀 Starting Digital Twin RAG Backend")
    print("=" * 70)
    print(f"📍 Environment: {ENVIRONMENT}")
    print(f"📍 API: http://0.0.0.0:{PORT}")
    print(f"📍 Docs: http://0.0.0.0:{PORT}/docs")
    print("=" * 70)
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=PORT,
        log_level="info"
    )
