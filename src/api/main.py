"""FastAPI application for fact-checking service"""

import time
import uuid
import asyncio  # --- 1. MODIFICATION: 导入 asyncio ---
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.echo_bridge import run_echo_chamber_for_claim
from src.api.models import VerifyRequest, VerifyResponse, HealthResponse
from src.core.agent import create_agent
from src.echo_chamber.echo_agent import EchoChamberAgent
from src import __version__


# Global agent instances
agent = None
file_save_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown"""
    # Startup
    global agent, echo_agent
    print("🚀 Initializing Fact Check Agent...")
    agent = create_agent()
    echo_agent = EchoChamberAgent(agent.llm)
    print("✓ Agent initialized successfully")
    
    yield
    
    # Shutdown
    print("👋 Shutting down...")
    agent = None
    echo_agent = None


# Create FastAPI app
app = FastAPI(
    title="AI Fact Checker API",
    description="News credibility verification service using multi-step search strategy",
    version=__version__,
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler"""
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "path": str(request.url)
        }
    )


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint"""
    return {
        "service": "AI Fact Checker",
        "version": __version__,
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        version=__version__,
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S")
    )


@app.post("/api/v1/verify", response_model=VerifyResponse, tags=["Verification"])
async def verify_claim(request: VerifyRequest):
    """
    Verify claims in input text
    
    This endpoint analyzes the input text, extracts verifiable claims,
    searches for credible sources, and returns a verdict for each claim.
    
    **Parameters:**
    - **input**: News text or URL to verify
    - **language**: Language code (zh, en, or auto)
    - **depth**: Search depth
        - quick: 2-step search (3-5 seconds)
        - standard: 4-step search (15-30 seconds)
        - deep: 5-step search (30-60 seconds)
    - **return_trace**: Include detailed search trace for debugging
    
    **Returns:**
    - Overall credibility score
    - Individual claim verdicts with evidence
    - Source citations with URLs
    """
    
    if not agent:
        raise HTTPException(
            status_code=503,
            detail="Service not ready, agent not initialized"
        )
    
    # Validate input
    if not request.input or len(request.input.strip()) < 10:
        raise HTTPException(
            status_code=400,
            detail="Input text too short, minimum 10 characters required"
        )
    
    if request.depth not in ["quick", "standard", "deep"]:
        raise HTTPException(
            status_code=400,
            detail="Depth must be one of: quick, standard, deep"
        )
    
    try:
        thread_id = request.thread_id or str(uuid.uuid4())
        selected_depth = request.depth
        # Run verification
        result = await run_in_threadpool(
            agent.verify,
            input_text=request.input,
            depth=selected_depth,
            return_trace=request.return_trace,
            thread_id=thread_id
        )
        
        if result.get("claims"):
            async with file_save_lock:
                try:
                    # 在异步函数中安全地运行同步的(blocking)文件I/O
                    # 这样它就不会阻塞服务器的主事件循环
                    await asyncio.to_thread(agent.save_source_scores)
                except Exception as e:
                    # 即使保存失败，也不应阻止向用户返回结果
                    # 但我们必须记录这个严重错误
                    print(f"CRITICAL ERROR: Failed to save reputation scores: {e}")
        # --- 自动保存结束 ---

        
        metadata = result.get("metadata") or {}
        metadata["thread_id"] = thread_id
        metadata.setdefault("depth", selected_depth)
        result["metadata"] = metadata
        result["thread_id"] = thread_id
        # Add LangSmith URL if available
        # In production, this would be extracted from LangSmith context
        result["langsmith_url"] = None

        metadata["echo_chamber_enriched"] = 0
        metadata["echo_chamber_enabled"] = selected_depth == "deep"

        should_run_echo = selected_depth == "deep" and echo_agent is not None

        if should_run_echo:
            await run_in_threadpool(_attach_echo_chamber_results, result, echo_agent)
            enriched = sum(1 for claim in result.get("claims", []) if claim.get("echo_chamber"))
            metadata["echo_chamber_enriched"] = enriched
        
        return VerifyResponse(**result)
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Verification failed: {str(e)}"
        )


def _attach_echo_chamber_results(
    result: Dict[str, Any],
    echo_agent_instance: Optional[EchoChamberAgent],
) -> Dict[str, Any]:
    """Attach echo chamber analysis to each claim if possible."""
    if not echo_agent_instance:
        return result

    for claim in result.get("claims", []):
        payload = run_echo_chamber_for_claim(echo_agent_instance, claim)
        if payload:
            claim["echo_chamber"] = payload

    return result


@app.get("/api/v1/sources", tags=["Configuration"])
async def get_sources():
    """
    Get whitelist sources configuration
    
    Returns the tier-based source configuration used for fact-checking.
    """
    if not agent:
        raise HTTPException(
            status_code=503,
            detail="Service not ready"
        )
    
    return {
        "sources": agent.sources_config,
        "total_domains": sum(
            len(tier.get("domains", []))
            for tier in agent.sources_config.values()
        )
    }


@app.get("/api/v1/stats", tags=["Statistics"])
async def get_stats():
    """
    Get service statistics
    
    Returns basic statistics about the service (placeholder for future implementation).
    """
    return {
        "status": "operational",
        "version": __version__,
        "note": "Detailed statistics coming in future versions"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )