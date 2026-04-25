"""
Miro Transparency Proxy
--------------------------
A FastAPI microservice that adheres to the OpenAI Chat Completions API standard.
It exposes 'models' that are actually code analysis tools running against
the MiroThinker repository.

Run:
    uvicorn rouge_proxy.main:app --reload --port 9402
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Literal, Optional

# --- Pydantic Models (OpenAI Standard Spec Subset) ---

class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    temperature: Optional[float] = Field(0.7, ge=0.0, le=2.0)
    stream: Optional[bool] = False

class Choice(BaseModel):
    index: int = 0
    message: Message
    finish_reason: Optional[str] = "stop"

class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class ChatCompletionResponse(BaseModel):
    id: str = "miro-transparency-chat"
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(asyncio.get_event_loop().time()))
    model: str
    choices: List[Choice]
    usage: Usage

# --- FastAPI App Setup ---

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("RougeProxy")

app = FastAPI(
    title="Miro Transparency Proxy",
    description="OpenAI-compatible API for Codebase Analysis",
    version="0.1.0",
)

# --- Core Logic: Orchestrating Rookery ---

try:
    from rookery.config import Config
    from rookery.tearing_down.pipeline import TearDownPipeline
    ROOKERY_AVAILABLE = True
except ImportError as e:
    logger.error(f"Failed to import rookery modules: {e}")
    logger.error("Ensure the rookery package is installed or PYTHONPATH is set.")
    ROOKERY_AVAILABLE = False


async def run_rookery_analysis(repo_path: Path) -> dict:
    """Executes the Rookery pipeline and returns a sanitized summary."""
    if not ROOKERY_AVAILABLE:
        raise RuntimeError("Rookery engine not available.")

    config = Config.from_env()
    
    logger.info(f"Initializing Rookery Pipeline for repo: {repo_path}")
    pipe = TearDownPipeline(
        config=config,
        repo_path=repo_path,
        do_second_pass=True,
        feed_git_history=True,
        max_concurrent_workers=4
    )

    logger.info("Running Tear-Down Analysis...")
    result = await pipe.run()

    # Sanitize result into clean JSON-serializable dict
    summary = {
        "status": "completed",
        "repo": result.repo_id,
        "run_id": result.run_id,
        "duration_sec": (result.finished_at - result.started_at).total_seconds() if result.finished_at else 0,
        "tokens": result.total_llm_usage,
        "clones_created": len(result.clones_materialized),
        "angles_detected": result.angles_detected,
        "worker_failures": len(result.worker_failures),
        "notes": result.notes
    }
    
    logger.info(f"Analysis Complete. Created {summary['clones_created']} clones.")
    return summary


# --- API Endpoints ---

@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def create_chat_completion(request: ChatCompletionRequest):
    """
    Standard OpenAI-compatible endpoint.
    The client (Deep Search Portal) will send messages here.
    """
    
    user_content = ""
    for msg in reversed(request.messages):
        if msg.role == "user":
            user_content = msg.content
            break

    if not user_content:
        raise HTTPException(status_code=400, detail="No user message found in request")

    logger.info(f"Received request for model '{request.model}': {user_content[:50]}...")

    try:
        MIRO_REPO_PATH = Path("/tmp/mt-analysis/MiroThinker")
        
        if not MIRO_REPO_PATH.exists():
            MIRO_REPO_PATH = Path("/tmp/rookery") 

        analysis_data = await run_rookery_analysis(MIRO_REPO_PATH)
        
        response_text = (
            f"### Analysis Complete for `{analysis_data['repo']}`\n\n"
            f"- **Run ID**: `{analysis_data['run_id']}`\n"
            f"- **Duration**: `{analysis_data['duration_sec']:.1f}s`\n"
            f"- **Clones Created**: `{analysis_data['clones_created']}`\n"
            f"- **Angles Detected**: `{', '.join(analysis_data['angles_detected'])}`\n"
            f"- **Tokens Used**: `{analysis_data['tokens']}`\n"
            f"- **Worker Failures**: `{analysis_data['worker_failures']}`\n\n"
            f"**Notes:**\n"
        )
        for note in analysis_data["notes"]:
            response_text += f"- {note}\n"
            
        response_text += f"\n*Analysis powered by Rookery Engine.*"

    except Exception as e:
        logger.exception("Rookery Analysis Failed")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

    response_message = Message(role="assistant", content=response_text)
    
    prompt_tokens = len(user_content) // 4
    completion_tokens = len(response_text) // 4

    return ChatCompletionResponse(
        model=request.model,
        choices=[Choice(index=0, message=response_message)],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens
        )
    )


@app.get("/health")
async def health_check():
    return {"status": "healthy", "rookery_available": ROOKERY_AVAILABLE}