"""FastAPI application for FLICKD video processing"""

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.api.schemas import (
    BuildIndexRequest,
    BuildIndexResponse,
    VideoProcessRequest,
    VideoProcessResponse,
)
from src.config import load_config
from src.pipeline import IndexNotBuiltError, Pipeline

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the models on startup"""
    app.state.pipeline = Pipeline(load_config())
    yield


app = FastAPI(
    title="FLICKD AI Outfit Detection API",
    description="AI-powered fashion item detection and vibe classification from videos",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check(request: Request):
    """Health check endpoint"""
    pipeline = getattr(request.app.state, "pipeline", None)
    return {
        "status": "healthy",
        "models_loaded": pipeline is not None,
        "index_built": pipeline is not None and pipeline.faiss_index.is_built,
    }


# Plain `def` below: FastAPI runs these in a thread, so /health answers during long jobs

@app.post("/build-index", response_model=BuildIndexResponse)
def build_index(body: BuildIndexRequest, request: Request):
    """Build or rebuild FAISS index from catalog"""
    pipeline = request.app.state.pipeline
    if pipeline.faiss_index.is_built and not body.force_rebuild:
        return BuildIndexResponse(
            success=True,
            message="Index already exists. Use force_rebuild=true to rebuild.",
        )
    try:
        count = pipeline.build_index(body.catalog_path)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return BuildIndexResponse(
        success=True,
        message=f"Index built successfully with {count} products",
        num_products=count,
    )


@app.post("/process-video", response_model=VideoProcessResponse)
def process_video(body: VideoProcessRequest, request: Request):
    """Process video and return tagged products and vibes"""
    try:
        return request.app.state.pipeline.process(
            body.video_path, body.video_id, body.caption or "", body.hashtags or "")
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except (IndexNotBuiltError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
