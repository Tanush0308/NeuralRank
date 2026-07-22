import time
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from backend.search_engine.orchestrator import SearchOrchestrator
from backend.search_engine.model_manager import ModelManager
from backend.search_engine.schemas import SearchRequest, SearchResponse, HealthResponse
from backend.search_engine.health import HealthChecker
from backend.search_engine.metrics import metrics_manager
from backend.core.logger import logger

from backend.analytics.feedback_service import FeedbackService
from backend.analytics.schemas import (
    SearchFeedbackRequest, ClickFeedbackRequest, DwellFeedbackRequest, SessionEndRequest
)
from backend.analytics_engine.router import router as analytics_router

# Global Orchestrator Instance
orchestrator = None
feedback_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Warmup models
    logger.info("Starting up FastAPI application...")
    manager = ModelManager()
    manager.warmup_models()
    
    global orchestrator
    orchestrator = SearchOrchestrator(enable_ltr=True, enable_query_intelligence=True)
    
    global feedback_service
    feedback_service = FeedbackService()
    feedback_service.start()
    
    yield
    
    # Shutdown logic
    logger.info("Shutting down FastAPI application...")
    if feedback_service:
        await feedback_service.stop()
        
    from backend.database.session import async_engine
    await async_engine.dispose()
    
    # Cancel background tasks attached to this event loop
    import asyncio
    pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)

app = FastAPI(title="NeuralRank Production API", version="3.3.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/api/v1/search", response_model=SearchResponse)
async def search_endpoint(request: SearchRequest):
    global orchestrator
    # Apply request overrides if orchestrator not enforcing them
    # For now we'll just use the global one but enable/disable features.
    
    # Simple hack to configure on the fly (not thread-safe if done structurally, so we just set flags)
    orchestrator.enable_ltr = request.use_ltr
    orchestrator.enable_query_intelligence = request.use_query_intelligence
    
    result_dict = await orchestrator.async_search(request.query)
    
    # Record metrics
    metrics_manager.record_query(
        latency_ms=result_dict["latency_ms"],
        cache_hit=result_dict["cache_hit"],
        gpu_ms=result_dict["trace"].get("neural", 0) + result_dict["trace"].get("ltr", 0),
        retrieval_ms=result_dict["trace"].get("retrieval", 0)
    )
    
    return SearchResponse(**result_dict)

@app.get("/health", response_model=HealthResponse)
async def health_endpoint():
    manager = ModelManager()
    models_loaded = getattr(manager, "_initialized", False) and manager.neural_ranker is not None
    return HealthResponse(**HealthChecker.check_health(models_loaded=models_loaded))

@app.get("/metrics")
async def metrics_endpoint():
    return metrics_manager.get_metrics()
    
# ===============================================
# Analytics Feedback Endpoints (Phase 3.4.1)
# ===============================================

@app.post("/feedback/search", status_code=202)
async def feedback_search(request: SearchFeedbackRequest):
    if feedback_service:
        feedback_service.log_search(request.dict())
    return {"status": "accepted"}

@app.post("/feedback/click", status_code=202)
async def feedback_click(request: ClickFeedbackRequest):
    if feedback_service:
        feedback_service.log_click(request.dict())
    return {"status": "accepted"}

@app.post("/feedback/dwell", status_code=202)
async def feedback_dwell(request: DwellFeedbackRequest):
    if feedback_service:
        feedback_service.log_dwell(request.dict())
    return {"status": "accepted"}

@app.post("/feedback/session_end", status_code=202)
async def feedback_session_end(request: SessionEndRequest):
    if feedback_service:
        feedback_service.log_session_end(request.session_id)
    return {"status": "accepted"}

# ===============================================
# Analytics Engine Endpoints (Phase 3.4.2)
# ===============================================
app.include_router(analytics_router, prefix="/api/analytics", tags=["analytics"])
    
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=False)
