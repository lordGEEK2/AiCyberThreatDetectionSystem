"""
FastAPI Application Module
==========================
Main application setup, configuration, and server entry point.

This module:
1. Creates the FastAPI application instance
2. Configures CORS for frontend access
3. Sets up static file serving for the frontend
4. Includes API routes
5. Provides application startup/shutdown handlers
"""

import logging
import sys
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.logger import setup_logger

# Setup logging
logger = setup_logger("fastapi_app", log_file="app.log")


# ===== Application Lifespan =====

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    
    Handles startup and shutdown tasks.
    """
    # === Startup ===
    logger.info("=" * 50)
    logger.info("🚀 AI Threat Detection System Starting...")
    logger.info("=" * 50)
    
    # Initialize database
    from backend.database import init_database
    init_database()
    logger.info("✓ Database initialized")
    
    # Pre-load predictor (if model exists)
    try:
        from backend.routes import get_predictor
        predictor = get_predictor()
        if predictor.model:
            logger.info("✓ ML model loaded")
        else:
            logger.warning("⚠ No ML model found - run training first")
    except Exception as e:
        logger.warning(f"⚠ Model loading skipped: {e}")
    
    logger.info("✓ Server ready!")
    logger.info("=" * 50)
    
    yield
    
    # === Shutdown ===
    logger.info("Shutting down...")


# ===== Application Factory =====

def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.
    
    Returns:
        Configured FastAPI application instance
    """
    app = FastAPI(
        title="AI Threat Detection System",
        description="""
        ## 🛡️ AI-Driven Cybersecurity Threat Detection System
        
        This API provides machine learning-based malware detection for Windows executables.
        
        ### Features
        - **File Analysis**: Upload .exe files for instant malware classification
        - **ML Models**: Random Forest, SVM, Decision Tree, Logistic Regression
        - **Confidence Scoring**: Probability-based predictions
        - **Alert System**: Automatic alerts for high-confidence malware
        - **Dashboard Stats**: Real-time statistics and history
        
        ### How it works
        1. Upload an executable file
        2. System extracts features (entropy, PE structure, opcodes)
        3. ML model classifies as Malware or Benign
        4. Returns prediction with confidence score
        
        ### Academic Project
        Developed as a BTech major project demonstrating:
        - Machine Learning in Cybersecurity
        - Feature Engineering for Malware Analysis
        - REST API Development with FastAPI
        """,
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan
    )
    
    # === CORS Configuration ===
    # Allow frontend to access API from different origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # In production, restrict this
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # === Include API Routes ===
    from backend.routes import router as api_router
    app.include_router(api_router)
    
    # === Static Files (Frontend) ===
    frontend_dir = PROJECT_ROOT / "frontend"
    if frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")
    
    # === Root Routes ===
    
    @app.get("/", include_in_schema=False)
    async def root():
        """Serve the frontend."""
        index_path = frontend_dir / "index.html"
        if index_path.exists():
            return FileResponse(index_path)
        return JSONResponse({
            "message": "AI Threat Detection System API",
            "docs": "/docs",
            "health": "/api/health"
        })
    
    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon():
        """Serve favicon."""
        return JSONResponse(status_code=204, content=None)
    
    # === Exception Handlers ===
    
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        """Handle uncaught exceptions."""
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": "InternalServerError",
                "message": "An unexpected error occurred",
                "details": str(exc) if app.debug else None
            }
        )
    
    return app


# Create application instance
app = create_app()


# ===== Run Server =====

def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = False
):
    """
    Run the development server.
    
    Args:
        host: Host address to bind to
        port: Port number
        reload: Enable auto-reload for development
    """
    import uvicorn
    
    logger.info(f"Starting server on http://{host}:{port}")
    logger.info(f"API Documentation: http://{host}:{port}/docs")
    
    uvicorn.run(
        "backend.app:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info"
    )


if __name__ == "__main__":
    run_server(reload=True)
