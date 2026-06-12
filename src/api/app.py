"""
FastAPI Application Entry Point.

Run with:
    uvicorn src.api.app:app --reload
"""

import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from src.api.database import init_db
from src.api.routes import router

# Initialize database tables on startup
init_db()

app = FastAPI(
    title="Phishing Domain Detection API",
    description=(
        "AI/ML-powered REST API for detecting and classifying phishing domains "
        "targeting Critical Sector Entities (CSEs). Submit domain names to receive "
        "classification results (Phishing / Suspected / Legitimate) with confidence "
        "scores and extracted feature details."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow all origins for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static dashboard files (index.html + any assets)
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Register API routes
app.include_router(router)


@app.get("/", include_in_schema=False)
def root():
    """Serve the PhishGuard dashboard, or return JSON if static dir missing."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path, media_type="text/html")
    return {
        "message": "Phishing Domain Detection API",
        "docs": "/docs",
        "dashboard": "static/index.html not found — run from project root",
        "version": "1.0.0",
    }
