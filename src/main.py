# src/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.routes import router

# This creates your API application
app = FastAPI(title="Multi-Agent ML Ops API")

# This enables your browser (Swagger) to talk to the server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# This connects your API routes to the main app
app.include_router(router)