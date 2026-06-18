# src/api/routes.py
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List
from src.agents.supervisor import SupervisorGraph
from src.agents.state import AgentState
from src.agents.classifier_agent import ClassifierAgent
from src.agents.sentiment import SentimentAgent
from src.agents.summarizer_agent import SummarizerAgent
from src.api.schemas import AnalysisRequest

router = APIRouter(prefix="/api/v1", tags=["Analyzer"])

# Pass an empty dict {} or whatever 'registry' expects
classifier = ClassifierAgent(registry={}) 
sentiment = SentimentAgent(registry={})
summarizer = SummarizerAgent(registry={})


supervisor = SupervisorGraph(
    classifier_agent=classifier, 
    sentiment_agent=sentiment, 
    summarizer_agent=summarizer
)

class AnalysisRequest(BaseModel):
    text: str
    tasks: List[str]

@router.post("/analyze")
async def analyze(request: AnalysisRequest):
    # Initialize the state with empty structures
    state = {
        "input_text": request.text,
        "requested_tasks": request.tasks,
        "classification": {},  # Must be an empty dict, not None
        "sentiment": {},       # Must be an empty dict, not None
        "summary": "",         # Must be an empty string, not None
        "status": "pending"
    }
    
    result = await supervisor.graph.ainvoke(state)
    return result