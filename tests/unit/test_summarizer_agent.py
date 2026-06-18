import pytest

from src.agents.summarizer_agent import SummarizerAgent


@pytest.mark.asyncio
async def test_summary_generation():

    agent = SummarizerAgent()

    state = {
        "input_text": "This is a sample document for summarization testing.",
        "requested_tasks": ["summarize"],
        "classification": None,
        "sentiment": None,
        "summary": None,
        "status": "pending"
    }

    result = await agent(state)

    assert result["summary"] is not None