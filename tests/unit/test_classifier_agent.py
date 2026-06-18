import pytest

from src.agents.classifier_agent import ClassifierAgent


@pytest.mark.asyncio
async def test_classifier_sports():

    agent = ClassifierAgent()

    state = {
        "input_text": "India won the cricket match",
        "requested_tasks": ["classify"],
        "classification": None,
        "sentiment": None,
        "summary": None,
        "status": "pending"
    }

    result = await agent(state)

    assert result["classification"] == "Sports"