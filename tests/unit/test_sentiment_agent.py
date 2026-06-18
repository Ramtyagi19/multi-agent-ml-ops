import pytest

from src.agents.sentiment import SentimentAgent


@pytest.mark.asyncio
async def test_positive_sentiment():

    agent = SentimentAgent()

    state = {
        "input_text": "I love this product",
        "requested_tasks": ["sentiment"],
        "classification": None,
        "sentiment": None,
        "summary": None,
        "status": "pending"
    }

    result = await agent(state)

    assert result["sentiment"] == "Positive"