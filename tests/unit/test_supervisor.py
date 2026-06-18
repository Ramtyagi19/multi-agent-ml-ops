import pytest

from src.agents.supervisor import SupervisorAgent


@pytest.mark.asyncio
async def test_supervisor_multi_task():

    supervisor = SupervisorAgent()

    state = {
        "input_text": "I love cricket",
        "requested_tasks": [
            "classify",
            "sentiment",
            "summarize"
        ],
        "classification": None,
        "sentiment": None,
        "summary": None,
        "status": "pending"
    }

    result = await supervisor.run(state)

    assert result["classification"] == "Sports"
    assert result["sentiment"] == "Positive"
    assert result["summary"] is not None