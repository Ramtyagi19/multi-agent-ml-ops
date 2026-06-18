import time
from fastapi.testclient import TestClient
from src.main import app

client = TestClient(app)


def test_api_latency():

    payload = {
        "text": "I love cricket",
        "tasks": ["classify", "sentiment", "summarize"]
    }

    start_time = time.time()

    response = client.post(
        "/api/v1/analyzer",
        json=payload
    )

    end_time = time.time()

    latency = end_time - start_time

    assert response.status_code == 200

    # Response should be under 1 second
    assert latency < 1.0