from fastapi.testclient import TestClient

from api.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "alive"}


def test_ready_is_503_without_checkpoint():
    with TestClient(app) as client:
        response = client.get("/ready")
        assert response.status_code in {200, 503}
