"""End-to-end tests for FastAPI REST endpoints and error handling."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.config import MAX_MESSAGE_LENGTH


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["num_classes"] == 77
    assert data["database_connected"] is True


def test_predict_without_saving(api_client: TestClient) -> None:
    resp = api_client.post("/predict", json={"customer_message": "I was charged twice for my coffee."})
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_intent"] == "transaction_charged_twice"
    assert len(body["top_predictions"]) == 3

    # Verify /predict did not persist a ticket
    list_resp = api_client.get("/tickets")
    assert list_resp.status_code == 200
    assert list_resp.json() == []


def test_ticket_lifecycle_and_feedback(api_client: TestClient) -> None:
    create_resp = api_client.post(
        "/tickets",
        json={"customer_message": "Someone stole my card and I need to block it immediately!"},
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    ticket_id = created["id"]
    assert created["priority"] == "HIGH"

    detail_resp = api_client.get(f"/tickets/{ticket_id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["id"] == ticket_id

    fb_resp = api_client.post(
        "/feedback",
        json={
            "ticket_id": ticket_id,
            "actual_intent": "lost_or_stolen_card",
            "agent_feedback": "Confirmed stolen card call.",
        },
    )
    assert fb_resp.status_code == 201

    analytics_resp = api_client.get("/analytics")
    assert analytics_resp.status_code == 200
    analytics = analytics_resp.json()
    assert analytics["total_tickets"] == 1
    assert analytics["feedback_count"] == 1


def test_invalid_inputs_and_missing_ticket(api_client: TestClient) -> None:
    empty_resp = api_client.post("/predict", json={"customer_message": "   "})
    assert empty_resp.status_code == 422

    too_long_resp = api_client.post("/predict", json={"customer_message": "x" * (MAX_MESSAGE_LENGTH + 10)})
    assert too_long_resp.status_code == 422

    bad_type_resp = api_client.post("/predict", json={"wrong_field": 123})
    assert bad_type_resp.status_code == 422

    not_found_resp = api_client.get("/tickets/999999")
    assert not_found_resp.status_code == 404

    missing_fb_resp = api_client.post(
        "/feedback",
        json={"ticket_id": 999999, "actual_intent": "card_arrival", "agent_feedback": ""},
    )
    assert missing_fb_resp.status_code == 404
