import json
import os

import pytest

import visualization.websocket as web


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "DATA_PATH", str(tmp_path / "live_dashboard.json"))
    monkeypatch.setattr(web, "CONTROL_PATH", str(tmp_path / "control.json"))
    monkeypatch.setattr(web, "_last_control", 0.0)
    web.app.config.update(TESTING=True)
    return web.app.test_client()


def test_health_version_and_missing_simulation(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.get_json()
    assert data["status"] == "ok"
    assert data["version"] == "8"
    assert data["simulation_status"] == "missing"
    assert r.headers["X-Content-Type-Options"] == "nosniff"


def test_health_reports_live_simulation(client, tmp_path):
    path = tmp_path / "live_dashboard.json"
    path.write_text(json.dumps({"step": 12, "config": {"topology": "small_world"}}))
    data = client.get("/health").get_json()
    assert data["simulation_status"] == "live"
    assert data["simulation_step"] == 12
    assert data["simulation_topology"] == "small_world"
    assert data["simulation_age_seconds"] >= 0


def test_control_accepts_small_world_and_seed(client, tmp_path):
    r = client.post("/api/control", json={
        "topology": "small_world", "noise_level": 0.2,
        "coupling_alpha": 0.4, "seed": 123,
    })
    assert r.status_code == 200
    payload = json.loads((tmp_path / "control.json").read_text())
    assert payload["topology"] == "small_world"
    assert payload["seed"] == 123
    assert payload["communication"] is True


@pytest.mark.parametrize(
    "payload",
    [
        {"topology": "mesh"},
        {"topology": "ring", "noise_level": 2},
        {"topology": "ring", "noise_level": "loud"},
        {"topology": "ring", "noise_level": True},
        {"topology": "ring", "seed": -1},
        {"topology": "ring", "seed": 1.5},
        {"topology": "ring", "reset": "yes"},
    ],
)
def test_control_validation(client, payload):
    assert client.post("/api/control", json=payload).status_code == 400


def test_control_rate_limit(client):
    body = {"topology": "ring", "noise_level": 0.35, "coupling_alpha": 0.35}
    assert client.post("/api/control", json=body).status_code == 200
    assert client.post("/api/control", json=body).status_code == 429


def test_index_is_v71_with_small_world(client):
    html = client.get("/").get_data(as_text=True)
    assert "EmergenceLab v8" in html
    assert 'value="small_world"' in html
    assert "Brier score" in html

def test_snapshot_endpoint(client, monkeypatch, tmp_path):
    import json as _json
    import visualization.websocket as ws
    snap = tmp_path / "live.json"
    snap.write_text(_json.dumps({"step": 7, "version": "8"}))
    monkeypatch.setattr(ws, "DATA_PATH", str(snap))
    r = client.get("/api/snapshot")
    assert r.status_code == 200 and r.get_json()["step"] == 7
    assert r.headers.get("Cache-Control") == "no-store"

def test_control_exact_bayes_validation(client):
    assert client.post("/api/control",json={"topology":"ring","inference_mode":"exact_bayes"}).status_code==400
    r=client.post("/api/control",json={"topology":"isolated","inference_mode":"exact_bayes"})
    assert r.status_code==200 and r.get_json()["control"]["inference_mode"]=="exact_bayes"

def test_index_scientific_panels(client):
    html=client.get("/").get_data(as_text=True)
    for text in ["RELIABILITY","CONSENSUS vs ACCURACY","SUSTAINED RECOVERY","LIVE SIMULATION","benchmark"]:
        assert text.lower() in html.lower()

def test_v8_control_validation_and_acceptance(monkeypatch, tmp_path):
    import visualization.websocket as ws
    monkeypatch.setattr(ws, "CONTROL_PATH", str(tmp_path / "control.json"))
    monkeypatch.setattr(ws, "_last_control", 0.0)
    client = ws.app.test_client()
    bad = client.post("/api/control", json={"topology": "ring", "adversary_fraction": 0.9})
    assert bad.status_code == 400
    bad2 = client.post("/api/control", json={"topology": "isolated", "inference_mode": "exact_bayes", "adversary_fraction": 0.25})
    assert bad2.status_code == 400
    ok = client.post("/api/control", json={"topology": "ring", "inference_mode": "hybrid",
                     "agent_mode": "heterogeneous", "heterogeneity_strength": 0.8,
                     "adversary_fraction": 0.25, "dynamic_topology": True, "seed": 42})
    assert ok.status_code == 200
    payload = ok.get_json()["control"]
    assert payload["adversary_fraction"] == 0.25 and payload["dynamic_topology"] is True
