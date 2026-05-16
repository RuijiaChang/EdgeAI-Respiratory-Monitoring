from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def main() -> None:
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200, health.text
    assert health.json()["status"] == "ok"

    records = client.get("/api/records")
    assert records.status_code == 200, records.text
    payload = records.json()
    assert payload, "No BIDMC records discovered"
    record_id = payload[0]["record_id"]

    start = client.post("/api/replay/start", json={"record_id": record_id, "speed": 1, "window_sec": 30})
    assert start.status_code == 200, start.text

    current = client.get("/api/monitor/current")
    assert current.status_code == 200, current.text
    body = current.json()
    for key in ["timestamp", "current_rr", "current_spo2", "pred_rr_120s", "risk_score", "alert_status"]:
        assert key in body, f"Missing {key} in monitor response"

    waveform = client.get("/api/monitor/waveform?seconds=30")
    assert waveform.status_code == 200, waveform.text
    samples = waveform.json()
    assert len(samples) > 100, f"Expected raw waveform samples, got {len(samples)}"
    assert {"timestamp", "time_offset", "ppg"} <= set(samples[0]), "Waveform response missing raw-sample fields"

    summary = client.get("/api/evaluation/summary")
    assert summary.status_code == 200, summary.text

    diagnostics = client.get("/api/evaluation/diagnostics")
    assert diagnostics.status_code == 200, diagnostics.text
    assert "prediction_vs_actual" in diagnostics.json()

    print({"status": "passed", "record_id": record_id, "monitor_timestamp": body["timestamp"], "waveform_samples": len(samples)})


if __name__ == "__main__":
    main()
