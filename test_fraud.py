import numpy as np
from fastapi.testclient import TestClient
from fraud_engine import (
    BENFORD_EXPECTED,
    analyze_fraud_network,
    generate_transaction_dataset,
)
from main import app

client = TestClient(app)

def test_benford_probability_axiom():
    assert abs(float(np.sum(BENFORD_EXPECTED)) - 1.0) < 1e-12
    assert all(p > 0 for p in BENFORD_EXPECTED)

def test_tarjan_scc_cycle_detection_and_bounds():
    dataset = generate_transaction_dataset(num_accounts=36, num_normal_txs=160, seed=42)
    res = analyze_fraud_network(dataset["accounts"], dataset["transactions"])

    # 1. Planted laundering ring (ACC-1000..1003) must be detected by Tarjan SCC
    detected_rings = res["summary"]["detected_rings"]
    expected_ring = ["ACC-1000", "ACC-1001", "ACC-1002", "ACC-1003"]
    assert any(ring == expected_ring for ring in detected_rings)

    # 2. All risk scores bounded in [1, 99] and planted ring nodes flagged
    node_map = {n["id"]: n for n in res["nodes"]}
    for n in res["nodes"]:
        assert 1 <= n["risk_score"] <= 99

    for ring_acc in expected_ring:
        assert node_map[ring_acc]["in_laundering_ring"] is True
        assert node_map[ring_acc]["risk_score"] >= 50

def test_api_simulate_endpoint():
    response = client.get("/simulate-network?num_accounts=30&num_normal_txs=120&seed=7")
    assert response.status_code == 200
    body = response.json()
    assert "summary" in body and "benford" in body and "nodes" in body and "edges" in body
