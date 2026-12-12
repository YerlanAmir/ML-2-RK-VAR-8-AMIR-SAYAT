import json
import os

import pytest
from fastapi.testclient import TestClient

from app.main import MIN_GROUP_SIZE, app

client = TestClient(app)
with open(os.path.join(os.path.dirname(__file__), "..", "models", "current", "reference_quantiles.json")) as fh:
    REF = json.load(fh)


def student(**over):
    s = {f: REF[f]["median"] for f in REF}
    s.update(share_forum=0.1, share_quiz=0.1, share_content=0.3, share_resource=0.1, share_nav=0.3)
    s["num_of_prev_attempts"] = int(s["num_of_prev_attempts"])
    s.update(over)
    return s


def group(n=MIN_GROUP_SIZE, **over):
    return {"group_name": "test", "students": [student(**over) for _ in range(n)]}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_valid_group():
    r = client.post("/predict", json=group(25))
    assert r.status_code == 200
    body = r.json()
    assert body["n_students"] == 25
    assert 0 <= body["mean_risk"] <= 1
    assert abs(sum(body["cluster_distribution"].values()) - 1) < 1e-3


def test_small_group_is_refused():
    assert client.post("/predict", json=group(MIN_GROUP_SIZE - 1)).status_code == 422


def test_negative_clicks_rejected():
    assert client.post("/predict", json=group(clicks_total=-5)).status_code == 422


def test_shares_must_sum_to_at_most_one():
    assert client.post("/predict", json=group(share_forum=0.9, share_nav=0.9)).status_code == 422


def test_missing_field_rejected():
    g = group()
    del g["students"][0]["mean_score"]
    assert client.post("/predict", json=g).status_code == 422


def test_no_individual_output():
    body = client.post("/predict", json=group(40)).json()
    assert not any(isinstance(v, list) for v in body.values())


@pytest.mark.parametrize("n", [10, 50])
def test_deterministic(n):
    a = client.post("/predict", json=group(n)).json()
    b = client.post("/predict", json=group(n)).json()
    assert a == b
