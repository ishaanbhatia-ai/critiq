import base64

import _critiq as critiq
from conftest import PNG, make_eval

IMG = "data:image/png;base64," + base64.b64encode(PNG).decode()


def body(**kw):
    return {"image": IMG, "subject": "concept", "student": "Asha", "runs": 3, **kw}


def test_median_and_routing(gemini):
    # run scores for criterion 1: 2,4,5 -> median 4, spread > 0.5 -> faculty review
    # criterion 2 has one low-confidence run -> faculty review; others agree -> AI draft
    gemini([make_eval([2, 3, 4, 4, 4], [0.9, 0.4, 0.9, 0.9, 0.9]), make_eval([4, 3, 4, 4, 4]), make_eval([5, 3, 4, 4, 4])])
    r = critiq.evaluate(PNG, "image/png", "concept", "brief", runs=3)
    c1, c2, c3 = r["criteria"][:3]
    assert c1["median"] == 4 and c1["route"] == "faculty review" and sorted(c1["runs"]) == [2, 4, 5]
    assert c2["confidence"] == 0.4 and c2["route"] == "faculty review"
    assert c3["route"] == "AI draft" and c3["spread"] == 0
    assert set(r["needs_faculty"]) == {"Brief compliance", "Silhouette & readability"}
    assert r["percent"] == round(critiq.weighted_percent("concept", [4, 3, 4, 4, 4]), 1) and r["grade"] == "3.8 / 5"


def test_grade_scales():
    assert critiq.to_grade("anim", 82) == "Distinction" and critiq.to_grade("anim", 49) == "Refer"
    assert critiq.to_grade("vfx", 86) == "A" and critiq.to_grade("model3d", 71.6) == "72%"


def test_evaluate_saves_draft_and_decision_math(client, gemini):
    r = client.post("/api/evaluate", json=body())
    assert r.status_code == 200, r.text
    sid = r.json()["id"]
    assert client.get(f"/api/submissions/{sid}").json()["status"] == "draft"
    names = [c[0] for c in critiq.RUBRICS["concept"]["criteria"]]
    d = client.post(f"/api/submissions/{sid}/decision", json={"action": "approve", "final_scores": {names[0]: 2, names[1]: 9}}).json()
    assert d["status"] == "released" and d["final_percent"] == 76.0  # 9 is clamped to 5, unset ones keep the AI score
    assert {c["criterion"] for c in d["changed"]} == {names[0], names[1]}
    s = client.get("/api/stats").json()
    assert s["totals"]["released"] == 1 and s["agreement"]["pairs"] == 5 and s["agreement"]["exact"] == 60.0


def test_upload_checks(client, gemini):
    assert client.post("/api/evaluate", json=body(image="data:image/png;base64," + base64.b64encode(b"GIF89a....").decode())).status_code == 415
    assert client.post("/api/evaluate", json=body(image="data:image/png;base64,@@@not-base64")).status_code == 400
    assert client.post("/api/evaluate", json=body(subject="music")).status_code == 400
    assert client.post("/api/evaluate", json=body(thumb="javascript:alert(1)")).status_code == 400
    assert client.post("/api/evaluate", json=body(student="x" * 200)).status_code == 422
    # a PNG labelled as JPEG is accepted, and treated as what its bytes say
    assert client.post("/api/evaluate", json=body(image="data:image/jpeg;base64," + base64.b64encode(PNG).decode())).status_code == 200


def test_rate_limits(client, gemini):
    hdr = {"x-forwarded-for": "1.2.3.4"}
    for _ in range(3):
        assert client.post("/api/evaluate", json=body(), headers=hdr).status_code == 200
    r = client.post("/api/evaluate", json=body(), headers=hdr)
    assert r.status_code == 429 and "this hour" in r.json()["detail"]
    # other visitors still work until the daily cap (5)
    assert client.post("/api/evaluate", json=body(), headers={"x-forwarded-for": "5.6.7.8"}).status_code == 200
    assert client.post("/api/evaluate", json=body(), headers={"x-forwarded-for": "9.9.9.9"}).status_code == 200
    r = client.post("/api/evaluate", json=body(), headers={"x-forwarded-for": "8.8.8.8"})
    assert r.status_code == 429 and "today" in r.json()["detail"]


def test_optional_faculty_key(client, gemini, monkeypatch):
    sid = client.post("/api/evaluate", json=body()).json()["id"]
    monkeypatch.setenv("CRITIQ_FACULTY_KEY", "s3cret")
    payload = {"action": "return", "final_scores": {}}
    assert client.post(f"/api/submissions/{sid}/decision", json=payload).status_code == 401
    assert client.post(f"/api/submissions/{sid}/decision", json=payload, headers={"x-faculty-key": "s3cret"}).json()["status"] == "returned"
    assert client.get("/api/health").json()["faculty_key_required"] is True
