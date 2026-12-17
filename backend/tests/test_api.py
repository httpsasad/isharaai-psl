import io
import uuid

import pytest
from PIL import Image

from conftest import auth_headers


def fresh_user(client):
    email = f"user-{uuid.uuid4().hex[:10]}@example.pk"
    resp = client.post("/api/auth/register", json={
        "name": "Test User", "email": email, "password": "Secret123!"})
    assert resp.status_code == 201, resp.text
    return resp.json()


def png_bytes(color=(200, 30, 30), size=(64, 64)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


FRAMES = [[0.5] * 126, [0.4] * 126, [0.6] * 126]


# ---------------------------------------------------------------- health
def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "isharaai"
    # No artifacts in tests: honest statuses for both models.
    assert body["alphabet_model_status"] == "fallback-demo"
    assert body["dynamic_model_status"] == "pipeline-ready-no-dynamic-model"


def test_model_status_reports_both(client):
    resp = client.get("/api/model/status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["alphabet"]["model_status"] == "fallback-demo"
    assert body["dynamic"]["model_status"] == "pipeline-ready-no-dynamic-model"
    assert body["dynamic"]["classes"] == 50
    assert len(body["dynamic"]["labels"]) == 50
    assert "real" in body["alphabet"]["note"].lower()
    assert "REAL" in body["dynamic"]["note"]


def test_unknown_api_route_json_404(client):
    resp = client.get("/api/does-not-exist")
    assert resp.status_code == 404
    assert resp.json() == {"detail": "Not found"}


# ---------------------------------------------------------------- auth
def test_auth_flow(client):
    data = fresh_user(client)
    assert data["token"]
    assert data["user"]["is_admin"] is False
    me = client.get("/api/auth/me", headers=auth_headers(data["token"]))
    assert me.status_code == 200
    assert me.json()["user"]["email"] == data["user"]["email"]
    login = client.post("/api/auth/login", json={
        "email": data["user"]["email"], "password": "Secret123!"})
    assert login.status_code == 200
    assert login.json()["user"]["id"] == data["user"]["id"]


def test_auth_failures(client):
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/auth/me",
                      headers=auth_headers("not-a-token")).status_code == 401
    bad = client.post("/api/auth/login", json={
        "email": "demo@isharaai.pk", "password": "wrong-password"})
    assert bad.status_code == 401
    dup = client.post("/api/auth/register", json={
        "name": "Dup", "email": "demo@isharaai.pk", "password": "Secret123!"})
    assert dup.status_code == 409
    short = client.post("/api/auth/register", json={
        "name": "Short", "email": "short@example.pk", "password": "123"})
    assert short.status_code == 400


def test_seeded_demo_and_admin(client, demo_token, admin_token):
    demo = client.get("/api/auth/me", headers=auth_headers(demo_token)).json()["user"]
    admin = client.get("/api/auth/me", headers=auth_headers(admin_token)).json()["user"]
    assert demo["email"] == "demo@isharaai.pk" and demo["is_admin"] is False
    assert admin["email"] == "admin@isharaai.pk" and admin["is_admin"] is True


# ---------------------------------------------------------------- catalog
def test_catalog_counts(client):
    signs = client.get("/api/signs").json()
    assert len(signs) == 88
    assert sum(1 for s in signs if s["is_dynamic"]) == 50
    alphabet = [s for s in signs if s["category"] == "alphabet"]
    assert len(alphabet) == 38
    assert all(s["slug"].startswith("letter-") for s in alphabet)
    assert len({s["slug"] for s in signs}) == 88
    for sign in signs:
        assert sign["english"] and sign["urdu"] and sign["roman_urdu"]
        assert "verify with PSL instructor" in sign["description"]


def test_categories_counts(client):
    cats = {c["category"]: c["count"] for c in client.get("/api/categories").json()}
    assert cats == {"greetings": 8, "family": 6, "food": 5, "daily": 9,
                    "feelings": 7, "emergency": 7, "actions": 8, "alphabet": 38}
    assert sum(cats.values()) == 88


def test_sign_detail_search_filter(client):
    hello = client.get("/api/signs/hello")
    assert hello.status_code == 200
    assert hello.json()["roman_urdu"] == "Assalam-o-Alaikum"
    assert hello.json()["urdu"] == "السلام علیکم"
    assert client.get("/api/signs/nope").status_code == 404
    food = client.get("/api/signs", params={"category": "food"}).json()
    assert {s["slug"] for s in food} == {"water", "food", "tea", "hungry", "thirsty"}
    found = client.get("/api/signs", params={"q": "shukriya"}).json()
    assert [s["slug"] for s in found] == ["thank-you"]
    alif = client.get("/api/signs/letter-alif").json()
    assert alif["urdu"] == "ا" and alif["is_dynamic"] is False


# ---------------------------------------------------------------- recognize (dynamic, pipeline-ready)
def test_recognize_shape_and_honest_status(client, demo_token):
    assert client.post("/api/recognize", json={"frames": FRAMES}).status_code == 401
    resp = client.post("/api/recognize", json={"frames": FRAMES},
                       headers=auth_headers(demo_token))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["model_status"] == "pipeline-ready-no-dynamic-model"
    assert body["is_demo_prediction"] is True
    assert len(body["top3"]) == 3
    confidences = [t["confidence"] for t in body["top3"]]
    assert confidences == sorted(confidences, reverse=True)
    assert sum(confidences) <= 1.0001
    assert body["predicted_sign"] == body["top3"][0]["slug"]
    assert body["confidence"] == body["top3"][0]["confidence"]
    assert body["english"] and body["urdu"]
    # Deterministic fallback: same input -> same prediction.
    again = client.post("/api/recognize", json={"frames": FRAMES},
                        headers=auth_headers(demo_token)).json()
    assert again["predicted_sign"] == body["predicted_sign"]


def test_recognize_invalid_frames(client, demo_token):
    headers = auth_headers(demo_token)
    assert client.post("/api/recognize", json={"frames": []},
                       headers=headers).status_code == 422
    assert client.post("/api/recognize", json={"frames": [[0.5] * 10]},
                       headers=headers).status_code == 422


# ---------------------------------------------------------------- recognize/image (real alphabet model)
def test_recognize_image_auth_required(client):
    resp = client.post("/api/recognize/image",
                       files={"file": ("x.png", png_bytes(), "image/png")})
    assert resp.status_code == 401


def test_recognize_image_honest_503_without_artifact(client, demo_token):
    resp = client.post("/api/recognize/image",
                       files={"file": ("x.png", png_bytes(), "image/png")},
                       headers=auth_headers(demo_token))
    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert body["model_status"] == "fallback-demo"
    assert "predicted_letter" not in body  # no faked prediction


def test_recognize_image_invalid_file_400(client, demo_token):
    headers = auth_headers(demo_token)
    resp = client.post("/api/recognize/image",
                       files={"file": ("x.png", b"not an image", "image/png")},
                       headers=headers)
    assert resp.status_code == 400
    empty = client.post("/api/recognize/image",
                        files={"file": ("x.png", b"", "image/png")},
                        headers=headers)
    assert empty.status_code == 400


class _FakeInput:
    name = "input"
    shape = [1, 3, 32, 32]


class _FakeSession:
    """Stand-in ONNX session: favours class 1 (bay) via fixed logits."""

    def get_inputs(self):
        return [_FakeInput()]

    def run(self, _outputs, feed):
        batch = next(iter(feed.values()))
        assert batch.shape == (1, 3, 32, 32)  # preprocessing honoured config
        assert batch.dtype.name == "float32"
        return [[[0.1, 2.0, 0.5]]]


def test_recognize_image_success_shape_with_fake_model(client, demo_token):
    from app.image_recognizer import alphabet_recognizer, parse_metadata

    saved = (alphabet_recognizer._session, alphabet_recognizer._config,
             alphabet_recognizer._loaded, alphabet_recognizer._detail)
    alphabet_recognizer._session = _FakeSession()
    alphabet_recognizer._config = parse_metadata({
        "labels": ["ا", "ب", "پ"],
        "input_size": [32, 32],
        "preprocessing": {"color_mode": "RGB", "layout": "NCHW", "scale": 1 / 255},
    })
    alphabet_recognizer._loaded = True
    try:
        resp = client.post("/api/recognize/image",
                           files={"file": ("x.png", png_bytes(), "image/png")},
                           headers=auth_headers(demo_token))
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["model_status"] == "real-alphabet-model"
        assert body["predicted_letter"] == "ب"
        assert body["slug"] == "letter-bay"
        assert body["letter_name"] == "Bay"
        assert len(body["top3"]) == 3
        confidences = [t["confidence"] for t in body["top3"]]
        assert confidences == sorted(confidences, reverse=True)
        assert sum(confidences) <= 1.0001
        assert body["confidence"] == body["top3"][0]["confidence"]
        assert body["top3"][0]["letter"] == "ب"
    finally:
        (alphabet_recognizer._session, alphabet_recognizer._config,
         alphabet_recognizer._loaded, alphabet_recognizer._detail) = saved


# ---------------------------------------------------------------- phrases
def test_phrase_crud_and_text_join(client):
    data = fresh_user(client)
    headers = auth_headers(data["token"])
    created = client.post("/api/phrases", headers=headers, json={
        "title": "Greeting", "sign_slugs": ["hello", "friend"]})
    assert created.status_code == 201, created.text
    phrase = created.json()
    assert phrase["english_text"] == "Hello Friend"
    assert phrase["urdu_text"] == "السلام علیکم دوست"
    assert phrase["roman_urdu_text"] == "Assalam-o-Alaikum Dost"
    mine = client.get("/api/phrases", headers=headers).json()
    assert [p["id"] for p in mine] == [phrase["id"]]
    # Another user cannot delete it.
    other = fresh_user(client)
    assert client.delete(f"/api/phrases/{phrase['id']}",
                         headers=auth_headers(other["token"])).status_code == 404
    assert client.delete(f"/api/phrases/{phrase['id']}",
                         headers=headers).status_code == 200
    assert client.get("/api/phrases", headers=headers).json() == []


def test_phrase_validation(client, demo_token):
    headers = auth_headers(demo_token)
    assert client.post("/api/phrases", headers=headers, json={
        "title": "Bad", "sign_slugs": ["no-such-sign"]}).status_code == 400
    assert client.post("/api/phrases", headers=headers, json={
        "title": "Empty", "sign_slugs": []}).status_code == 400
    assert client.post("/api/phrases", json={
        "title": "NoAuth", "sign_slugs": ["hello"]}).status_code == 401


# ---------------------------------------------------------------- learning / quiz
def test_lessons(client, demo_token):
    lessons = client.get("/api/learn/lessons",
                         headers=auth_headers(demo_token)).json()
    by_cat = {entry["category"]: entry for entry in lessons}
    assert by_cat["greetings"]["sign_count"] == 8
    assert by_cat["alphabet"]["sign_count"] == 38
    assert sum(e["sign_count"] for e in lessons) == 88


def test_quiz_full_flow_scoring_and_progress(client):
    data = fresh_user(client)
    headers = auth_headers(data["token"])
    start = client.post("/api/learn/quiz/start", headers=headers, json={
        "category": "greetings", "mode": "sign-to-meaning", "count": 3})
    assert start.status_code == 201, start.text
    session = start.json()
    assert session["total"] == 3 and len(session["questions"]) == 3
    for question in session["questions"]:
        assert len(question["options"]) == 4
        assert len(set(question["options"])) == 4
        assert "correct_slug" not in question
        assert question["prompt"]
    # Answer all correctly (sign_slug is the prompt sign per contract).
    for index, question in enumerate(session["questions"]):
        resp = client.post(
            f"/api/learn/quiz/{session['session_id']}/answer", headers=headers,
            json={"question_index": index, "chosen_slug": question["sign_slug"]})
        assert resp.status_code == 200, resp.text
        assert resp.json()["correct"] is True
        assert resp.json()["score_so_far"] == index + 1
    # Double-answering is rejected.
    again = client.post(
        f"/api/learn/quiz/{session['session_id']}/answer", headers=headers,
        json={"question_index": 0,
              "chosen_slug": session["questions"][0]["sign_slug"]})
    assert again.status_code == 400
    finish = client.post(f"/api/learn/quiz/{session['session_id']}/finish",
                         headers=headers)
    assert finish.json() == {"session_id": session["session_id"], "score": 3,
                             "total": 3, "accuracy": 1.0}
    progress = client.get("/api/learn/progress", headers=headers).json()
    assert progress["attempts"] == 3
    assert progress["correct"] == 3
    assert progress["accuracy"] == 1.0
    assert progress["streak_days"] >= 1
    assert progress["by_category"]["greetings"]["attempts"] == 3


def test_quiz_wrong_answer_and_validation(client):
    data = fresh_user(client)
    headers = auth_headers(data["token"])
    start = client.post("/api/learn/quiz/start", headers=headers, json={
        "category": "food", "mode": "meaning-to-sign", "count": 2}).json()
    question = start["questions"][0]
    wrong = next(s for s in question["options"] if s != question["sign_slug"])
    resp = client.post(f"/api/learn/quiz/{start['session_id']}/answer",
                       headers=headers,
                       json={"question_index": 0, "chosen_slug": wrong})
    assert resp.json()["correct"] is False
    assert resp.json()["correct_slug"] == question["sign_slug"]
    assert resp.json()["score_so_far"] == 0
    bad_mode = client.post("/api/learn/quiz/start", headers=headers, json={
        "category": "food", "mode": "bogus", "count": 2})
    assert bad_mode.status_code == 400
    bad_cat = client.post("/api/learn/quiz/start", headers=headers, json={
        "category": "nope", "mode": "sign-to-meaning", "count": 2})
    assert bad_cat.status_code == 400


# ---------------------------------------------------------------- emergency
def test_emergency_list(client):
    phrases = client.get("/api/emergency").json()
    assert len(phrases) >= 5
    sign_slugs = {s["slug"] for s in client.get("/api/signs").json()}
    for phrase in phrases:
        assert phrase["english"] and phrase["urdu"] and phrase["roman_urdu"]
        assert phrase["sign_slugs"]
        assert set(phrase["sign_slugs"]) <= sign_slugs


# ---------------------------------------------------------------- contributions + admin
def test_contribution_consent_and_admin_review(client, admin_token):
    data = fresh_user(client)
    headers = auth_headers(data["token"])
    no_consent = client.post("/api/contribute", headers=headers, json={
        "sign_slug": "hello", "frames": FRAMES, "consent": False})
    assert no_consent.status_code == 400
    missing_consent = client.post("/api/contribute", headers=headers, json={
        "sign_slug": "hello", "frames": FRAMES})
    assert missing_consent.status_code == 400
    bad_frames = client.post("/api/contribute", headers=headers, json={
        "sign_slug": "hello", "frames": [[0.5] * 3], "consent": True})
    assert bad_frames.status_code == 422
    created = client.post("/api/contribute", headers=headers, json={
        "sign_slug": "hello", "frames": FRAMES, "consent": True})
    assert created.status_code == 201, created.text
    contribution = created.json()
    assert contribution["status"] == "pending"
    assert contribution["frame_count"] == len(FRAMES)
    mine = client.get("/api/contribute/mine", headers=headers).json()
    assert contribution["id"] in [c["id"] for c in mine]
    # Admin reviews it.
    admin_headers = auth_headers(admin_token)
    pending = client.get("/api/admin/contributions", params={"status": "pending"},
                         headers=admin_headers).json()
    assert contribution["id"] in [c["id"] for c in pending]
    reviewed = client.post(
        f"/api/admin/contributions/{contribution['id']}/review",
        headers=admin_headers, json={"decision": "approved"})
    assert reviewed.status_code == 200
    assert reviewed.json()["status"] == "approved"
    bad_decision = client.post(
        f"/api/admin/contributions/{contribution['id']}/review",
        headers=admin_headers, json={"decision": "maybe"})
    assert bad_decision.status_code == 400


def test_admin_guard_403(client, demo_token):
    headers = auth_headers(demo_token)
    assert client.get("/api/admin/stats", headers=headers).status_code == 403
    assert client.get("/api/admin/contributions", headers=headers).status_code == 403
    assert client.post("/api/admin/signs", headers=headers, json={
        "slug": "x-test", "english": "X", "urdu": "x", "roman_urdu": "x",
        "category": "daily"}).status_code == 403
    assert client.get("/api/admin/stats").status_code == 401


def test_admin_stats_and_sign_crud(client, admin_token):
    headers = auth_headers(admin_token)
    stats = client.get("/api/admin/stats", headers=headers)
    assert stats.status_code == 200
    assert stats.json()["signs"] >= 88
    assert stats.json()["users"] >= 2
    slug = f"test-sign-{uuid.uuid4().hex[:8]}"
    created = client.post("/api/admin/signs", headers=headers, json={
        "slug": slug, "english": "Test", "urdu": "ٹیسٹ",
        "roman_urdu": "Test", "category": "daily",
        "description": "Demo description — verify with PSL instructor.",
        "is_dynamic": True})
    assert created.status_code == 201, created.text
    duplicate = client.post("/api/admin/signs", headers=headers, json={
        "slug": slug, "english": "Test", "urdu": "ٹیسٹ",
        "roman_urdu": "Test", "category": "daily"})
    assert duplicate.status_code == 409
    updated = client.put(f"/api/admin/signs/{slug}", headers=headers,
                         json={"english": "Test Updated"})
    assert updated.json()["english"] == "Test Updated"
    assert client.get(f"/api/signs/{slug}").json()["english"] == "Test Updated"
    assert client.delete(f"/api/admin/signs/{slug}",
                         headers=headers).status_code == 200
    assert client.get(f"/api/signs/{slug}").status_code == 404
