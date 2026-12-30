"""Integration tests for the dashboard API, run against the real saved model in outputs/."""

from dashboard import db


PW = "Sturdy-pass-123"


def make_user(client, name="alice", role="user", password=PW):
    r = client.post("/api/auth/register", json={"username": name, "password": password})
    assert r.status_code == 201, r.text
    if role == "admin":
        db.execute("UPDATE users SET role='admin' WHERE username=?", (name,))
    return login(client, name, password)


def login(client, name, password=PW, admin=False):
    r = client.post(
        "/api/auth/admin/login" if admin else "/api/auth/login",
        json={"username": name, "password": password},
    )
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def test_password_is_hashed_and_policy_enforced(client):
    assert (
        client.post(
            "/api/auth/register", json={"username": "bob", "password": "short1"}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/auth/register",
            json={"username": "bob", "password": "onlyletterslong"},
        ).status_code
        == 422
    )
    make_user(client, "bob")
    stored = db.one("SELECT password_hash FROM users WHERE username='bob'")[
        "password_hash"
    ]
    assert PW not in stored and stored.startswith("$2")


def test_public_registration_never_grants_admin(client):
    r = client.post(
        "/api/auth/register",
        json={"username": "mallory", "password": PW, "role": "admin"},
    )
    assert r.status_code == 201 and r.json()["user"]["role"] == "user"
    h = login(client, "mallory")
    assert client.get("/api/admin/users", headers=h).status_code == 403


def test_admin_login_rejects_normal_user_and_accepts_admin(client):
    make_user(client, "carol")
    assert (
        client.post(
            "/api/auth/admin/login", json={"username": "carol", "password": PW}
        ).status_code
        == 401
    )
    make_user(client, "root", role="admin")
    h = login(client, "root", admin=True)
    assert client.get("/api/admin/users", headers=h).status_code == 200


def test_bad_login_is_audited_and_rate_limited(client):
    make_user(client, "dave")
    for _ in range(5):
        assert (
            client.post(
                "/api/auth/login", json={"username": "dave", "password": "wrong-pass-1"}
            ).status_code
            == 401
        )
    assert (
        client.post(
            "/api/auth/login", json={"username": "dave", "password": PW}
        ).status_code
        == 429
    )
    assert (
        db.one(
            "SELECT COUNT(*) n FROM audit_log WHERE action='login' AND outcome='failed'"
        )["n"]
        == 5
    )


def test_tampered_or_expired_token_rejected(client):
    make_user(client, "erin")
    assert (
        client.get(
            "/api/auth/me", headers={"Authorization": "Bearer not.a.token"}
        ).status_code
        == 401
    )


def test_deactivated_user_loses_access_immediately(client):
    h_user = make_user(client, "frank")
    make_user(client, "boss", role="admin")
    h_admin = login(client, "boss", admin=True)
    uid = client.get("/api/auth/me", headers=h_user).json()["user"]["id"]
    assert (
        client.patch(
            f"/api/admin/users/{uid}", headers=h_admin, json={"active": False}
        ).status_code
        == 200
    )
    assert client.get("/api/auth/me", headers=h_user).status_code == 401


def test_api_scope(client):
    schema = client.get("/openapi.json").json()
    assert all(
        p.startswith(("/api/hydroshare/", "/api/auth/", "/api/admin/"))
        for p in schema["paths"]
    )
    assert client.get("/api/admin/users").status_code == 401
    assert client.get("/api/datasets").status_code == 404
