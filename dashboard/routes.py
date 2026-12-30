"""Account and administration routes."""

from __future__ import annotations

import csv
import io
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from . import auth, db
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api")


def csv_response(filename: str, header: list[str], rows: list[list]) -> Response:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(header)
    for row in rows:
        # neutralise spreadsheet formula injection in text cells
        writer.writerow(
            [
                ("'" + c) if isinstance(c, str) and c[:1] in "=+-@\t\r" else c
                for c in row
            ]
        )
    return Response(
        buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ------------------------------------------------------------------ auth
class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=1, max_length=200)


class RegisterBody(Credentials):
    email: str | None = Field(
        default=None, max_length=120, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
    )


class PasswordChange(BaseModel):
    current_password: str
    new_password: str


def _login(body: Credentials, request: Request, admin_only: bool) -> dict:
    ip = auth.client_ip(request)
    key = f"{body.username.lower()}|{ip}"
    auth.check_rate_limit(key)
    user = db.one("SELECT * FROM users WHERE username = ?", (body.username,))
    ok = bool(
        user
        and user["active"]
        and auth.verify_password(body.password, user["password_hash"])
        and (user["role"] == "admin" or not admin_only)
    )
    if not ok:
        auth.record_failure(key)
        db.audit(
            "admin_login" if admin_only else "login",
            "failed",
            username=body.username,
            ip=ip,
            detail="invalid credentials or not permitted",
        )
        raise HTTPException(401, "Invalid username or password.")
    auth.clear_failures(key)
    db.execute("UPDATE users SET last_login = ? WHERE id = ?", (db.now(), user["id"]))
    db.audit("admin_login" if admin_only else "login", "ok", user, ip=ip)
    return {"token": auth.make_token(user), "user": auth.public_user(user)}


@router.post("/auth/register", status_code=201)
def register(body: RegisterBody, request: Request):
    """Public sign-up always creates a normal 'user'. Admins are created only with the CLI or by another admin."""
    if not auth.USERNAME_RE.match(body.username):
        raise HTTPException(
            422, "Username must be 3-32 characters: letters, digits, _ . -"
        )
    auth.validate_password(body.password)
    if db.one("SELECT id FROM users WHERE username = ?", (body.username,)):
        raise HTTPException(409, "That username is taken.")
    uid = db.execute(
        "INSERT INTO users (username,email,password_hash,role,active,created_at) VALUES (?,?,?,?,1,?)",
        (
            body.username,
            body.email,
            auth.hash_password(body.password),
            "user",
            db.now(),
        ),
    )
    user = db.one("SELECT * FROM users WHERE id = ?", (uid,))
    db.audit("register", "ok", user, ip=auth.client_ip(request))
    return {"user": auth.public_user(user)}


@router.post("/auth/login")
def login(body: Credentials, request: Request):
    return _login(body, request, admin_only=False)


@router.post("/auth/admin/login")
def admin_login(body: Credentials, request: Request):
    return _login(body, request, admin_only=True)


@router.get("/auth/me")
def me(user: dict = Depends(auth.current_user)):
    return {"user": auth.public_user(user)}


@router.post("/auth/logout")
def logout(request: Request, user: dict = Depends(auth.current_user)):
    db.audit(
        "logout", "ok", user, ip=auth.client_ip(request)
    )  # tokens are stateless; the client discards it
    return {"ok": True}


@router.post("/auth/change-password")
def change_password(
    body: PasswordChange, request: Request, user: dict = Depends(auth.current_user)
):
    if not auth.verify_password(body.current_password, user["password_hash"]):
        db.audit("password_change", "failed", user, ip=auth.client_ip(request))
        raise HTTPException(403, "Current password is incorrect.")
    auth.validate_password(body.new_password)
    db.execute(
        "UPDATE users SET password_hash = ? WHERE id = ?",
        (auth.hash_password(body.new_password), user["id"]),
    )
    db.audit("password_change", "ok", user, ip=auth.client_ip(request))
    return {"ok": True}


class UserPatch(BaseModel):
    role: str | None = Field(default=None, pattern="^(user|admin)$")
    active: bool | None = None


@router.get("/admin/users")
def admin_users(admin: dict = Depends(auth.admin_user)):
    return {
        "users": [
            auth.public_user(u) for u in db.rows("SELECT * FROM users ORDER BY id")
        ]
    }


@router.patch("/admin/users/{user_id}")
def admin_patch_user(
    user_id: int,
    body: UserPatch,
    request: Request,
    admin: dict = Depends(auth.admin_user),
):
    target = db.one("SELECT * FROM users WHERE id = ?", (user_id,))
    if not target:
        raise HTTPException(404, "User not found.")
    new_role = body.role or target["role"]
    new_active = target["active"] if body.active is None else int(body.active)
    if target["id"] == admin["id"] and (new_role != "admin" or not new_active):
        raise HTTPException(400, "You cannot demote or deactivate your own account.")
    if target["role"] == "admin" and (new_role != "admin" or not new_active):
        if (
            db.one("SELECT COUNT(*) n FROM users WHERE role='admin' AND active=1")["n"]
            <= 1
        ):
            raise HTTPException(400, "At least one active administrator must remain.")
    db.execute(
        "UPDATE users SET role=?, active=? WHERE id=?", (new_role, new_active, user_id)
    )
    db.audit(
        "user_update",
        "ok",
        admin,
        detail=f"user {target['username']}: role={new_role}, active={bool(new_active)}",
        ip=auth.client_ip(request),
    )
    return {
        "user": auth.public_user(db.one("SELECT * FROM users WHERE id=?", (user_id,)))
    }


@router.get("/admin/audit")
def admin_audit(
    action: str | None = None,
    outcome: str | None = None,
    limit: int = Query(200, ge=1, le=1000),
    admin: dict = Depends(auth.admin_user),
):
    where, params = [], []
    if action:
        where.append("action = ?")
        params.append(action)
    if outcome:
        where.append("outcome = ?")
        params.append(outcome)
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    return {
        "entries": db.rows(
            f"SELECT * FROM audit_log {clause} ORDER BY id DESC LIMIT ?",
            (*params, limit),
        )
    }


@router.get("/admin/audit.csv")
def admin_audit_csv(admin: dict = Depends(auth.admin_user)):
    rows = db.rows("SELECT * FROM audit_log ORDER BY id DESC LIMIT 5000")
    return csv_response(
        "audit_log.csv",
        ["id", "ts", "user_id", "username", "action", "outcome", "detail", "ip"],
        [
            [
                r["id"],
                r["ts"],
                r["user_id"],
                r["username"],
                r["action"],
                r["outcome"],
                r["detail"],
                r["ip"],
            ]
            for r in rows
        ],
    )
