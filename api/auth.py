"""Login with JWT. Two roles: admin can correct plates and edit the watchlist, viewer can only look."""

import base64
import hashlib
import hmac
import os
import secrets
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, Query, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.database import get_session
from db.models import User

ALGORITHM = "HS256"
TOKEN_HOURS = 8
oauth2 = OAuth2PasswordBearer(tokenUrl="/auth/token", auto_error=False)


def secret() -> str:
    value = os.environ.get("JWT_SECRET")
    if not value:
        raise RuntimeError("JWT_SECRET is not set (see .env.example)")
    return value


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
    return f"pbkdf2_sha256$200000${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def check_password(password: str, stored: str) -> bool:
    _, rounds, salt, digest = stored.split("$")
    actual = hashlib.pbkdf2_hmac("sha256", password.encode(), base64.b64decode(salt), int(rounds))
    return hmac.compare_digest(actual, base64.b64decode(digest))


def make_token(user: User) -> str:
    expires = datetime.now(timezone.utc) + timedelta(hours=TOKEN_HOURS)
    return jwt.encode({"sub": user.username, "role": user.role, "exp": expires}, secret(), algorithm=ALGORITHM)


def current_user(
    header_token: str | None = Depends(oauth2),
    token: str | None = Query(None, include_in_schema=False),  # for browser streams that cannot send headers
    session: Session = Depends(get_session),
) -> User:
    raw = header_token or token
    unauthorized = HTTPException(status.HTTP_401_UNAUTHORIZED, "not logged in", {"WWW-Authenticate": "Bearer"})
    if not raw:
        raise unauthorized
    try:
        claims = jwt.decode(raw, secret(), algorithms=[ALGORITHM])
    except jwt.PyJWTError:
        raise unauthorized from None
    user = session.scalar(select(User).where(User.username == claims["sub"]))
    if user is None:
        raise unauthorized
    return user


def admin(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "admins only")
    return user


def seed_users(session: Session) -> None:
    """Create the admin and viewer accounts from .env the first time the API starts."""
    for role in ("admin", "viewer"):
        password = os.environ.get(f"{role.upper()}_PASSWORD")
        if password and session.scalar(select(User).where(User.username == role)) is None:
            session.add(User(username=role, password_hash=hash_password(password), role=role))
    session.commit()
