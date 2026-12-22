"""Authenticated REST client for SENTINEL Backend API (/api/v1)."""
from __future__ import annotations

import os
from urllib.parse import quote
import uuid

import requests


BASE = os.getenv("SENTINEL_API_BASE_URL", "http://127.0.0.1:8000/api/v1").rstrip("/")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"{message} ({code})")
        self.status = status
        self.code = code


class Client:
    def __init__(self, base: str = BASE, http: requests.Session | None = None):
        self.base = base.rstrip("/")
        self.http = http or requests.Session()
        self.tokens: dict[str, str] = {}

    def call(self, method: str, path: str, retry: bool = True, **kw):
        headers = {"X-Request-ID": uuid.uuid4().hex[:16]}
        if self.tokens and self.tokens.get("access_token"):
            headers["Authorization"] = f"Bearer {self.tokens['access_token']}"
        try:
            r = self.http.request(method, self.base + path, headers=headers, timeout=15, **kw)
        except requests.RequestException:
            raise ApiError(0, "offline", "Backend is unreachable")
        if r.status_code < 400:
            return r.json() if r.content else {}
        try:
            e = r.json()["error"]
        except Exception:
            e = {}
        if r.status_code == 401 and e.get("code") == "token_expired" and retry and self.tokens.get("refresh_token"):
            refresh_tok, self.tokens = self.tokens["refresh_token"], {}  # never replay rotated token
            self.tokens = self.call("POST", "/auth/refresh", False, json={"refresh_token": refresh_tok})
            return self.call(method, path, False, **kw)
        if r.status_code == 401:
            self.tokens = {}
        raise ApiError(r.status_code, e.get("code", "error"), e.get("message", "Request failed"))

    def get(self, path: str, **params):
        return self.call("GET", path, params={k: v for k, v in params.items() if v not in (None, "")})

    def post(self, path: str, body=None):
        return self.call("POST", path, json=body)

    def patch(self, path: str, body=None):
        return self.call("PATCH", path, json=body)

    def put(self, path: str, body=None):
        return self.call("PUT", path, json=body)

    def login(self, user: str, password: str, code: str | None = None):
        self.tokens = {}
        self.tokens = self.post(
            "/auth/login",
            {"username": user, "password": password, "totp_code": code or None},
        )

    def logout(self):
        try:
            if self.tokens.get("refresh_token"):
                self.post("/auth/logout", {"refresh_token": self.tokens.get("refresh_token")})
        finally:
            self.tokens = {}


def seg(x) -> str:
    return quote(str(x), safe="")
