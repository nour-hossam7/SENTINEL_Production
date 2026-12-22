import os, requests
from urllib.parse import quote
BASE = os.getenv("SENTINEL_API_BASE_URL", "http://127.0.0.1:8000/api/v1").rstrip("/")
class ApiError(Exception):
    def __init__(self, status, code, message):
        super().__init__(f"{message} ({code})"); self.status, self.code = status, code
class Client:
    def __init__(self, base=BASE, http=None):
        self.base, self.http, self.tokens = base, http or requests.Session(), {}
    def call(self, method, path, retry=True, **kw):
        head = {"Authorization": f"Bearer {self.tokens['access_token']}"} if self.tokens else {}
        try: r = self.http.request(method, self.base + path, headers=head, timeout=10, **kw)
        except requests.RequestException: raise ApiError(0, "offline", "Backend is unreachable")
        if r.status_code < 400: return r.json() if r.content else {}
        try: e = r.json()["error"]
        except Exception: e = {}
        if r.status_code == 401 and e.get("code") == "token_expired" and retry and self.tokens:
            t, self.tokens = self.tokens["refresh_token"], {}  # never replay a rotated token
            self.tokens = self.call("POST", "/auth/refresh", False, json={"refresh_token": t})
            return self.call(method, path, False, **kw)
        if r.status_code == 401: self.tokens = {}
        raise ApiError(r.status_code, e.get("code", "error"), e.get("message", "Request failed"))
    def get(self, path, **params):
        return self.call("GET", path, params={k: v for k, v in params.items() if v not in (None, "")})
    def post(self, path, body=None): return self.call("POST", path, json=body)
    def login(self, user, password, code=None):
        self.tokens = {}
        self.tokens = self.post("/auth/login", {"username": user, "password": password, "totp_code": code or None})
    def logout(self):
        try: self.post("/auth/logout", {"refresh_token": self.tokens.get("refresh_token")})
        finally: self.tokens = {}
def seg(x): return quote(str(x), safe="")
