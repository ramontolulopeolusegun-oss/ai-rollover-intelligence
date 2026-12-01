"""
AI Rollover Intelligence — FastAPI backend.

Serves the dashboard, runs the scanning/scoring pipeline, and re-scans every
30 minutes in the background. Live football-data.org data when a token is
configured, deterministic demo data otherwise.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from engine.allsports import AllSportsClient
from engine.data import FootballDataClient, demo_dataset
from engine.model import FACTORS, score_match
from engine.selection import expand_markets, select_top3

ROOT = os.path.dirname(os.path.abspath(__file__))
SETTINGS_PATH = os.path.join(ROOT, "data", "settings.json")
TZ = ZoneInfo("Africa/Lagos")

DEFAULT_SETTINGS = {"api_token": "", "risk": 0.35, "pin": "rollover"}
LOGIN_HTML = os.path.join(ROOT, "static", "login.html")
OPEN_PATHS = {"/api/login", "/healthz", "/health"}
SESSION_COOKIE = "ri_session"
SESSION_TTL = 30 * 86400

app = FastAPI(title="AI Rollover Intelligence")


# ---------------------------------------------------------------------------
# PIN auth (session cookie) — keeps the public tunnel private
# ---------------------------------------------------------------------------
def _sign(ts: int) -> str:
    return hmac.new(STATE.settings["secret"].encode(), str(ts).encode(),
                    hashlib.sha256).hexdigest()


def make_session() -> str:
    ts = int(time.time())
    return f"{ts}.{_sign(ts)}"


def session_valid(cookie: str) -> bool:
    try:
        ts_s, sig = cookie.split(".", 1)
        ts = int(ts_s)
        now = time.time()
        if ts > now + 60 or now - ts > SESSION_TTL:
            return False
        return hmac.compare_digest(sig, _sign(ts))
    except (ValueError, AttributeError):
        return False


@app.middleware("http")
async def auth_gate(request: Request, call_next):
    path = request.url.path
    if path in OPEN_PATHS:
        return await call_next(request)
    if session_valid(request.cookies.get(SESSION_COOKIE, "")):
        return await call_next(request)
    if path.startswith("/api/"):
        return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    return FileResponse(LOGIN_HTML)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class State:
    def __init__(self) -> None:
        self.settings = self._load()
        self.datasets: dict[str, dict] = {}        # date -> dataset
        self.scored: dict[str, list[dict]] = {}    # date -> scored fixtures
        self.last_scan: str | None = None
        self.scan_status: str = "idle"
        self._client: FootballDataClient | None = None

    @staticmethod
    def _load() -> dict:
        try:
            with open(SETTINGS_PATH) as f:
                saved = json.load(f)
        except (OSError, ValueError):
            saved = {}
        merged = {**DEFAULT_SETTINGS, **saved}
        if not merged.get("api_token"):
            merged["api_token"] = (os.environ.get("ALLSPORTS_API_KEY")
                                   or os.environ.get("FOOTBALL_DATA_TOKEN", ""))
        if os.environ.get("ROLLOVER_PIN"):
            merged["pin"] = os.environ["ROLLOVER_PIN"]
        if not merged.get("provider"):
            merged["provider"] = os.environ.get("ROLLOVER_PROVIDER", "")
        if not merged.get("secret"):
            merged["secret"] = secrets.token_hex(32)
            os.makedirs(os.path.dirname(SETTINGS_PATH), exist_ok=True)
            with open(SETTINGS_PATH, "w") as f:
                json.dump(merged, f, indent=2)
        return merged

    def save(self) -> None:
        os.makedirs(os.path.dirname(SETTINGS_PATH), exist_ok=True)
        with open(SETTINGS_PATH, "w") as f:
            json.dump(self.settings, f, indent=2)

    @property
    def mode(self) -> str:
        return "live" if self.settings.get("api_token") else "demo"

    @property
    def client(self):
        token = self.settings.get("api_token")
        if not token:
            return None
        provider = self.settings.get("provider") or ""
        if not provider:
            # Lazy detection (e.g. token injected via environment on a fresh
            # deployment where no provider was recorded yet).
            provider, client, _reason = detect_provider(token)
            if provider is None:
                provider = "football_data"
                self.settings["provider"] = provider
            else:
                self.settings["provider"] = provider
                self._client = client
                return self._client
        stored = getattr(self._client, "token", None) or getattr(self._client, "api_key", None)
        if (self._client is None or stored != token
                or getattr(self._client, "provider", None) != provider):
            cls = AllSportsClient if provider == "allsports" else FootballDataClient
            self._client = cls(token)
        return self._client


STATE = State()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def today_str() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d")


def detect_provider(token: str):
    """Try football-data.org first, then AllSportsAPI. Returns (provider, client, reason)."""
    fd = FootballDataClient(token)
    ok, fd_reason = fd.ping()
    if ok:
        return "football_data", fd, "ok"
    asx = AllSportsClient(token)
    ok2, as_reason = asx.ping()
    if ok2:
        return "allsports", asx, "ok"
    return None, None, (
        "That key was rejected by both football-data.org and AllSportsAPI. "
        f"(football-data.org: {fd_reason}) (AllSportsAPI: {as_reason}) "
        "Heads-up: an allsportsapi.com 'validate_account' link is an account-activation "
        "URL, not an API key — your APIkey appears inside your AllSportsAPI account page."
    )


def build_dataset(date: str) -> dict:
    client = STATE.client
    if client is not None:
        try:
            return client.build_dataset(date)
        except Exception:
            pass  # token invalid / network hiccup -> demo keeps the dashboard alive
    return demo_dataset(date)


SCAN_LOCK = threading.Lock()  # single-flight: one scan at a time (memory + rate limits)


def scan_date(date: str, force: bool = True) -> dict:
    """Full pipeline for one date: dataset -> scoring -> (optional) h2h -> scored cache.
    Single-flight: concurrent callers serialize on SCAN_LOCK; a non-forced caller
    finds the cache already warm once it acquires the lock."""
    with SCAN_LOCK:
        if not force and date in STATE.datasets:
            return STATE.datasets[date]
        STATE.datasets.pop(date, None)
        STATE.scored.pop(date, None)
        dataset = build_dataset(date)
        scored = [score_match(m, dataset) for m in dataset["matches"]]

        # Phase 2 (live only): budgeted H2H for leading candidates, merge any form
        # extras the provider returns (AllSportsAPI includes recent team results),
        # then rescore with the enriched dataset.
        client = STATE.client
        if client is not None and dataset["mode"] == "live" and scored:
            prelim = sorted(scored, key=lambda s: abs(s["edge"]), reverse=True)[:6]
            by_id = {m["id"]: m for m in dataset["matches"]}
            for s in prelim:
                m = by_id.get(s["match_id"])
                if not m:
                    continue
                info = client.fetch_h2h(m)
                if not info:
                    continue
                home, away = m["home"]["name"], m["away"]["name"]
                if info.get("h2h"):
                    dataset["h2h"][(home, away)] = info["h2h"]
                for team, rows in (info.get("form") or {}).items():
                    existing = dataset["team_history"].setdefault(team, [])
                    seen = {(r["date"], r["opponent"]) for r in existing}
                    existing.extend(r for r in rows if (r["date"], r["opponent"]) not in seen)
                    existing.sort(key=lambda r: r["date"], reverse=True)
            scored = [score_match(m, dataset) for m in dataset["matches"]]

        STATE.datasets[date] = dataset
        STATE.scored[date] = scored
        STATE.last_scan = datetime.now(TZ).isoformat()
        return dataset


def ensure_scanned(date: str) -> list[dict]:
    fresh = STATE.scored.get(date)
    if fresh is None:
        scan_date(date, force=False)
    return STATE.scored[date]


def analysis_for(date: str, risk: float) -> dict:
    scored = ensure_scanned(date)
    expanded = expand_markets(scored, risk)
    selection = select_top3(expanded, risk)
    dataset = STATE.datasets[date]
    provider_labels = {"football_data": "football-data.org v4", "allsports": "AllSportsAPI v2"}
    return {
        "date": date,
        "mode": dataset["mode"],
        "provider": dataset.get("provider") if dataset["mode"] == "live" else None,
        "provider_label": provider_labels.get(dataset.get("provider"), "live feed")
        if dataset["mode"] == "live" else "deterministic synthetic set",
        "generated_at": dataset["generated_at"],
        "last_scan": STATE.last_scan,
        "scanned_fixtures": len(scored),
        "competitions": sorted({s["competition"]["name"] for s in scored}),
        "factors": [{"key": k, "label": l, "weight": w, "description": d}
                    for k, l, w, d in FACTORS],
        **selection,
    }


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
class SettingsIn(BaseModel):
    api_token: str | None = None
    risk: float | None = None
    pin: str | None = None


class LoginIn(BaseModel):
    pin: str


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.post("/api/login")
def login(body: LoginIn, response: Response) -> dict:
    if not hmac.compare_digest(body.pin, STATE.settings.get("pin", "")):
        raise HTTPException(status_code=401, detail="Incorrect PIN.")
    response.set_cookie(SESSION_COOKIE, make_session(), max_age=SESSION_TTL,
                        httponly=True, samesite="lax", path="/")
    return {"ok": True}


@app.post("/api/logout")
def logout(response: Response) -> dict:
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"ok": True}


@app.get("/api/status")
def status() -> dict:
    date = today_str()
    return {
        "mode": STATE.mode,
        "provider": STATE.settings.get("provider") or None,
        "token_configured": bool(STATE.settings.get("api_token")),
        "risk": STATE.settings["risk"],
        "last_scan": STATE.last_scan,
        "scan_status": STATE.scan_status,
        "today": date,
        "model": "Six-factor explainable model v1.0",
    }


@app.get("/api/picks")
def picks(date: str | None = None, risk: float | None = None) -> dict:
    date = date or today_str()
    r = STATE.settings["risk"] if risk is None else max(0.0, min(1.0, risk))
    if date not in STATE.scored:
        kicked = start_scan_async(date)
        return {"date": date, "scanning": True, "scan": kicked,
                "scan_status": STATE.scan_status, "mode": STATE.mode,
                "last_scan": STATE.last_scan, "picks": [], "factors": [],
                "message": "Scan in progress — results appear shortly."}
    try:
        return analysis_for(date, r)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/fixtures")
def fixtures(date: str | None = None, risk: float | None = None) -> dict:
    date = date or today_str()
    r = STATE.settings["risk"] if risk is None else max(0.0, min(1.0, risk))
    analysis = analysis_for(date, r)
    picked = {p["match_id"] for p in analysis["picks"]}
    expanded = expand_markets(ensure_scanned(date), r)
    rows = []
    for fx in sorted(expanded, key=lambda f: f["utc_date"]):
        b = fx["best_market"]
        rows.append({
            "match_id": fx["match_id"],
            "competition": fx["competition"]["name"],
            "utc_date": fx["utc_date"],
            "home": fx["home"]["name"],
            "away": fx["away"]["name"],
            "probabilities": fx["probabilities"],
            "top_selection": b["label"],
            "confidence": b["prob"],
            "model_edge": b["edge"],
            "implied_odds": b["implied_odds"],
            "picked": fx["match_id"] in picked,
        })
    return {"date": date, "mode": analysis["mode"], "fixtures": rows}


@app.post("/api/settings")
def settings(body: SettingsIn) -> dict:
    if body.api_token is not None:
        token = body.api_token.strip()
        if token:
            provider, client, reason = detect_provider(token)
            if provider is None:
                raise HTTPException(status_code=400, detail=reason)
            STATE.settings["api_token"] = token
            STATE.settings["provider"] = provider
            STATE._client = client
        else:
            STATE.settings["api_token"] = ""
            STATE.settings["provider"] = ""
            STATE._client = None
    if body.risk is not None:
        STATE.settings["risk"] = max(0.0, min(1.0, body.risk))
    if body.pin is not None:
        pin = body.pin.strip()
        if len(pin) < 4:
            raise HTTPException(status_code=400, detail="PIN must be at least 4 characters.")
        STATE.settings["pin"] = pin
    STATE.save()
    # Invalidate caches so mode switches take effect immediately.
    STATE.datasets.clear()
    STATE.scored.clear()
    return {"ok": True, "mode": STATE.mode, "risk": STATE.settings["risk"]}


def _scan_and_track(date: str) -> None:
    STATE.scan_status = "scanning"
    try:
        scan_date(date, force=True)
        STATE.scan_status = "idle"
    except Exception:
        STATE.scan_status = "error"


def start_scan_async(date: str) -> str:
    """Kick a scan in a daemon thread. Returns 'started' or 'busy'."""
    if SCAN_LOCK.locked() or STATE.scan_status == "scanning":
        return "busy"
    STATE.scan_status = "scanning"
    threading.Thread(target=_scan_and_track, args=(date,), daemon=True).start()
    return "started"


@app.post("/api/scan")
def scan(date: str | None = None) -> dict:
    date = date or today_str()
    kicked = start_scan_async(date)
    return {"ok": True, "date": date, "scan": kicked, "mode": STATE.mode,
            "scan_status": STATE.scan_status, "last_scan": STATE.last_scan}


@app.get("/api/model")
def model_info() -> dict:
    return {"factors": [{"key": k, "label": l, "weight": w, "description": d}
                        for k, l, w, d in FACTORS]}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(os.path.join(ROOT, "static", "index.html"))


# ---------------------------------------------------------------------------
# Background re-scan (every 30 min) + warm cache at startup
# ---------------------------------------------------------------------------
async def _scanner_loop() -> None:
    while True:
        try:
            d = datetime.now(TZ).strftime("%Y-%m-%d")
            STATE.datasets.pop(d, None)
            STATE.scored.pop(d, None)
            await asyncio.to_thread(_scan_and_track, d)
        except Exception:
            STATE.scan_status = "error"
        await asyncio.sleep(1800)


@app.on_event("startup")
async def startup() -> None:
    # The scanner loop's first iteration warms the cache for today + tomorrow.
    STATE.scan_status = "scanning"
    app.state.scanner = asyncio.create_task(_scanner_loop())


@app.on_event("shutdown")
async def shutdown() -> None:
    task = getattr(app.state, "scanner", None)
    if task:
        task.cancel()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
