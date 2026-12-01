"""
AllSportsAPI (apiv2.allsportsapi.com) client — normalized dataset adapter.

Produces the exact same Dataset schema as engine.data.FootballDataClient so the
model and selection layers are provider-agnostic:

  Fixtures  met=Fixtures&from&to&timezone=UTC
  Standings met=Standings&leagueId=
  H2H       met=H2H&firstTeamId&secondTeamId  (also returns each team's form)
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone

import httpx

API_BASE = "https://apiv2.allsportsapi.com/football/"
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache")

FINISHED_STATUSES = {"finished", "after et", "after pen."}


class AllSportsError(Exception):
    pass


def _parse_score(s) -> tuple[int, int] | None:
    if not s:
        return None
    s = str(s).strip()
    if "-" not in s:
        return None
    try:
        h, a = s.split("-", 1)
        return int(h.strip()), int(a.strip())
    except ValueError:
        return None


def _norm_event(ev: dict) -> dict | None:
    home = ev.get("event_home_team")
    away = ev.get("event_away_team")
    if not home or not away:
        return None
    status = (ev.get("event_status") or "").strip()
    finished = status.lower() in FINISHED_STATUSES
    score = None
    if finished:
        sc = _parse_score(ev.get("event_ft_result")) or _parse_score(ev.get("event_final_result"))
        if sc:
            score = {"home": sc[0], "away": sc[1]}
    date = ev.get("event_date") or ""
    tm = (ev.get("event_time") or "00:00")[:5]
    iso = f"{date}T{tm}:00Z" if date else datetime.now(timezone.utc).isoformat()
    return {
        "id": str(ev.get("event_key")),
        "competition": {
            "code": str(ev.get("league_key") or "UNK"),
            "name": ev.get("league_name") or "Unknown",
        },
        "utc_date": iso,
        "status": "FINISHED" if finished else "TIMED",
        "home": {"id": str(ev.get("home_team_key") or ""), "name": home},
        "away": {"id": str(ev.get("away_team_key") or ""), "name": away},
        "score": score,
    }


class AllSportsClient:
    provider = "allsports"
    label = "AllSportsAPI v2"

    def __init__(self, api_key: str):
        self.api_key = api_key
        self._http = httpx.Client(timeout=30.0)
        self._lock = threading.Lock()
        self._last_call = 0.0
        os.makedirs(CACHE_DIR, exist_ok=True)

    # ---- cache (keyed by key hash so tokens never share entries) -----------
    def _cache_path(self, key: str) -> str:
        return os.path.join(CACHE_DIR, hashlib.sha1(key.encode()).hexdigest() + ".json")

    def _cache_get(self, key: str, ttl: int):
        try:
            with open(self._cache_path(key)) as f:
                blob = json.load(f)
            if time.time() - blob["ts"] < ttl:
                return blob["data"]
        except (OSError, ValueError, KeyError):
            pass
        return None

    def _cache_put(self, key: str, data) -> None:
        with open(self._cache_path(key), "w") as f:
            json.dump({"ts": time.time(), "data": data}, f)

    # ---- transport ---------------------------------------------------------
    def _get(self, met: str, ttl: int = 600, **params):
        q = {"met": met, **{k: v for k, v in params.items() if v is not None}}
        key = f"as|{hashlib.sha1(self.api_key.encode()).hexdigest()[:12]}|{json.dumps(q, sort_keys=True)}"
        cached = self._cache_get(key, ttl)
        if cached is not None:
            return cached
        with self._lock:
            wait = 0.8 - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            resp = self._http.get(API_BASE, params={**q, "APIkey": self.api_key})
            if resp.status_code == 429:
                time.sleep(30)
                self._last_call = time.monotonic()
                resp = self._http.get(API_BASE, params={**q, "APIkey": self.api_key})
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and str(data.get("error")) in ("1", "true"):
            msgs = "; ".join(str(m.get("msg")) for m in (data.get("result") or [])
                             if isinstance(m, dict)) or "unknown error"
            raise AllSportsError(msgs)
        self._cache_put(key, data)
        return data

    def ping(self) -> tuple[bool, str]:
        try:
            self._get("Countries", ttl=3600)
            return True, "ok"
        except AllSportsError as e:
            return False, f"AllSportsAPI rejected the key: {e}"
        except Exception as e:
            return False, f"Could not reach AllSportsAPI ({type(e).__name__})."

    # ---- dataset -----------------------------------------------------------
    def build_dataset(self, date: str) -> dict:
        today = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

        raw = self._get("Fixtures", ttl=1800, **{"from": date, "to": date, "timezone": "UTC"})
        events = raw.get("result") or []
        fixtures = [n for n in (_norm_event(e) for e in events if isinstance(e, dict)) if n]
        fixtures = [f for f in fixtures if f["status"] != "FINISHED"]

        # Recent-results window for form / momentum / context (2 x 15-day calls).
        hist_events: list[dict] = []
        for start_off in (30, 15):
            h_from = (today - timedelta(days=start_off)).strftime("%Y-%m-%d")
            h_to = (today - timedelta(days=start_off - 14)).strftime("%Y-%m-%d")
            try:
                r = self._get("Fixtures", ttl=7200,
                              **{"from": h_from, "to": h_to, "timezone": "UTC"})
                part = r.get("result") or []
                hist_events.extend(e for e in part if isinstance(e, dict))
            except Exception:
                continue

        team_history: dict[str, list[dict]] = {}
        for ev in hist_events:
            n = _norm_event(ev)
            if not n or not n["score"]:
                continue
            team_history.setdefault(n["home"]["name"], []).append({
                "date": n["utc_date"], "opponent": n["away"]["name"], "venue": "H",
                "gf": n["score"]["home"], "ga": n["score"]["away"],
            })
            team_history.setdefault(n["away"]["name"], []).append({
                "date": n["utc_date"], "opponent": n["home"]["name"], "venue": "A",
                "gf": n["score"]["away"], "ga": n["score"]["home"],
            })
        for rows in team_history.values():
            rows.sort(key=lambda r: r["date"], reverse=True)

        # Standings for each league playing today (capped to stay in quota).
        standings: dict[str, dict] = {}
        for code in list({f["competition"]["code"] for f in fixtures})[:10]:
            try:
                raw_s = self._get("Standings", ttl=43200, leagueId=code)
                rows = (raw_s.get("result") or {}).get("total") or []
                table: dict[str, dict] = {}
                for row in rows:
                    t = row.get("standing_team")
                    if not t:
                        continue
                    table[t] = {
                        "position": int(row.get("standing_place") or 0),
                        "played": int(row.get("standing_P") or 0),
                        "won": int(row.get("standing_W") or 0),
                        "draw": int(row.get("standing_D") or 0),
                        "lost": int(row.get("standing_L") or 0),
                        "gf": int(row.get("standing_F") or 0),
                        "ga": int(row.get("standing_A") or 0),
                        "gd": int(row.get("standing_GD") or 0),
                        "points": int(row.get("standing_PTS") or 0),
                        "teams_in_comp": len(rows),
                    }
                if table:
                    standings[code] = table
            except Exception:
                continue

        return {
            "mode": "live",
            "provider": self.provider,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "matches": fixtures,
            "team_history": team_history,
            "standings": standings,
            "h2h": {},
        }

    def fetch_h2h(self, match: dict) -> dict | None:
        """Budgeted H2H lookup — also returns each side's recent results."""
        first, second = match["home"].get("id"), match["away"].get("id")
        if not first or not second:
            return None
        try:
            raw = self._get("H2H", ttl=86400, firstTeamId=first, secondTeamId=second,
                            timezone="UTC")
        except Exception:
            return None
        res = raw.get("result") or {}

        def _meeting(m):
            n = _norm_event(m)
            if not n or not n["score"]:
                return None
            return {"date": n["utc_date"], "home": n["home"]["name"],
                    "away": n["away"]["name"], "hg": n["score"]["home"],
                    "ag": n["score"]["away"]}

        meetings = sorted((x for x in (_meeting(m) for m in (res.get("H2H") or [])) if x),
                          key=lambda x: x["date"], reverse=True)

        form: dict[str, list[dict]] = {}
        for key, team in (("firstTeamResults", match["home"]["name"]),
                          ("secondTeamResults", match["away"]["name"])):
            rows = []
            for m in (res.get(key) or []):
                n = _norm_event(m)
                if not n or not n["score"]:
                    continue
                is_home = n["home"]["name"] == team
                rows.append({
                    "date": n["utc_date"],
                    "opponent": n["away"]["name"] if is_home else n["home"]["name"],
                    "venue": "H" if is_home else "A",
                    "gf": n["score"]["home"] if is_home else n["score"]["away"],
                    "ga": n["score"]["away"] if is_home else n["score"]["home"],
                })
            rows.sort(key=lambda r: r["date"], reverse=True)
            form[team] = rows

        return {"h2h": meetings, "form": form}
