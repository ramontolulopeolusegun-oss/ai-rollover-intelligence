"""
Data layer for AI Rollover Intelligence.

Two sources produce the same normalized Dataset schema:

* FootballDataClient — football-data.org v4 (free tier, X-Auth-Token),
  with file caching and a 10-req/min rate limiter.
* demo_dataset()     — deterministic synthetic data so the dashboard is
  fully functional before an API token is configured.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import threading
import time
from datetime import datetime, timedelta, timezone

import httpx

API_BASE = "https://api.football-data.org/v4"
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache")


# ============================================================================
# Normalized dataset schema
# ============================================================================
# {
#   "mode": "live" | "demo",
#   "generated_at": iso,
#   "matches": [ {id, competition:{code,name}, utc_date, status,
#                 home:{id,name}, away:{id,name},
#                 score:{home,away}|None } ],
#   "team_history": { team_name: [ {date, opponent, venue, gf, ga} ] },
#   "standings": { comp_code: { team_name: {position, played, won, draw, lost,
#                                           gf, ga, gd, points,
#                                           teams_in_comp} } },
#   "h2h": { (home, away): [ {date, home, away, hg, ag} ] },
# }


# ============================================================================
# football-data.org client (live mode)
# ============================================================================

class RateLimiter:
    """Max `per_minute` calls per rolling 60 s window."""

    def __init__(self, per_minute: int = 10):
        self.per_minute = per_minute
        self._stamps: list[float] = []
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                self._stamps = [s for s in self._stamps if now - s < 60.0]
                if len(self._stamps) < self.per_minute:
                    self._stamps.append(now)
                    return
                wait = 60.0 - (now - self._stamps[0]) + 0.2
            time.sleep(max(0.5, min(wait, 30.0)))


class FootballDataClient:
    provider = "football_data"
    label = "football-data.org v4"

    def __init__(self, token: str):
        self.token = token
        self.limiter = RateLimiter(10)
        self._http = httpx.Client(timeout=25.0)
        os.makedirs(CACHE_DIR, exist_ok=True)

    # ---- caching -----------------------------------------------------------
    def _cache_path(self, key: str) -> str:
        return os.path.join(CACHE_DIR, hashlib.sha1(key.encode()).hexdigest() + ".json")

    def _cache_get(self, key: str, ttl: int):
        path = self._cache_path(key)
        try:
            with open(path) as f:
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
    def _get(self, path: str, params: dict | None = None, ttl: int = 600):
        th = hashlib.sha1(self.token.encode()).hexdigest()[:12]
        key = f"fd|{th}|{path}|{json.dumps(params or {}, sort_keys=True)}"
        cached = self._cache_get(key, ttl)
        if cached is not None:
            return cached
        self.limiter.acquire()
        resp = self._http.get(f"{API_BASE}{path}", params=params,
                              headers={"X-Auth-Token": self.token})
        if resp.status_code == 429:
            time.sleep(20)
            self.limiter.acquire()
            resp = self._http.get(f"{API_BASE}{path}", params=params,
                                  headers={"X-Auth-Token": self.token})
        resp.raise_for_status()
        data = resp.json()
        self._cache_put(key, data)
        return data

    def ping(self) -> tuple[bool, str]:
        """Validate the token. Returns (ok, human-readable reason)."""
        try:
            self._get("/competitions", ttl=3600)
            return True, "ok"
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            if code in (400, 401, 403):
                return False, "Token rejected by football-data.org — it is invalid or deactivated."
            return False, f"football-data.org responded with HTTP {code} — try again in a moment."
        except Exception as e:
            return False, f"Could not reach football-data.org ({type(e).__name__})."

    # ---- normalization -----------------------------------------------------
    @staticmethod
    def _norm_match(m: dict) -> dict | None:
        home = m.get("homeTeam") or {}
        away = m.get("awayTeam") or {}
        if not home.get("name") or not away.get("name"):
            return None
        score = None
        ft = (m.get("score") or {}).get("fullTime") or {}
        if m.get("status") == "FINISHED" and ft.get("home") is not None:
            score = {"home": ft["home"], "away": ft["away"]}
        return {
            "id": str(m.get("id")),
            "competition": {
                "code": (m.get("competition") or {}).get("code") or "UNK",
                "name": (m.get("competition") or {}).get("name") or "Unknown",
            },
            "utc_date": m.get("utcDate"),
            "status": m.get("status", "SCHEDULED"),
            "home": {"id": str(home.get("id")), "name": home["name"]},
            "away": {"id": str(away.get("id")), "name": away["name"]},
            "score": score,
        }

    # ---- dataset builders --------------------------------------------------
    def build_dataset(self, date: str) -> dict:
        today = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=timezone.utc)

        raw = self._get("/matches", {"dateFrom": date, "dateTo": date}, ttl=1800)
        fixtures = [n for n in (self._norm_match(m) for m in raw.get("matches", [])) if n]
        fixtures = [f for f in fixtures if f["status"] in ("SCHEDULED", "TIMED", "IN_PLAY", "PAUSED")]

        # History window for form / momentum / context.
        h_from = (today - timedelta(days=45)).strftime("%Y-%m-%d")
        h_to = (today - timedelta(days=1)).strftime("%Y-%m-%d")
        raw_hist = self._get("/matches", {"dateFrom": h_from, "dateTo": h_to, "status": "FINISHED"},
                             ttl=3600)
        finished = [n for n in (self._norm_match(m) for m in raw_hist.get("matches", [])) if n and n["score"]]

        team_history: dict[str, list[dict]] = {}
        for m in finished:
            team_history.setdefault(m["home"]["name"], []).append({
                "date": m["utc_date"], "opponent": m["away"]["name"], "venue": "H",
                "gf": m["score"]["home"], "ga": m["score"]["away"],
            })
            team_history.setdefault(m["away"]["name"], []).append({
                "date": m["utc_date"], "opponent": m["home"]["name"], "venue": "A",
                "gf": m["score"]["away"], "ga": m["score"]["home"],
            })

        # Standings for each competition appearing today.
        standings: dict[str, dict] = {}
        for code in {f["competition"]["code"] for f in fixtures}:
            try:
                raw_s = self._get(f"/competitions/{code}/standings", ttl=43200)
                comp_table: dict[str, dict] = {}
                for block in raw_s.get("standings", []):
                    if block.get("type") != "TOTAL":
                        continue
                    rows = block.get("table", [])
                    for row in rows:
                        t = (row.get("team") or {}).get("name")
                        if not t:
                            continue
                        comp_table[t] = {
                            "position": row.get("position", 0),
                            "played": row.get("playedGames", 0),
                            "won": row.get("won", 0), "draw": row.get("draw", 0),
                            "lost": row.get("lost", 0), "gf": row.get("goalsFor", 0),
                            "ga": row.get("goalsAgainst", 0),
                            "gd": row.get("goalDifference", 0),
                            "points": row.get("points", 0),
                            "teams_in_comp": len(rows),
                        }
                if comp_table:
                    standings[code] = comp_table
            except Exception:
                continue  # degrade gracefully: strength factor falls back to neutral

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
        """Budgeted head-to-head lookup. Same shape as AllSportsClient.fetch_h2h."""
        try:
            raw = self._get(f"/matches/{match['id']}/head2head", {"limit": 5}, ttl=86400)
        except Exception:
            return None
        out = []
        for m in raw.get("matches", []):
            n = self._norm_match(m)
            if n and n["score"]:
                out.append({"date": n["utc_date"], "home": n["home"]["name"],
                            "away": n["away"]["name"], "hg": n["score"]["home"],
                            "ag": n["score"]["away"]})
        out.sort(key=lambda x: x["date"], reverse=True)
        return {"h2h": out, "form": {}}


# ============================================================================
# Demo dataset (deterministic, seeded by date)
# ============================================================================

TEAM_RATINGS = {
    # UEFA Champions League calibre
    "Real Madrid": 93, "Manchester City": 92, "Bayern München": 91, "Arsenal": 90,
    "Paris Saint-Germain": 90, "Barcelona": 90, "Liverpool": 89, "Inter": 88,
    "Atlético Madrid": 87, "Borussia Dortmund": 86, "Napoli": 85,
    "Bayer 04 Leverkusen": 85, "AC Milan": 84, "Chelsea": 84, "Juventus": 83,
    "Atalanta": 83, "Sporting CP": 83, "Newcastle United": 82, "RB Leipzig": 82,
    "Benfica": 82, "Porto": 81, "Marseille": 81, "PSV Eindhoven": 81, "Ajax": 79,
    "Galatasaray": 79,
    # English Championship
    "Leeds United": 76, "Southampton": 74, "Middlesbrough": 73,
    "Sheffield United": 73, "Norwich City": 72, "West Bromwich Albion": 72,
    "Coventry City": 71, "Bristol City": 70,
    # Brasileirão (season finale)
    "Palmeiras": 84, "Flamengo": 83, "Botafogo": 80, "São Paulo": 79,
    "Bahia": 78, "Grêmio": 77,
    # MLS Cup playoffs
    "Inter Miami": 80, "LA Galaxy": 77, "Columbus Crew": 78, "Seattle Sounders": 76,
}

COMPETITIONS = {
    "CL": {"name": "UEFA Champions League", "teams": [
        "Real Madrid", "Manchester City", "Bayern München", "Arsenal",
        "Paris Saint-Germain", "Barcelona", "Liverpool", "Inter",
        "Atlético Madrid", "Borussia Dortmund", "Napoli", "Bayer 04 Leverkusen",
        "AC Milan", "Chelsea", "Juventus", "Atalanta"]},
    "ELC": {"name": "EFL Championship", "teams": [
        "Leeds United", "Southampton", "Middlesbrough", "Sheffield United",
        "Norwich City", "West Bromwich Albion", "Coventry City", "Bristol City"]},
    "BSA": {"name": "Brasileirão Série A", "teams": [
        "Palmeiras", "Flamengo", "Botafogo", "São Paulo", "Bahia", "Grêmio"]},
    "MLS": {"name": "MLS Cup Playoffs", "teams": [
        "Inter Miami", "LA Galaxy", "Columbus Crew", "Seattle Sounders"]},
}

_FIXTURE_COUNTS = {"CL": 4, "ELC": 3, "BSA": 2, "MLS": 2}
_KICKOFFS_UTC = ["16:00", "17:30", "18:00", "19:00", "20:00", "20:45", "22:00"]


def _poisson(rng: random.Random, lam: float) -> int:
    lam = max(0.15, lam)
    k, p, cum = 0, math.exp(-lam), math.exp(-lam)
    while k < 7 and rng.random() > cum:
        k += 1
        p *= lam / k
        cum += p
    return k


def _sim_result(rng: random.Random, r_home: float, r_away: float) -> tuple[int, int]:
    adv = 3.5  # home advantage in rating points
    exp = 1.0 / (1.0 + 10 ** ((r_away - (r_home + adv)) / 24.0))
    lam_h = 0.35 + 2.4 * exp
    lam_a = 0.30 + 2.2 * (1 - exp)
    return _poisson(rng, lam_h), _poisson(rng, lam_a)


def demo_dataset(date: str) -> dict:
    """Deterministic synthetic dataset for any date — stable across calls."""
    base = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    seed = int(hashlib.sha1(date.encode()).hexdigest()[:8], 16)

    # ---- fixtures for the requested date -----------------------------------
    fixtures = []
    fid = seed
    for code, comp in COMPETITIONS.items():
        rng = random.Random(f"{seed}|{code}")
        teams = comp["teams"][:]
        rng.shuffle(teams)
        n_pairs = min(_FIXTURE_COUNTS[code], len(teams) // 2)
        times = _KICKOFFS_UTC[:]
        rng.shuffle(times)
        for i in range(n_pairs):
            fid += 1
            home, away = teams[2 * i], teams[2 * i + 1]
            hh, mm = times[i % len(times)].split(":")
            kickoff = base.replace(hour=int(hh), minute=int(mm))
            fixtures.append({
                "id": f"demo-{fid}",
                "competition": {"code": code, "name": comp["name"]},
                "utc_date": kickoff.isoformat().replace("+00:00", "Z"),
                "status": "TIMED",
                "home": {"id": f"d-{home}", "name": home},
                "away": {"id": f"d-{away}", "name": away},
                "score": None,
            })

    involved = {t for f in fixtures for t in (f["home"]["name"], f["away"]["name"])}

    # ---- team histories (6 prior matches each) -----------------------------
    team_history: dict[str, list[dict]] = {}
    for team in sorted(involved):
        comp_code = next(c for c, v in COMPETITIONS.items() if team in v["teams"])
        rng = random.Random(f"{seed}|hist|{team}")
        pool = [t for t in COMPETITIONS[comp_code]["teams"] if t != team]
        opponents = rng.sample(pool, k=min(6, len(pool)))
        history = []
        day = 3
        for j, opp in enumerate(opponents):
            r_team = TEAM_RATINGS.get(team, 75)
            r_opp = TEAM_RATINGS.get(opp, 75)
            venue = "H" if j % 2 == 0 else "A"
            if venue == "H":
                gf, ga = _sim_result(rng, r_team, r_opp)
            else:
                ga, gf = _sim_result(rng, r_opp, r_team)
            history.append({
                "date": (base - timedelta(days=day)).isoformat().replace("+00:00", "Z"),
                "opponent": opp, "venue": venue, "gf": gf, "ga": ga,
            })
            day += rng.choice([3, 4, 4, 5])
        team_history[team] = history

    # ---- standings ----------------------------------------------------------
    standings: dict[str, dict] = {}
    for code, comp in COMPETITIONS.items():
        rng = random.Random(f"{seed}|table|{code}")
        teams = comp["teams"][:]
        ordered = sorted(teams, key=lambda t: TEAM_RATINGS.get(t, 75) + rng.uniform(-6, 6),
                         reverse=True)
        played = 14 if code != "CL" else 5
        table = {}
        for pos, t in enumerate(ordered, start=1):
            r = TEAM_RATINGS.get(t, 75)
            rng2 = random.Random(f"{seed}|row|{code}|{t}")
            strength = (r - 70) / 25.0
            wins = max(0, min(played, round(played * (0.18 + 0.5 * strength) + rng2.uniform(-1.5, 1.5))))
            draws = max(0, min(played - wins, round(rng2.uniform(1, 5))))
            losses = played - wins - draws
            gf = round(played * (0.8 + 1.2 * strength) + rng2.uniform(-3, 3))
            ga = round(played * (1.7 - 1.1 * strength) + rng2.uniform(-3, 3))
            table[t] = {
                "position": pos, "played": played, "won": wins, "draw": draws,
                "lost": losses, "gf": max(0, gf), "ga": max(0, ga),
                "gd": max(0, gf) - max(0, ga), "points": wins * 3 + draws,
                "teams_in_comp": len(ordered),
            }
        standings[code] = table

    # ---- head-to-head --------------------------------------------------------
    h2h: dict[tuple, list[dict]] = {}
    for f in fixtures:
        home, away = f["home"]["name"], f["away"]["name"]
        rng = random.Random(f"{seed}|h2h|{home}|{away}")
        meetings = []
        for k in range(3):
            day = 180 + 240 * k + rng.randint(0, 60)
            h2h_home = home if k % 2 == 0 else away
            h2h_away = away if k % 2 == 0 else home
            hg, ag = _sim_result(rng, TEAM_RATINGS.get(h2h_home, 75),
                                 TEAM_RATINGS.get(h2h_away, 75))
            meetings.append({
                "date": (base - timedelta(days=day)).isoformat().replace("+00:00", "Z"),
                "home": h2h_home, "away": h2h_away, "hg": hg, "ag": ag,
            })
        meetings.sort(key=lambda m: m["date"], reverse=True)
        h2h[(home, away)] = meetings

    return {
        "mode": "demo",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "matches": fixtures,
        "team_history": team_history,
        "standings": standings,
        "h2h": h2h,
    }
