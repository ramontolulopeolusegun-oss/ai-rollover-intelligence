"""
AI Rollover Intelligence — explainable multi-factor match scoring model.

Every probability the dashboard shows is produced here from six transparent
factors. Nothing is a black box: each factor returns a 0-100 index per team,
the weighted difference becomes a match edge, and the edge maps to
probabilities through a fixed logistic calibration.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

# ----------------------------------------------------------------------------
# Factor registry: (key, label, weight, description)
# ----------------------------------------------------------------------------
FACTORS = [
    ("form", "Recent Form", 0.26,
     "Recency-weighted points-per-game over each team's last 6 matches."),
    ("strength", "Table Strength", 0.22,
     "League position, season points-per-game and goal difference."),
    ("venue", "Home/Away Split", 0.17,
     "Home PPG of the hosts vs away PPG of the visitors, last 6 at that venue."),
    ("momentum", "Momentum", 0.13,
     "Goal-difference trend, unbeaten/scoring runs over the last 5."),
    ("context", "Rest & Congestion", 0.11,
     "Days rest since last match and fixture congestion this week."),
    ("h2h", "Head-to-Head", 0.11,
     "Points share across the last 5 meetings of the two clubs."),
]

WEIGHTS = {k: w for k, _, w, _ in FACTORS}
LABELS = {k: l for k, l, _, _ in FACTORS}

EDGE_SCALE = 3.4          # logistic steepness for edge -> probability
BASELINE_SCALE = 0.60     # strength-only edge scale (market-consensus proxy)


def _clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def _parse_date(iso: str) -> datetime:
    s = iso.replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _ppg(results: list[dict]) -> float:
    if not results:
        return 0.0
    pts = sum(3 if r["gf"] > r["ga"] else 1 if r["gf"] == r["ga"] else 0 for r in results)
    return pts / len(results)


def _recent(history: list[dict], n: int = 6, venue: str | None = None,
            before: datetime | None = None) -> list[dict]:
    """History records are dicts: {date, opponent, venue('H'/'A'), gf, ga}."""
    items = [m for m in history if venue is None or m["venue"] == venue]
    if before is not None:
        items = [m for m in items if _parse_date(m["date"]) < before]
    items.sort(key=lambda m: m["date"], reverse=True)
    return items[:n]


# ----------------------------------------------------------------------------
# Factor index builders — each returns (index 0-100, note str)
# ----------------------------------------------------------------------------

def form_index(history: list[dict], before: datetime) -> tuple[float, str]:
    recent = _recent(history, 6, before=before)
    if not recent:
        return 50.0, "No recent matches on record."
    weights = [1.0, 0.88, 0.77, 0.67, 0.58, 0.50][: len(recent)]
    pts = [3 if m["gf"] > m["ga"] else 1 if m["gf"] == m["ga"] else 0 for m in recent]
    wppg = sum(w * p for w, p in zip(weights, pts)) / sum(weights)
    gf = sum(m["gf"] for m in recent)
    ga = sum(m["ga"] for m in recent)
    return _clamp(wppg * 25), f"{wppg:.2f} weighted PPG over last {len(recent)} ({gf} scored, {ga} conceded)"


def venue_index(history: list[dict], is_home: bool, before: datetime) -> tuple[float, str]:
    venue = "H" if is_home else "A"
    label = "home" if is_home else "away"
    recent = _recent(history, 6, venue=venue, before=before)
    if not recent:
        return 50.0, f"No {label} matches on record."
    ppg = _ppg(recent)
    gf = sum(m["gf"] for m in recent) / len(recent)
    return _clamp(ppg * 25), f"{ppg:.2f} PPG in last {len(recent)} {label} matches ({gf:.1f} goals/game)"


def strength_index(standing: dict | None) -> tuple[float, str]:
    if not standing:
        return 50.0, "No league table position available."
    played = max(1, standing.get("played", 0))
    pos = standing.get("position", 1)
    teams = standing.get("teams_in_comp") or max(pos, 20)
    pos_score = 100.0 * (1.0 - (pos - 1) / max(1, teams - 1))
    ppg_score = _clamp((standing.get("points", 0) / played) * 25)
    gdpg = standing.get("gd", 0) / played
    gd_score = _clamp(50.0 + max(-50.0, min(50.0, gdpg * 18.0)))
    score = 0.45 * pos_score + 0.35 * ppg_score + 0.20 * gd_score
    return score, f"#{pos} in table, {standing.get('points', 0)} pts / {played} played, GD {standing.get('gd', 0):+d}"


def h2h_index(meetings: list[dict], team: str, opponent: str) -> tuple[float, str]:
    """Meetings: [{date, home, away, hg, ag}] most recent first."""
    if not meetings:
        return 50.0, "No recent head-to-head meetings."
    pts = 0
    total = 0
    for m in meetings[:5]:
        total += 3
        if m["home"] == team:
            pts += 3 if m["hg"] > m["ag"] else 1 if m["hg"] == m["ag"] else 0
        else:
            pts += 3 if m["ag"] > m["hg"] else 1 if m["hg"] == m["ag"] else 0
    share = pts / total
    return 50.0 + (share - 0.5) * 100.0, f"{pts}/{total} points taken in last {min(5, len(meetings))} meetings"


def momentum_index(history: list[dict], before: datetime) -> tuple[float, str]:
    recent = _recent(history, 5, before=before)
    if not recent:
        return 50.0, "No recent matches on record."
    gdpg = sum(m["gf"] - m["ga"] for m in recent) / len(recent)
    score = 50.0 + max(-50.0, min(50.0, gdpg * 16.0))
    unbeaten = 0
    for m in recent:
        if m["gf"] >= m["ga"]:
            unbeaten += 1
        else:
            break
    scoring = sum(1 for m in recent if m["gf"] > 0)
    score += min(12.0, unbeaten * 4.0)
    score += min(6.0, max(0.0, scoring - 3) * 3.0)
    return _clamp(score), f"{gdpg:+.2f} goal diff/game last {len(recent)}, unbeaten run {unbeaten}, scored in {scoring}/{len(recent)}"


def context_index(history: list[dict], before: datetime) -> tuple[float, str]:
    recent = _recent(history, 6, before=before)
    if not recent:
        return 85.0, "Rest profile unavailable — assumed normal."
    last = _parse_date(recent[0]["date"])
    rest = (before - last).days
    if rest <= 2:
        score = 55.0
    elif rest == 3:
        score = 72.0
    elif rest <= 6:
        score = 100.0
    elif rest <= 9:
        score = 92.0
    else:
        score = 86.0
    week = [m for m in recent if (before - _parse_date(m["date"])).days <= 7]
    congestion_penalty = max(0, len(week) - 2) * 6.0
    score -= congestion_penalty
    note = f"{rest} days rest"
    if congestion_penalty:
        note += f", {len(week)} matches in last 7 days (congested)"
    return _clamp(score), note


# ----------------------------------------------------------------------------
# Probability calibration
# ----------------------------------------------------------------------------

def probs_from_edge(edge: float) -> tuple[float, float, float]:
    """Edge in roughly [-1, 1], positive favours the home side."""
    draw_base = 0.30 - 0.12 * min(1.0, abs(edge))
    s = 1.0 / (1.0 + math.exp(-EDGE_SCALE * edge))
    p_home = (1 - draw_base) * s
    p_away = (1 - draw_base) * (1 - s)
    return p_home, draw_base, p_away


def score_match(match: dict, dataset: dict) -> dict:
    """Score one fixture. Returns a fully explained scoring record."""
    history = dataset.get("team_history", {})
    standings = dataset.get("standings", {})
    h2h_map = dataset.get("h2h", {})

    home, away = match["home"]["name"], match["away"]["name"]
    kickoff = _parse_date(match["utc_date"])
    comp_code = match["competition"]["code"]

    h_hist = history.get(home, [])
    a_hist = history.get(away, [])
    h_stand = standings.get(comp_code, {}).get(home)
    a_stand = standings.get(comp_code, {}).get(away)
    meetings = h2h_map.get((home, away)) or h2h_map.get((away, home)) or []

    factor_rows = []
    notes: list[str] = []
    weighted_edge = 0.0
    active_weight = 0.0

    inputs = {
        "form": (form_index(h_hist, kickoff), form_index(a_hist, kickoff)),
        "venue": (venue_index(h_hist, True, kickoff), venue_index(a_hist, False, kickoff)),
        "strength": (strength_index(h_stand), strength_index(a_stand)),
        "momentum": (momentum_index(h_hist, kickoff), momentum_index(a_hist, kickoff)),
        "context": (context_index(h_hist, kickoff), context_index(a_hist, kickoff)),
        "h2h": (h2h_index(meetings, home, away), h2h_index(meetings, away, home)),
    }

    h2h_available = bool(meetings)
    for key, label, weight, _desc in FACTORS:
        if key == "h2h" and not h2h_available:
            continue  # weight renormalises across the remaining factors
        (hi, hn), (ai, an) = inputs[key]
        edge_f = (hi - ai) / 100.0
        weighted_edge += weight * edge_f
        active_weight += weight
        factor_rows.append({
            "key": key, "label": label, "weight": weight,
            "home": round(hi, 1), "away": round(ai, 1),
            "edge": round(edge_f, 3), "contribution": round(weight * edge_f, 4),
            "home_note": hn, "away_note": an,
        })

    if active_weight > 0:
        edge = weighted_edge / active_weight * (sum(w for _, _, w, _ in FACTORS))
    else:
        edge = 0.0

    p_home, p_draw, p_away = probs_from_edge(edge)

    # Baseline = what table strength alone implies (a consensus-proxy).
    strength_edge = BASELINE_SCALE * (inputs["strength"][0][0] - inputs["strength"][1][0]) / 100.0
    b_home, b_draw, b_away = probs_from_edge(strength_edge)

    known = len(_recent(h_hist, 6, before=kickoff)) + len(_recent(a_hist, 6, before=kickoff))
    data_quality = 0.72 + 0.28 * min(1.0, known / 12.0)

    # Narrative explanation from the strongest contributing factors.
    ranked = sorted(factor_rows, key=lambda r: abs(r["contribution"]), reverse=True)
    meaningful = [r for r in ranked if abs(r["contribution"]) >= 0.006]
    if not meaningful:
        narrative = (
            "Insufficient recent data on both sides — this estimate reflects the "
            "model's neutral prior rather than team-specific evidence. "
            "Treat as low-evidence."
        )
    else:
        home_favoured = edge > 0
        leader = home if home_favoured else away
        trailer = away if home_favoured else home
        direction = "edge to" if abs(edge) > 0.05 else "narrow lean to"
        narrative = (
            f"{leader} hold the {direction} {trailer} on the composite model. "
        )
        for r in meaningful[:3]:
            who = home if r["contribution"] > 0 else away
            note = r["home_note"] if r["contribution"] > 0 else r["away_note"]
            narrative += f"{r['label']} favours {who} ({note}). "
        if not h2h_available:
            narrative += "Head-to-head data unavailable, so that factor was excluded."

    factor_rows.sort(key=lambda r: abs(r["contribution"]), reverse=True)

    return {
        "match_id": match["id"],
        "competition": match["competition"],
        "utc_date": match["utc_date"],
        "status": match["status"],
        "home": {"name": home, "standing": h_stand},
        "away": {"name": away, "standing": a_stand},
        "edge": round(edge, 4),
        "probabilities": {"home": round(p_home, 4), "draw": round(p_draw, 4), "away": round(p_away, 4)},
        "baseline": {"home": round(b_home, 4), "draw": round(b_draw, 4), "away": round(b_away, 4)},
        "data_quality": round(data_quality, 3),
        "factors": factor_rows,
        "narrative": narrative.strip(),
    }
