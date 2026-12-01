"""
Top-3 selection with a tunable risk dial.

Market expansion, risk-aware scoring, thresholding, competition diversification
and the combined-rollover (accumulator) summary all live here.
"""
from __future__ import annotations

import math

MARKET_DEFS = {
    "HOME":  ("Home Win", "home"),
    "DRAW":  ("Draw", "draw"),
    "AWAY":  ("Away Win", "away"),
    "DC_HD": ("Double Chance — Home/Draw", ("home", "draw")),
    "DC_AD": ("Double Chance — Away/Draw", ("away", "draw")),
    "DC_HA": ("Double Chance — Home/Away", ("home", "away")),
}

MAX_ODDS = 6.0  # implied-odds display cap so no single pick dominates the blend


def _market_prob(probs: dict, key) -> float:
    if isinstance(key, tuple):
        return sum(probs[k] for k in key)
    return probs[key]


def expand_markets(scored: list[dict], risk: float) -> list[dict]:
    """Attach market candidates + pick scores to each scored fixture."""
    out = []
    for fx in scored:
        probs = fx["probabilities"]
        base = fx["baseline"]
        dq = fx["data_quality"]
        markets = []
        for mkey, (mlabel, k) in MARKET_DEFS.items():
            is_dc = isinstance(k, tuple)
            p_raw = _market_prob(probs, k)
            # Data-quality discount: pull probability toward the uninformed
            # value (1/3 per outcome for 1X2, 2/3 for a double-chance).
            uniform = 2.0 / 3.0 if is_dc else 1.0 / 3.0
            p = p_raw * dq + (1 - dq) * uniform
            p = min(p, 0.99 if is_dc else 0.95)
            pb = _market_prob(base, k)
            edge = p - pb
            odds = min(MAX_ODDS, 1.0 / max(p, 0.02))
            # Conservative: rank by confidence. Aggressive: boost where the
            # full model diverges positively from table-strength baseline.
            value_boost = p * (1.0 + 3.0 * max(0.0, edge))
            pick_score = (1 - risk) * p + risk * value_boost
            markets.append({
                "market": mkey, "label": mlabel,
                "prob": round(p, 4), "baseline_prob": round(pb, 4),
                "edge": round(edge, 4), "implied_odds": round(odds, 2),
                "pick_score": round(pick_score, 4),
            })
        markets.sort(key=lambda m: m["pick_score"], reverse=True)
        entry = dict(fx)
        entry["markets"] = markets
        entry["best_market"] = markets[0]
        out.append(entry)
    return out


def threshold_for(risk: float) -> float:
    """Conservative (0) needs ~72% confidence; aggressive (1) accepts ~45%."""
    return 0.72 - 0.27 * risk


def select_top3(expanded: list[dict], risk: float) -> dict:
    thr = threshold_for(risk)
    dq_floor = 0.80  # demand real evidence before a pick can qualify

    def pool_at(t: float, d: float) -> list[dict]:
        return [fx for fx in expanded
                if fx["best_market"]["prob"] >= t and fx["data_quality"] >= d]

    pool = pool_at(thr, dq_floor)
    speculative = False
    while len(pool) < 3 and (thr > 0.44 or dq_floor > 0.72):
        speculative = True
        thr = max(0.44, thr - 0.05)
        dq_floor = max(0.72, dq_floor - 0.04)
        pool = pool_at(thr, dq_floor)

    # Earlier kickoffs win ties so a rollover can chain same-day.
    pool.sort(key=lambda f: (-f["best_market"]["pick_score"], f["utc_date"]))

    # Diversify across competitions when a rival is within 8% of the leader.
    picks: list[dict] = []
    used_comps: set[str] = set()
    remaining = pool[:]
    while remaining and len(picks) < 3:
        top_score = remaining[0]["best_market"]["pick_score"]
        best_i, best = 0, remaining[0]
        for i, fx in enumerate(remaining):
            if (fx["competition"]["code"] not in used_comps
                    and fx["best_market"]["pick_score"] >= top_score * 0.92):
                best_i, best = i, fx
                break  # highest-scoring diversifying candidate
        picks.append(best)
        used_comps.add(best["competition"]["code"])
        remaining.pop(best_i)

    # Rank strictly by pick score once the diverse set is chosen.
    picks.sort(key=lambda f: -f["best_market"]["pick_score"])
    if any(p["data_quality"] < 0.80 for p in picks):
        speculative = True

    combined = 1.0
    implied = 1.0
    for p in picks:
        prob = p["best_market"]["prob"]
        combined *= prob
        implied *= 1.0 / max(prob, 0.02)

    return {
        "risk": round(risk, 2),
        "threshold": round(threshold_for(risk), 2),
        "speculative": speculative,
        "picks": [{
            "rank": i + 1,
            "match_id": p["match_id"],
            "competition": p["competition"],
            "utc_date": p["utc_date"],
            "home": p["home"]["name"],
            "away": p["away"]["name"],
            "selection": p["best_market"]["label"],
            "market": p["best_market"]["market"],
            "confidence": p["best_market"]["prob"],
            "model_edge": p["best_market"]["edge"],
            "implied_odds": p["best_market"]["implied_odds"],
            "pick_score": p["best_market"]["pick_score"],
            "probabilities": p["probabilities"],
            "factors": p["factors"],
            "narrative": p["narrative"],
            "data_quality": p["data_quality"],
            "alt_markets": p["markets"][1:4],
        } for i, p in enumerate(picks)],
        "acca": {
            "legs": len(picks),
            "combined_confidence": round(combined, 4),
            "implied_odds": round(implied, 2),
        },
    }
