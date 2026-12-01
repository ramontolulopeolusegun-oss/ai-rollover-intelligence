---
title: AI Rollover Intelligence
emoji: 🏆
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# AI Rollover Intelligence

Automatic football fixture scanning with an explainable six-factor model that
selects the top three daily picks for a rollover strategy.

- Live data: AllSportsAPI (or football-data.org) — auto-detected
- Explainable scoring: form, table strength, home/away split, momentum, rest,
  head-to-head — every pick shows its full factor breakdown
- Tunable risk dial: conservative ↔ aggressive
- PIN-protected dashboard

Secrets (set in the Space settings): `ALLSPORTS_API_KEY`, `ROLLOVER_PIN`.
