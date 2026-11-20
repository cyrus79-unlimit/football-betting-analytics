import json
import re
from typing import Any, List, Optional, Tuple
import pandas as pd

from src.dala_loader import TEAM_ALIASES, normalize_team


def _parse_list_field(val: Any) -> List[Any]:
    if isinstance(val, list):
        return val
    if isinstance(val, str) and val.strip():
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _extract_teams_from_text(text: str, known_teams: List[str]) -> Tuple[Optional[str], Optional[str]]:
    norm_text = " ".join(re.sub(r"[^a-z0-9\s-]", " ", str(text).lower().replace("-", " ")).split())
    alias_map = {**TEAM_ALIASES, **{t: t for t in known_teams}}

    matches: List[Tuple[int, str]] = []
    for phrase, canonical in alias_map.items():
        if re.search(rf"\b{re.escape(phrase)}\b", norm_text):
            pos = norm_text.find(phrase)
            matches.append((pos, canonical))

    matches.sort(key=lambda x: x[0])
    unique_teams: List[str] = []
    for _, team in matches:
        if team not in unique_teams:
            unique_teams.append(team)

    if len(unique_teams) >= 2:
        return unique_teams[0], unique_teams[1]
    if len(unique_teams) == 1:
        return unique_teams[0], None
    return None, None


def prepare_polymarket_df(markets_df: pd.DataFrame) -> pd.DataFrame:
    if markets_df is None or markets_df.empty:
        return pd.DataFrame(columns=[
            "market_id", "question", "event_slug", "market_date",
            "team_a_norm", "team_b_norm", "volume", "top_outcome", "top_price", "scraped_at"
        ])

    df = markets_df.copy()
    df["market_date"] = pd.to_datetime(df.get("end_date"), errors="coerce").dt.normalize()
    df["volume"] = pd.to_numeric(df.get("volume"), errors="coerce").fillna(0.0)

    known_teams = sorted(set(TEAM_ALIASES.values()))
    extracted = df.apply(
        lambda r: _extract_teams_from_text(f"{r.get('question', '')} {r.get('event_slug', '')}", known_teams),
        axis=1,
    )
    df["team_a_norm"] = [t[0] for t in extracted]
    df["team_b_norm"] = [t[1] for t in extracted]

    top_outcomes: List[Optional[str]] = []
    top_prices: List[Optional[float]] = []

    for _, row in df.iterrows():
        outcomes = _parse_list_field(row.get("outcomes"))
        prices = _parse_list_field(row.get("prices"))
        numeric_prices: List[Tuple[str, float]] = []

        for idx, p in enumerate(prices):
            try:
                val = float(p)
                label = str(outcomes[idx]) if idx < len(outcomes) else f"outcome_{idx}"
                numeric_prices.append((label, val))
            except (TypeError, ValueError):
                continue

        if numeric_prices:
            best_label, best_val = max(numeric_prices, key=lambda x: x[1])
            top_outcomes.append(best_label)
            top_prices.append(best_val)
        else:
            top_outcomes.append(None)
            top_prices.append(None)

    df["top_outcome"] = top_outcomes
    df["top_price"] = top_prices
    return df.sort_values("volume", ascending=False).reset_index(drop=True)


def merge_matches_and_markets(matches_df: pd.DataFrame, markets_df: pd.DataFrame) -> pd.DataFrame:
    base = matches_df.copy()
    base["match_date"] = pd.to_datetime(base["date"], errors="coerce").dt.normalize()
    base["home_team_norm"] = base["home_team_norm"].apply(normalize_team)
    base["away_team_norm"] = base["away_team_norm"].apply(normalize_team)

    pm = prepare_polymarket_df(markets_df)
    if pm.empty:
        base["has_polymarket_match"] = False
        return base

    # Keep highest-volume market per normalized team pair
    pm_valid = pm.dropna(subset=["team_a_norm", "team_b_norm"]).copy()
    if pm_valid.empty:
        base["has_polymarket_match"] = False
        return base

    pm_dedup = pm_valid.drop_duplicates(subset=["team_a_norm", "team_b_norm"], keep="first")

    merged = base.merge(
        pm_dedup[[
            "team_a_norm", "team_b_norm", "market_id", "question",
            "event_slug", "volume", "top_outcome", "top_price", "scraped_at"
        ]],
        left_on=["home_team_norm", "away_team_norm"],
        right_on=["team_a_norm", "team_b_norm"],
        how="left",
        validate="many_to_one",
    )
    merged["has_polymarket_match"] = merged["market_id"].notna()
    return merged