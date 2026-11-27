import json
import re
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import requests


def _parse_json_list(value: Any) -> List[Any]:
    """Parse Polymarket list fields that may arrive as JSON strings or lists."""
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _extract_match_date(question: str, end_date: Optional[str]) -> Optional[str]:
    """Extract YYYY-MM-DD from question text if present, else fallback to end_date."""
    match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", question or "")
    if match:
        return match.group(1)
    if end_date:
        return str(end_date)[:10]
    return None


def _classify_market(question: str, event_slug: str) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
    """
    Classify a market and extract (market_type, team_1, team_2, side).
    market_type is one of: 'match_1x2', 'futures', 'other'.
    side is one of: 'home', 'draw', 'away', or None.
    """
    q = (question or "").strip()
    q_lower = q.lower()
    slug_lower = (event_slug or "").lower()

    # Outright / championship / futures markets
    if any(k in q_lower for k in ["championship", "winner", "to win", "relegated", "golden boot", "trophy"]) and " vs " not in q_lower and " vs. " not in q_lower:
        if "win on 202" not in q_lower and "end in a draw" not in q_lower:
            return "futures", None, None, None

    # Draw sub-market: "Will <Team A> vs. <Team B> end in a draw?"
    draw_match = re.match(r"^will\s+(.+?)\s+vs\.?\s+(.+?)\s+end in a draw\??$", q_lower)
    if draw_match:
        t1 = re.sub(r"\s+on\s+\d{4}-\d{2}-\d{2}$", "", draw_match.group(1)).strip()
        t2 = re.sub(r"\s+on\s+\d{4}-\d{2}-\d{2}$", "", draw_match.group(2)).strip()
        return "match_1x2", t1, t2, "draw"

    # Win sub-market: "Will <Team> win on YYYY-MM-DD?" or "Will <Team> win..."
    win_match = re.match(r"^will\s+(.+?)\s+win(?:\s+on\s+\d{4}-\d{2}-\d{2})?\??$", q_lower)
    if win_match:
        team = win_match.group(1).strip()
        # Try to pull both teams from event_slug if formatted like epl-cry-rso-2026-11-26
        slug_parts = slug_lower.split("-")
        if len(slug_parts) >= 4:
            return "match_1x2", team, slug_parts[2], "win_candidate"
        return "match_1x2", team, None, "win_candidate"

    return "other", None, None, None


class PolymarketScraper:
    """
    Scrapes soccer/football market odds and prediction metrics
    from Polymarket's public Gamma API.
    """

    def __init__(self):
        self.api_url = "https://gamma-api.polymarket.com/events"

    def fetch_football_markets(self, limit: int = 50) -> pd.DataFrame:
        params = {
            "limit": limit,
            "active": True,
            "closed": False,
            "tag_slug": "soccer",
            "order": "volume24hr",
            "ascending": False,
        }

        try:
            response = requests.get(self.api_url, params=params, timeout=10)
            response.raise_for_status()
            events = response.json()

            parsed_markets: List[Dict[str, Any]] = []
            scraped_at = pd.Timestamp.now(tz="UTC")

            for event in events:
                title = event.get("title", "")
                event_slug = event.get("slug", "")
                markets = event.get("markets", [])

                for market in markets:
                    question = market.get("question", title)
                    end_date = (
                        market.get("endDate")
                        or market.get("end_date")
                        or event.get("endDate")
                    )

                    raw_prices = _parse_json_list(market.get("outcomePrices", []))
                    raw_outcomes = _parse_json_list(market.get("outcomes", []))

                    float_prices: List[float] = []
                    for p in raw_prices:
                        try:
                            float_prices.append(float(p))
                        except (TypeError, ValueError):
                            pass

                    yes_prob = float_prices[0] if len(float_prices) >= 1 else None
                    no_prob = float_prices[1] if len(float_prices) >= 2 else None

                    market_type, team_1, team_2, side = _classify_market(question, event_slug)
                    match_date = _extract_match_date(question, end_date)

                    parsed_markets.append({
                        "market_id": market.get("id"),
                        "event_id": event.get("id"),
                        "event_title": title,
                        "event_slug": event_slug,
                        "question": question,
                        "market_type": market_type,
                        "match_date": match_date,
                        "team_1": team_1,
                        "team_2": team_2,
                        "side": side,
                        "yes_prob": yes_prob,
                        "no_prob": no_prob,
                        "outcomes": raw_outcomes,
                        "prices": float_prices,
                        "volume": float(market.get("volume") or 0.0),
                        "scraped_at": scraped_at,
                    })

            return pd.DataFrame(parsed_markets)

        except Exception as e:
            print(f"Error fetching data from Polymarket API: {e}")
            return pd.DataFrame()

    @staticmethod
    def build_match_1x2_table(markets_df: pd.DataFrame) -> pd.DataFrame:
        """
        Consolidates binary match sub-markets (Team A win, Draw, Team B win)
        per event into a single 1X2 row, keeping league and canonical match date.
        """
        if markets_df.empty:
            return pd.DataFrame()

        match_df = markets_df[markets_df["market_type"] == "match_1x2"].copy()
        if match_df.empty:
            return pd.DataFrame()

        # Extract league code and canonical match date from event_slug when possible
        match_df["league"] = match_df["event_slug"].fillna("").apply(
            lambda s: s.split("-")[0].lower() if "-" in s else None
        )
        slug_dates = match_df["event_slug"].fillna("").str.extract(r"(\d{4}-\d{2}-\d{2})")[0]
        match_df["canonical_date"] = slug_dates.fillna(match_df["match_date"])

        rows: List[Dict[str, Any]] = []
        for (event_id, event_slug, league, canonical_date), grp in match_df.groupby(
                ["event_id", "event_slug", "league", "canonical_date"], dropna=False
        ):
            draw_rows = grp[grp["side"] == "draw"]
            win_rows = grp[grp["side"] == "win_candidate"]

            p_draw_raw = draw_rows["yes_prob"].iloc[0] if not draw_rows.empty else None

            # Sort win candidate markets by probability descending
            win_rows = win_rows.sort_values("yes_prob", ascending=False)
            team_a = win_rows["team_1"].iloc[0] if len(win_rows) >= 1 else None
            p_a_raw = win_rows["yes_prob"].iloc[0] if len(win_rows) >= 1 else None

            team_b = win_rows["team_1"].iloc[1] if len(win_rows) >= 2 else None
            p_b_raw = win_rows["yes_prob"].iloc[1] if len(win_rows) >= 2 else None

            # Normalize probabilities if all three legs are present and > 0
            if all(v is not None for v in [p_a_raw, p_draw_raw, p_b_raw]):
                total_raw = p_a_raw + p_draw_raw + p_b_raw
                if total_raw > 0:
                    p_a_norm = p_a_raw / total_raw
                    p_draw_norm = p_draw_raw / total_raw
                    p_b_norm = p_b_raw / total_raw
                else:
                    p_a_norm = p_draw_norm = p_b_norm = None
            else:
                p_a_norm = p_draw_norm = p_b_norm = None

            rows.append({
                "event_id": event_id,
                "event_slug": event_slug,
                "league": league,
                "match_date": canonical_date,
                "team_a": team_a,
                "team_b": team_b,
                "p_team_a_raw": p_a_raw,
                "p_draw_raw": p_draw_raw,
                "p_team_b_raw": p_b_raw,
                "p_team_a_norm": p_a_norm,
                "p_draw_norm": p_draw_norm,
                "p_team_b_norm": p_b_norm,
                "total_volume": grp["volume"].sum(),
                "num_submarkets": len(grp),
                "scraped_at": grp["scraped_at"].max(),
            })

        return pd.DataFrame(rows)


if __name__ == "__main__":
    scraper = PolymarketScraper()
    raw_df = scraper.fetch_football_markets(limit=25)

    print("\n--- PARSED MARKETS SUMMARY ---")
    if not raw_df.empty:
        print(raw_df["market_type"].value_counts(dropna=False))
        print("\nSample match markets:")
        m_df = raw_df[raw_df["market_type"] == "match_1x2"]
        print(m_df[["match_date", "question", "yes_prob", "volume"]].head(10).to_string())

        match_1x2_df = scraper.build_match_1x2_table(raw_df)
        print("\n--- CONSOLIDATED 1X2 MATCH TABLE ---")
        if not match_1x2_df.empty:
            print(match_1x2_df.to_string())
        else:
            print("No multi-leg 1X2 match events found in this sample.")
    else:
        print("No active soccer markets found or API request failed.")