import pandas as pd

# Lookup dictionary mapping raw/lowercase club variants to canonical names
TEAM_ALIASES = {
    "arsenal": "Arsenal",
    "arsenal fc": "Arsenal",
    "aston villa": "Aston Villa",
    "aston villa fc": "Aston Villa",
    "afc bournemouth": "Bournemouth",
    "bournemouth": "Bournemouth",
    "brentford": "Brentford",
    "brentford fc": "Brentford",
    "brighton & hove albion": "Brighton",
    "brighton": "Brighton",
    "burnley": "Burnley",
    "burnley fc": "Burnley",
    "chelsea": "Chelsea",
    "chelsea fc": "Chelsea",
    "crystal palace": "Crystal Palace",
    "crystal palace fc": "Crystal Palace",
    "everton": "Everton",
    "everton fc": "Everton",
    "fulham": "Fulham",
    "fulham fc": "Fulham",
    "leeds united": "Leeds",
    "leeds": "Leeds",
    "liverpool": "Liverpool",
    "liverpool fc": "Liverpool",
    "manchester city": "Man City",
    "man city": "Man City",
    "manchester united": "Man United",
    "man united": "Man United",
    "newcastle united": "Newcastle",
    "newcastle": "Newcastle",
    "nottingham forest": "Nott'm Forest",
    "nottingham forest fc": "Nott'm Forest",
    "nott'm forest": "Nott'm Forest",
    "sunderland": "Sunderland",
    "sunderland afc": "Sunderland",
    "tottenham hotspur": "Tottenham",
    "tottenham": "Tottenham",
    "west ham united": "West Ham",
    "west ham": "West Ham",
    "wolverhampton wanderers": "Wolves",
    "wolves": "Wolves",
}


def normalize_team_name(name: str) -> str:
    """Normalize a raw team string to its canonical club name."""
    # Return empty string for non-string inputs (e.g., NaN or None)
    if not isinstance(name, str):
        return ""

    # Strip outer whitespace and lowercase for case-insensitive dict lookup
    cleaned = name.strip().lower()

    # Return mapped canonical name or fallback to trimmed input string
    return TEAM_ALIASES.get(cleaned, name.strip())


def odds_to_fair_probs(
        df: pd.DataFrame, home_col: str, draw_col: str, away_col: str, prefix: str
) -> pd.DataFrame:
    """Convert decimal 1X2 odds columns into overround-normalized probabilities."""
    # Copy DataFrame to avoid mutating input in place
    out = df.copy()

    # Compute raw implied probabilities from decimal odds
    raw_h = 1.0 / out[home_col]
    raw_d = 1.0 / out[draw_col]
    raw_a = 1.0 / out[away_col]

    # Normalize across H/D/A legs so probabilities sum to 1.0
    total = raw_h + raw_d + raw_a

    # Write normalized probability columns using the given prefix
    out[f"{prefix}_p_home"] = raw_h / total
    out[f"{prefix}_p_draw"] = raw_d / total
    out[f"{prefix}_p_away"] = raw_a / total
    return out


def prepare_historical_epl(csv_path: str = "data/processed/integrated_results_odds.csv") -> pd.DataFrame:
    """Load historical match/odds CSV and attach normalized keys and fair probabilities."""
    # Load CSV into DataFrame
    hist = pd.read_csv(csv_path)

    # Add standardized home and away team columns
    hist["home_team_norm"] = hist["home_team"].apply(normalize_team_name)
    hist["away_team_norm"] = hist["away_team"].apply(normalize_team_name)

    # Format match dates as YYYY-MM-DD strings
    hist["date"] = pd.to_datetime(hist["date"]).dt.strftime("%Y-%m-%d")

    # Convert calculated average 1X2 odds to normalized probabilities if present
    if {"calculated_avg_1x2_home", "calculated_avg_1x2_draw", "calculated_avg_1x2_away"}.issubset(hist.columns):
        hist = odds_to_fair_probs(
            hist,
            "calculated_avg_1x2_home",
            "calculated_avg_1x2_draw",
            "calculated_avg_1x2_away",
            prefix="calc_odds",
        )

    # Convert market average 1X2 odds to normalized probabilities if present
    if {"market_avg_1x2_home", "market_avg_1x2_draw", "market_avg_1x2_away"}.issubset(hist.columns):
        hist = odds_to_fair_probs(
            hist,
            "market_avg_1x2_home",
            "market_avg_1x2_draw",
            "market_avg_1x2_away",
            prefix="mkt_odds",
        )

    return hist

def prepare_polymarket_epl(
    pm_1x2_df: pd.DataFrame,
    hist_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Filter Polymarket 1X2 rows to EPL, normalize team names, and align H/A sides."""
    # Return empty DataFrame if input has no rows
    if pm_1x2_df.empty:
        return pd.DataFrame()

    # Filter to Premier League markets if league column is available
    epl = pm_1x2_df.copy()
    if "league" in epl.columns:
        epl = epl[epl["league"].str.lower() == "epl"].copy()

    if epl.empty:
        return pd.DataFrame()

    # Standardize match dates to YYYY-MM-DD strings
    epl["match_date"] = pd.to_datetime(epl["match_date"], errors="coerce").dt.strftime("%Y-%m-%d")

    # Map raw Polymarket team labels to canonical names
    epl["team_a_norm"] = epl["team_a"].apply(normalize_team_name)
    epl["team_b_norm"] = epl["team_b"].apply(normalize_team_name)

    # Initialize H/D/A probability columns for downstream comparison
    epl["home_team_norm"] = None
    epl["away_team_norm"] = None
    epl["pm_p_home"] = None
    epl["pm_p_draw"] = epl["p_draw_norm"]
    epl["pm_p_away"] = None

    # Resolve home vs. away orientation against historical fixtures when provided
    if hist_df is not None and not hist_df.empty:
        # Build lookup of historical (date, home_team_norm, away_team_norm) pairs
        hist_pairs = set(
            zip(hist_df["date"], hist_df["home_team_norm"], hist_df["away_team_norm"])
        )

        for idx, row in epl.iterrows():
            d = row["match_date"]
            ta = row["team_a_norm"]
            tb = row["team_b_norm"]

            # Case 1: team_a is Home and team_b is Away
            if (d, ta, tb) in hist_pairs:
                epl.at[idx, "home_team_norm"] = ta
                epl.at[idx, "away_team_norm"] = tb
                epl.at[idx, "pm_p_home"] = row["p_team_a_norm"]
                epl.at[idx, "pm_p_away"] = row["p_team_b_norm"]
            # Case 2: team_a is Away and team_b is Home
            elif (d, tb, ta) in hist_pairs:
                epl.at[idx, "home_team_norm"] = tb
                epl.at[idx, "away_team_norm"] = ta
                epl.at[idx, "pm_p_home"] = row["p_team_b_norm"]
                epl.at[idx, "pm_p_away"] = row["p_team_a_norm"]

    return epl
