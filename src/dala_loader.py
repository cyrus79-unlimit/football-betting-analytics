from pathlib import Path
import numpy as np
import pandas as pd

TEAM_ALIASES = {
    "man utd": "manchester united",
    "man united": "manchester united",
    "manchester utd": "manchester united",
    "man city": "manchester city",
    "spurs": "tottenham hotspur",
    "tottenham": "tottenham hotspur",
    "wolves": "wolverhampton wanderers",
    "newcastle": "newcastle united",
    "west ham": "west ham united",
    "brighton": "brighton and hove albion",
    "leicester": "leicester city",
    "leeds": "leeds united",
    "norwich": "norwich city",
    "sheffield utd": "sheffield united",
    "nott'm forest": "nottingham forest",
    "nottingham": "nottingham forest",
}


def normalize_team(name: object) -> str:
    if pd.isna(name):
        return ""
    cleaned = " ".join(str(name).strip().lower().replace("&", "and").split())
    return TEAM_ALIASES.get(cleaned, cleaned)


def load_table(base_path: Path) -> pd.DataFrame:
    parquet_path = base_path.with_suffix(".parquet")
    xlsx_path = base_path.with_suffix(".xlsx")
    if parquet_path.exists():
        try:
            return pd.read_parquet(parquet_path)
        except ImportError:
            if xlsx_path.exists():
                return pd.read_excel(xlsx_path)
            raise
    if xlsx_path.exists():
        return pd.read_excel(xlsx_path)
    raise FileNotFoundError(f"Could not find {parquet_path} or {xlsx_path}")


def add_all_1x2_implied_probs(df: pd.DataFrame) -> pd.DataFrame:
    """Automatically detects all bookmaker `<prefix>_1x2_home/draw/away` triplets and adds fair probabilities."""
    df = df.copy()
    home_cols = [c for c in df.columns if c.endswith("_1x2_home")]

    new_cols = {}
    for h_col in home_cols:
        prefix = h_col[: -len("_1x2_home")]
        d_col = f"{prefix}_1x2_draw"
        a_col = f"{prefix}_1x2_away"
        if d_col not in df.columns or a_col not in df.columns:
            continue

        h = pd.to_numeric(df[h_col], errors="coerce")
        d = pd.to_numeric(df[d_col], errors="coerce")
        a = pd.to_numeric(df[a_col], errors="coerce")

        h = h.where(h > 1.0, np.nan)
        d = d.where(d > 1.0, np.nan)
        a = a.where(a > 1.0, np.nan)

        p_h, p_d, p_a = 1.0 / h, 1.0 / d, 1.0 / a
        overround = p_h + p_d + p_a

        new_cols[f"{prefix}_overround"] = overround
        new_cols[f"{prefix}_prob_home"] = p_h / overround
        new_cols[f"{prefix}_prob_draw"] = p_d / overround
        new_cols[f"{prefix}_prob_away"] = p_a / overround

    if new_cols:
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    # Consensus market probability across all available bookmakers per match
    prob_h_cols = [c for c in df.columns if c.endswith("_prob_home")]
    prob_d_cols = [c for c in df.columns if c.endswith("_prob_draw")]
    prob_a_cols = [c for c in df.columns if c.endswith("_prob_away")]
    if prob_h_cols and prob_d_cols and prob_a_cols:
        df["consensus_prob_home"] = df[prob_h_cols].mean(axis=1)
        df["consensus_prob_draw"] = df[prob_d_cols].mean(axis=1)
        df["consensus_prob_away"] = df[prob_a_cols].mean(axis=1)
        df["bookmakers_available_count"] = df[prob_h_cols].notna().sum(axis=1)

    return df


def add_rolling_features(df: pd.DataFrame, windows=(3, 5, 10)) -> pd.DataFrame:
    home_df = pd.DataFrame({
        "row_idx": df.index,
        "match_id": df["match_id"],
        "date": df["date"],
        "team": df["home_team_norm"],
        "is_home": 1,
        "gf": df["fthg"],
        "ga": df["ftag"],
        "pts": np.where(df["ftr"] == "H", 3.0, np.where(df["ftr"] == "D", 1.0, 0.0)),
    })
    away_df = pd.DataFrame({
        "row_idx": df.index,
        "match_id": df["match_id"],
        "date": df["date"],
        "team": df["away_team_norm"],
        "is_home": 0,
        "gf": df["ftag"],
        "ga": df["fthg"],
        "pts": np.where(df["ftr"] == "A", 3.0, np.where(df["ftr"] == "D", 1.0, 0.0)),
    })

    long_df = pd.concat([home_df, away_df], ignore_index=True)
    long_df = long_df.sort_values(["team", "date", "match_id"], kind="mergesort").reset_index(drop=True)
    long_df["gd"] = long_df["gf"] - long_df["ga"]

    grp = long_df.groupby("team", group_keys=False)
    long_df["rest_days"] = grp["date"].diff().dt.days

    for w in windows:
        for col in ("gf", "ga", "gd", "pts"):
            long_df[f"{col}_roll_{w}"] = grp[col].transform(
                lambda s: s.shift(1).rolling(w, min_periods=1).mean()
            )

    feat_cols = ["rest_days"] + [f"{c}_roll_{w}" for w in windows for c in ("gf", "ga", "gd", "pts")]
    home_feats = long_df[long_df["is_home"] == 1].set_index("row_idx")[feat_cols].add_prefix("home_")
    away_feats = long_df[long_df["is_home"] == 0].set_index("row_idx")[feat_cols].add_prefix("away_")

    out = pd.concat([df, home_feats, away_feats], axis=1)
    diff_cols = {}
    for w in windows:
        diff_cols[f"diff_pts_roll_{w}"] = out[f"home_pts_roll_{w}"] - out[f"away_pts_roll_{w}"]
        diff_cols[f"diff_gd_roll_{w}"] = out[f"home_gd_roll_{w}"] - out[f"away_gd_roll_{w}"]
    return pd.concat([out, pd.DataFrame(diff_cols, index=out.index)], axis=1)


def load_matches_data(
    raw_dir: Path = Path("data/raw"),
    prefer_odds: bool = True,
    windows=(3, 5, 10),
) -> pd.DataFrame:
    results_df = load_table(raw_dir / "results").copy()
    results_df.columns = [str(c).strip().lower() for c in results_df.columns]

    if prefer_odds:
        odds_df = load_table(raw_dir / "results_with_odds").copy()
        odds_df.columns = [str(c).strip().lower() for c in odds_df.columns]
        # Avoid duplicate metadata columns when merging on match_id
        overlap_cols = [c for c in odds_df.columns if c in results_df.columns and c != "match_id"]
        odds_clean = odds_df.drop(columns=overlap_cols)
        df = results_df.merge(odds_clean, on="match_id", how="left", validate="one_to_one")
    else:
        df = results_df

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values(["date", "match_id"], kind="mergesort").reset_index(drop=True)

    df["home_team_norm"] = df["home_team"].apply(normalize_team)
    df["away_team_norm"] = df["away_team"].apply(normalize_team)

    for col in ["fthg", "ftag", "hthg", "htag", "season_code"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["total_goals"] = df["fthg"] + df["ftag"]
    df = add_all_1x2_implied_probs(df)
    df = add_rolling_features(df, windows=windows)
    return df