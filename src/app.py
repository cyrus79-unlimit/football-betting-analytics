from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import streamlit as st

# Ensure src/ is importable if scraper.py and align_data.py live inside src/
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "src" else HERE
if (ROOT / "src").exists():
    sys.path.insert(0, str(ROOT / "src"))

from align_data import prepare_historical_epl, prepare_polymarket_epl
from scraper import PolymarketScraper

st.set_page_config(page_title="EPL Betting Prediction App", layout="wide")
st.title("EPL Match Prediction: Historical Model vs. Polymarket")


@st.cache_data(ttl=300)
def load_data():
    # Load historical EPL results + bookmaker fair probabilities
    csv_path = ROOT / "data" / "processed" / "integrated_results_odds.csv"
    hist_df = prepare_historical_epl(str(csv_path))

    # Fetch and normalize live Polymarket EPL 1X2 markets
    raw_pm = PolymarketScraper().fetch_football_markets(limit=200)
    pm_1x2 = PolymarketScraper.build_match_1x2_table(raw_pm)
    pm_epl = prepare_polymarket_epl(pm_1x2, hist_df=hist_df)
    if not pm_epl.empty:
        pm_epl["total_volume"] = pm_epl["total_volume"].fillna(0.0)
    return hist_df, pm_epl


def train_1x2_model(hist_df: pd.DataFrame):
    # Train multinomial LogisticRegression on historical 1X2 fair probabilities
    prob_cols = ["calc_odds_p_home", "calc_odds_p_draw", "calc_odds_p_away"]
    valid = hist_df.dropna(subset=["ftr"] + prob_cols).sort_values("date").copy()

    # Chronological split: train on seasons before 2025-26, test on 2025-26
    train = valid[valid["season"] < "2025-26"]
    test = valid[valid["season"] == "2025-26"]

    clf = LogisticRegression(max_iter=500)
    clf.fit(train[prob_cols], train["ftr"])
    test_acc = accuracy_score(test["ftr"], clf.predict(test[prob_cols]))
    return clf, valid, test_acc


hist_df, pm_epl = load_data()
clf, valid_hist, test_acc = train_1x2_model(hist_df)

# Top KPI cards
c1, c2, c3 = st.columns(3)
c1.metric("Training/Test EPL Matches", f"{len(valid_hist):,}")
c2.metric("Model Test Accuracy (2025-26)", f"{test_acc:.1%}")
c3.metric("Upcoming Polymarket Matches", len(pm_epl))

st.subheader("1. Live Match Predictions & Betting Recommendations")
if pm_epl.empty:
    st.warning("No active EPL 1X2 markets found on Polymarket right now.")
else:
    # Feed live Polymarket 1X2 probabilities into the trained model
    X_live = pm_epl[["p_team_a_norm", "p_draw_norm", "p_team_b_norm"]].to_numpy(dtype=float)
    model_probs = clf.predict_proba(X_live)
    classes = list(clf.classes_)  # ['A', 'D', 'H']
    idx_h, idx_d, idx_a = classes.index("H"), classes.index("D"), classes.index("A")

    pred_df = pm_epl[
        ["match_date", "team_a_norm", "team_b_norm", "p_team_a_norm", "p_draw_norm", "p_team_b_norm", "total_volume"]
    ].copy()

    # Attach model-predicted probabilities for Team A, Draw, and Team B
    pred_df["Model P(Team A)"] = model_probs[:, idx_h].round(3)
    pred_df["Model P(Draw)"] = model_probs[:, idx_d].round(3)
    pred_df["Model P(Team B)"] = model_probs[:, idx_a].round(3)

    # Generate final predicted winner and betting value recommendation
    def make_bet_pick(row):
        options = [
            (f"{row['team_a_norm']} Win", row["Model P(Team A)"], row["p_team_a_norm"]),
            ("Draw", row["Model P(Draw)"], row["p_draw_norm"]),
            (f"{row['team_b_norm']} Win", row["Model P(Team B)"], row["p_team_b_norm"]),
        ]
        # Pick the outcome with the highest model-predicted probability
        best_label, mod_p, pm_p = max(options, key=lambda x: x[1])
        edge = mod_p - pm_p
        action = "VALUE BET" if edge > 0.02 else "FAIR / HOLD"
        return pd.Series([best_label, round(edge, 3), action])

    pred_df[["Predicted Outcome", "Model vs PM Edge", "Betting Signal"]] = pred_df.apply(make_bet_pick, axis=1)

    st.dataframe(pred_df, width="stretch", hide_index=True)

    # Visual comparison of Polymarket vs Model probabilities for Team A
    chart_data = pred_df.set_index("team_a_norm")[["p_team_a_norm", "Model P(Team A)"]]
    chart_data.columns = ["Polymarket Implied Prob", "Historical Model Prob"]
    st.bar_chart(chart_data)

st.subheader("2. Historical Dataset Preview (Used to Train Model)")
hist_preview = valid_hist[
    ["date", "home_team_norm", "away_team_norm", "ftr", "calc_odds_p_home", "calc_odds_p_draw", "calc_odds_p_away"]
].tail(10)
st.dataframe(hist_preview.round(3), width="stretch", hide_index=True)