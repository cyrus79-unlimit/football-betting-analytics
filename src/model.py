from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    prefixes = (
        "home_",
        "away_",
        "diff_",
        "consensus_prob_",
        "betbrain_avg_prob_",
        "bet365_prob_",
        "williamhill_prob_",
        "ladbrokes_prob_",
    )
    return [
        c for c in df.columns
        if c.startswith(prefixes) and pd.api.types.is_numeric_dtype(df[c])
    ]


def evaluate_chronological_1x2(df: pd.DataFrame, test_fraction: float = 0.2) -> Dict[str, object]:
    valid = (
        df[df["ftr"].isin(["H", "D", "A"])]
        .sort_values(["date", "match_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    feature_cols = get_feature_columns(valid)

    if len(valid) < 50 or not feature_cols:
        return {"status": "skipped", "reason": "Insufficient labeled rows or numeric features", "n_rows": len(valid)}

    split_idx = int(len(valid) * (1.0 - test_fraction))
    train_df = valid.iloc[:split_idx]
    test_df = valid.iloc[split_idx:]

    X_train = train_df[feature_cols]
    y_train = train_df["ftr"]
    X_test = test_df[feature_cols]
    y_test = test_df["ftr"]

    clf = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    clf.fit(X_train, y_train)

    probs = clf.predict_proba(X_test)
    preds = clf.predict(X_test)

    results: Dict[str, object] = {
        "status": "ok",
        "n_train": len(train_df),
        "n_test": len(test_df),
        "test_date_range": f"{test_df['date'].min().date()} to {test_df['date'].max().date()}",
        "n_features": len(feature_cols),
        "model_accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "model_log_loss": round(float(log_loss(y_test, probs, labels=clf.classes_)), 4),
    }

    prob_cols = ["consensus_prob_home", "consensus_prob_draw", "consensus_prob_away"]
    if all(c in test_df.columns for c in prob_cols):
        market_probs = test_df[prob_cols].to_numpy(dtype=float)
        mask = ~np.isnan(market_probs).any(axis=1)
        if mask.sum() > 0:
            norm_market = market_probs[mask] / market_probs[mask].sum(axis=1, keepdims=True)
            market_preds = np.array(["H", "D", "A"])[np.argmax(norm_market, axis=1)]
            results["bookmaker_consensus_accuracy"] = round(float(accuracy_score(y_test.iloc[mask], market_preds)), 4)
            results["bookmaker_consensus_log_loss"] = round(
                float(log_loss(y_test.iloc[mask], norm_market, labels=["H", "D", "A"])), 4
            )

    return results