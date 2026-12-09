# EPL Match Outcome & Live Market Analytics

An end-to-end data analytics application that trains a **Multinomial Logistic Regression** model on historical English Premier League (EPL) match results and bookmaker odds, scrapes live upcoming match markets from **Polymarket**, and compares model-predicted probabilities against live market prices in an interactive **Streamlit** dashboard.

---

## Code Review Guide (Where to Focus)

To review the core implementation without digging through auxiliary folders, please focus on the **4 primary files** below:

| Order | File Path | Purpose | Key Logic to Review |
| :--- | :--- | :--- | :--- |
| **1** | `data/processed/integrated_results_odds.csv` | **Cleaned Historical Dataset** | Pre-processed historical EPL fixtures, final results (`ftr`: `H`, `D`, `A`), and fair implied bookmaker probabilities (`calc_odds_p_home`, `calc_odds_p_draw`, `calc_odds_p_away`). |
| **2** | `src/scraper.py` | **Live Polymarket API Scraper** | `PolymarketScraper` queries Polymarket's public Gamma API, parses JSON `outcomePrices` into floats, filters for match sub-markets, and consolidates win/draw/loss contracts into a single 1X2 row per fixture (`build_match_1x2_table`). |
| **3** | `src/align_data.py` | **Data Cleaning & Normalization** | `normalize_team_name()` and `TEAM_ALIASES` standardize club names across sources; probability normalization scales each match's 3-way probabilities so they sum cleanly to `1.0` (`100%`). |
| **4** | `src/app.py` | **ML Pipeline & Streamlit Dashboard** | `train_1x2_model()` splits seasons chronologically (training on pre-`2025-26` seasons, testing on `2025-26`) and fits `LogisticRegression(max_iter=500)`. `load_data()` runs `predict_proba()` on live Polymarket odds, calculates `Edge = Model_Prob - PM_Prob`, and flags `VALUE BET` when `Edge > 0.02`. |

> **What can be ignored:** Any raw data folders (`data/raw/`), cache files (`__pycache__/`), virtual environment folders (`.venv/`), or scratch/exploration notebooks—only the files listed above are required to run and evaluate the main pipeline.

---

## End-to-End Pipeline Summary

```text
Historical EPL Data (integrated_results_odds.csv)
        │
        ▼
[src/app.py: train_1x2_model()] ──► Multinomial Logistic Regression (Trained on past seasons, tested on 2025-26)
        │
        ▼
Live Polymarket Markets ([src/scraper.py]) ──► Standardized & Normalized ([src/align_data.py])
        │
        ▼
[src/app.py: load_data()] ──► predict_proba() ──► Compare Model vs. Market Edge (> 2% = VALUE BET) ──► Streamlit UI
```

---

## How to Run Locally

1. **Create and activate a virtual environment** (from the repository root):
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit dashboard:**
   ```bash
   streamlit run src/app.py
   ```

---

## Notes on Live Market Availability
* `src/scraper.py` pulls **real-time active markets** from Polymarket's public Gamma API.
* Between EPL matchdays (when no upcoming 3-way match markets are open on Polymarket), the live predictions table may display zero active rows while the historical model training, test accuracy KPI, and historical dataset preview continue to run normally.