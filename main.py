from pathlib import Path
from src.dala_loader import load_matches_data
from src.merger import merge_matches_and_markets
from src.model import evaluate_chronological_1x2
from src.scraper import PolymarketScraper


def main() -> None:
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    matches_df = load_matches_data(Path("data/raw"), prefer_odds=True, windows=(3, 5, 10))
    print(f"[1/4] Loaded historical matches: {matches_df.shape}")

    scraper = PolymarketScraper()
    markets_df = scraper.fetch_football_markets(limit=50)
    print(f"[2/4] Fetched Polymarket soccer rows: {len(markets_df)}")

    merged_df = merge_matches_and_markets(matches_df, markets_df)
    output_parquet = processed_dir / "matches_merged.parquet"
    merged_df.to_parquet(output_parquet, index=False)
    print(f"[3/4] Saved merged dataset to {output_parquet} ({merged_df.shape})")

    metrics = evaluate_chronological_1x2(merged_df)
    print("[4/4] Model evaluation:", metrics)


if __name__ == "__main__":
    main()