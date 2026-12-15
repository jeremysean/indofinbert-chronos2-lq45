# News corpus: expected schema

The news corpus is not distributed with this repository. The notebooks expect a file named `indofinnews_v4.jsonl`, one JSON object per line, in the Kaggle dataset `indonesian-finance-news`. This card records the schema and statistics of the corpus used in the experiments, so you can supply an equivalent file.

## Statistics (the corpus used in the experiments)

| Metric | Value |
|---|---|
| Records | 81,759 |
| Tickers | 45 LQ45 constituents (the experiments exclude AADI, leaving 44) |
| Date range | 2019-12-21 to 2026-04-09 on `effective_trading_date` (one record in 2019, 253 in 2020) |
| Text length | 30 to 248 words per record, mean 92 |
| Language | Indonesian |

Records per year: 2020: 253, 2021: 13,317, 2022: 15,809, 2023: 16,896, 2024: 15,574, 2025: 16,011, 2026 (to April): 3,898.

## Schema

```jsonc
{
  "source":                 "...",                       // publisher domain
  "ticker":                 "BBRI",                      // IDX ticker
  "headline_title":         "...",                       // article headline
  "source_url":             "https://...",               // article URL
  "publish_timestamp":      "2024-03-15T09:30:00+07:00", // ISO 8601, WIB
  "effective_trading_date": "2024-03-15",                // trading day the item is assigned to
  "news_text":              "..."                        // article body, summarised (30-248 words)
}
```

- `effective_trading_date`: news published after the market close is assigned to the next trading day.
- `news_text`: 74,170 of the 81,759 records (90.7%) are LLM summaries produced with Qwen-Flash. The records marked `raw_fallback` (7,346) and `raw_gap` (234) use the original text. The summarisation prompt is `pipeline/00_qwen_summarization/summarization_prompt.txt`.

## Other inputs

| File | Used by |
|---|---|
| `indonesian_stocks.csv` (daily OHLCV for the LQ45 tickers, 2021-01-04 to 2025-12-30) | Experiments 1 to 3 |
| translated sentiment CSVs (`*_id.csv`, written by `pipeline/02_sentiment_data_prep/`) | stages 02 and 04 |
| `idx_sector_mapping.csv` (ticker to IDX-IC sector) | `analysis/build_regime_slices.py` |
