"""Build the before-close vs. after-close slice of the news publication time.

Complements analysis/build_regime_slices.py, which cannot split by time of day. Classifies each
article in the raw corpus by whether its own original publish time was
before or after the 16:00 WIB IDX market close, then rolls that up to one
label per (ticker, forecast-origin trading day): 'after_close' (news broke
once trading had stopped for the day -- fresh, not yet reflected in any
close the model has seen), 'before_close' (news broke while the market was
open, so IDX's own price discovery had a chance to react to it that same
session), 'mixed' (both kinds landed on the same origin), or 'unknown_time'
(no parseable time-of-day, only a date). Origins with no news at all are
excluded here -- they're already covered by build_regime_slices.py's
news_vs_no_news slice.

Timestamp parsing (`parse_publish_timestamp`, the Indonesian-date regex,
`MARKET_CLOSE_HOUR_WIB=16`) is copied from
the Experiment 2 notebook (`experiments/experiment_2_covariate_ablation.ipynb`,
news-alignment cell) rather than imported, because notebook code cannot be
imported. If the parsing there changes, update this copy to match. One
simplification versus the notebook:
this script has no `publish_time_wib` hint field (not present in
`indofinnews_v4.jsonl`'s top-level schema), so a slightly larger share of
articles fall into the date-only/unknown-time bucket than in Experiment 2's own
alignment -- reported explicitly below rather than silently accepted.

Usage:
    python analysis/build_publication_timing_slice.py \
        --news-jsonl dataset/latest_v4/indofinnews_v4.jsonl \
        --part5-dir results/exp1_benchmark/v6_output \
        --part6-native-dir results/exp2_covariate_ablation/v7_native_fusion \
        --out-dir results/derived

    Flag names still say part5/part6 from an earlier numbering: --part5-dir is the
    Experiment 1 output, --part6-native-dir the Experiment 2 output.

    The directories above are the current reference runs. Do not point this
    script at the earlier calibration-defect run or at the superseded
    Experiment 2 and 3 runs: the superseded Experiment 2 run has no
    NewsActivity variant and lacks the comparability fixes, so its slices
    cannot be compared with these.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

MARKET_CLOSE_HOUR_WIB = 16

ID_MONTHS = {
    'januari': 1, 'februari': 2, 'maret': 3, 'april': 4, 'mei': 5, 'juni': 6,
    'juli': 7, 'agustus': 8, 'september': 9, 'oktober': 10, 'november': 11, 'desember': 12,
}
ID_DATE_RE = re.compile(
    r'(?i)\b(\d{1,2})\s+(' + '|'.join(ID_MONTHS) +
    r')\s+(\d{4})(?:\s*(?:[,|]\s*)?(\d{1,2})[:.](\d{2})(?::(\d{2}))?\s*(?:WIB)?)?'
)


def parse_publish_timestamp(value):
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return pd.NaT, False, 'missing_timestamp'
    text = str(value).replace(' ', ' ').strip()
    if not text:
        return pd.NaT, False, 'missing_timestamp'
    match = ID_DATE_RE.search(text)
    if match:
        day, month_name, year, hour, minute, second = match.groups()
        has_time = hour is not None
        ts = pd.Timestamp(year=int(year), month=ID_MONTHS[month_name.lower()], day=int(day),
                           hour=int(hour or 0), minute=int(minute or 0), second=int(second or 0))
        return ts, has_time, 'indonesian_timestamp' if has_time else 'indonesian_date_only'
    explicit_wib = bool(re.search(r'(?i)\bWIB\s*$', text))
    standard_text = re.sub(r'(?i)\s*WIB\s*$', '', text).strip() if explicit_wib else text
    try:
        ts = pd.Timestamp(standard_text)
    except (TypeError, ValueError, pd.errors.ParserError):
        return pd.NaT, False, 'unparseable_timestamp'
    has_time = bool(re.search(r'(?:T|\s)\d{1,2}:\d{2}', text))
    if explicit_wib and ts.tzinfo is None:
        ts = ts.tz_localize('Asia/Jakarta').tz_localize(None)
    elif ts.tzinfo is not None:
        ts = ts.tz_convert('Asia/Jakarta').tz_localize(None)
    source = 'standard_wib_timestamp' if explicit_wib and has_time else (
        'standard_timestamp' if has_time else 'standard_date_only')
    return ts, has_time, source


def load_article_timing(news_jsonl: Path) -> pd.DataFrame:
    rows = []
    with open(news_jsonl, encoding='utf-8') as f:
        for line in f:
            rec = json.loads(line)
            ts, has_time, source = parse_publish_timestamp(rec.get('publish_timestamp'))
            effective = pd.to_datetime(rec.get('effective_trading_date'), errors='coerce')
            origin_date = ts.normalize() if pd.notna(ts) else effective
            if pd.isna(origin_date):
                continue
            after_close = bool(has_time and ts.hour >= MARKET_CLOSE_HOUR_WIB)
            rows.append({
                'ticker': rec['ticker'], 'origin_date': origin_date,
                'has_time': has_time, 'after_close': after_close, 'parse_source': source,
            })
    return pd.DataFrame(rows)


def timing_label(group: pd.DataFrame) -> str:
    timed = group[group.has_time]
    if timed.empty:
        return 'unknown_time'
    if timed.after_close.all():
        return 'after_close'
    if (~timed.after_close).all():
        return 'before_close'
    return 'mixed'


def build_timing_slice(article_timing: pd.DataFrame) -> pd.DataFrame:
    per_origin = article_timing.groupby(['ticker', 'origin_date']).apply(
        timing_label, include_groups=False).rename('timing_bucket').reset_index()
    return per_origin


def summarize(tasks: pd.DataFrame, group_cols: list[str], naive_model: str) -> pd.DataFrame:
    agg = tasks.groupby(group_cols + ['model']).agg(
        wql=('wql', 'mean'), coverage90=('coverage90', 'mean'), n_tasks=('wql', 'size'),
    ).reset_index()
    naive = agg[agg.model == naive_model][group_cols + ['wql']].rename(columns={'wql': 'naive_wql'})
    agg = agg.merge(naive, on=group_cols, how='left')
    agg['skill_vs_baseline'] = (agg['naive_wql'] - agg['wql']) / agg['naive_wql']
    return agg.drop(columns='naive_wql')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--news-jsonl', required=True, type=Path)
    parser.add_argument('--part5-dir', required=True, type=Path)
    parser.add_argument('--part6-native-dir', type=Path, default=None)
    parser.add_argument('--out-dir', required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    article_timing = load_article_timing(args.news_jsonl)
    print('Parse-source breakdown (all articles):')
    print(article_timing.parse_source.value_counts(normalize=True).round(4).to_string())
    timing_slice = build_timing_slice(article_timing)
    print('\nOrigin-level timing_bucket breakdown:')
    print(timing_slice.timing_bucket.value_counts().to_string())

    frames = []

    part5_tasks = pd.read_csv(
        args.part5_dir / 'chronos_backtest_task_results.csv', parse_dates=['origin_date'],
        usecols=['split', 'ticker', 'origin_date', 'horizon', 'model', 'wql', 'coverage90'])
    part5_tasks = part5_tasks[part5_tasks.split == 'audit']
    part5_tasks = part5_tasks.merge(timing_slice, on=['ticker', 'origin_date'], how='inner')  # news days only
    part5_slice = summarize(part5_tasks, ['split', 'horizon', 'timing_bucket'], naive_model='Naive')
    part5_slice['source_part'] = 'part5'
    frames.append(part5_slice)

    if args.part6_native_dir is not None and (args.part6_native_dir / 'native_covariate_task_metrics.csv').exists():
        native_tasks = pd.read_csv(
            args.part6_native_dir / 'native_covariate_task_metrics.csv', parse_dates=['origin_date'],
            usecols=['split', 'ticker', 'origin_date', 'horizon', 'model', 'wql', 'coverage90'])
        native_tasks = native_tasks[native_tasks.split == 'audit']
        native_tasks = native_tasks.merge(timing_slice, on=['ticker', 'origin_date'], how='inner')
        native_slice = summarize(native_tasks, ['split', 'horizon', 'timing_bucket'], naive_model='Chronos-U-ICL')
        native_slice['source_part'] = 'part6_native'
        frames.append(native_slice)
    else:
        print('[publication-timing] SKIPPED — Experiment 2 output directory or file not found')

    combined = pd.concat(frames, ignore_index=True)
    csv_path = args.out_dir / 'publication_timing_slice.csv'
    combined.to_csv(csv_path, index=False)
    print(f'\nWrote {csv_path} ({len(combined)} rows)')
    print(combined.round(5).to_string(index=False))


if __name__ == '__main__':
    main()
