"""
Download & inspect the sentiment datasets that stage 02 consumes.

Datasets:
  1. Financial PhraseBank  — FinanceMTEB/financial_phrasebank (default, concatenated)
  2. FiQA Sentiment        — TheFinAI/fiqa-sentiment-classification
  3. IndoFinSent (attempt) — intanm/IndoFinSent

Output files (saved to OUTPUT_DIR, default: dataset/sentiment_raw/):
  phrasebank_allagree.csv
  fiqa_train.csv / fiqa_valid.csv / fiqa_test.csv
  indofinsent.csv           (if downloadable)

Upload all CSVs to Kaggle dataset:
  YOUR_KAGGLE_USER/indo-financial-sentiment

Usage:
  python pipeline/02_sentiment_data_prep/download_sentiment_datasets.py
"""

import sys
import subprocess

def pip_install(*pkgs):
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', *pkgs])

pip_install('datasets>=2.18.0', 'pandas>=2.0.0')

# ---------------------------------------------------------------------------

import json
from pathlib import Path
from collections import Counter

import pandas as pd
from datasets import load_dataset

OUTPUT_DIR = Path('dataset/sentiment_raw')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Financial PhraseBank ─────────────────────────────────────────────────
print('\n' + '='*60)
print('1. Financial PhraseBank (sentences_allagree)')
print('='*60)

pb_ds = load_dataset('FinanceMTEB/financial_phrasebank', 'default')
print(f'Splits: {list(pb_ds.keys())}')

# FinanceMTEB splits the 2,264 sentences_allagree rows into train & test; concatenate them back
import pandas as pd
pb_df = pd.concat([pb_ds['train'].to_pandas(), pb_ds['test'].to_pandas()], ignore_index=True)
pb_df = pb_df.rename(columns={'text': 'sentence'})[['sentence', 'label']]

from datasets import Dataset
pb_train = Dataset.from_pandas(pb_df, preserve_index=False)
print(f'Merged Rows: {len(pb_train):,}')
print(f'Columns: {pb_train.column_names}')
print(f'\nFirst 3 rows:')
for i in range(3):
    print(f'  {dict(pb_train[i])}')

# HF label: 0=negative, 1=neutral, 2=positive
print(f'\nLabel distribution (HF convention: 0=neg, 1=neu, 2=pos):')
dist = Counter(pb_train['label'])
for k in sorted(dist):
    names = {0: 'negative', 1: 'neutral', 2: 'positive'}
    print(f'  {k} ({names[k]}): {dist[k]:,} ({dist[k]/len(pb_train):.1%})')

pb_df.to_csv(OUTPUT_DIR / 'phrasebank_allagree.csv', index=False)
print(f'\nSaved: {OUTPUT_DIR}/phrasebank_allagree.csv  ({len(pb_df):,} rows)')

# ── 2. FiQA Sentiment Classification ────────────────────────────────────────
print('\n' + '='*60)
print('2. FiQA Sentiment Classification (TheFinAI/fiqa-sentiment-classification)')
print('='*60)

fiqa_ds = load_dataset('TheFinAI/fiqa-sentiment-classification')
print(f'Splits: {list(fiqa_ds.keys())}')

for split_name, split_ds in fiqa_ds.items():
    print(f'\n[{split_name}]  rows={len(split_ds):,}  cols={split_ds.column_names}')
    print(f'  First row: {dict(split_ds[0])}')

# Inspect score column
train_split = fiqa_ds.get('train') or fiqa_ds[list(fiqa_ds.keys())[0]]
print(f'\nScore column stats:')
scores = train_split['score'] if 'score' in train_split.column_names else None
if scores is not None:
    import statistics
    print(f'  min={min(scores):.4f}  max={max(scores):.4f}  mean={statistics.mean(scores):.4f}')
    print(f'  Type: {type(scores[0]).__name__}')
    # Distribution as hard labels with ±0.05 threshold
    hard = ['positive' if s > 0.05 else ('negative' if s < -0.05 else 'neutral') for s in scores]
    print(f'  Hard label dist (thresh ±0.05): {Counter(hard)}')
else:
    print('  No "score" column found — check column names above')

# Save each split
for split_name, split_ds in fiqa_ds.items():
    out = split_ds.to_pandas()
    fname = f'fiqa_{split_name}.csv'
    out.to_csv(OUTPUT_DIR / fname, index=False)
    print(f'Saved: {OUTPUT_DIR}/{fname}  ({len(out):,} rows)')

# ── 3. IndoFinSent ──────────────────────────────────────────────────────────
print('\n' + '='*60)
print('3. IndoFinSent (intanm/IndoFinSent)')
print('='*60)

try:
    ifs_ds = load_dataset('intanm/IndoFinSent')
    print(f'SUCCESS — Splits: {list(ifs_ds.keys())}')
    for split_name, split_ds in ifs_ds.items():
        print(f'\n[{split_name}]  rows={len(split_ds):,}  cols={split_ds.column_names}')
        print(f'  First row: {dict(split_ds[0])}')
        out = split_ds.to_pandas()
        fname = f'indofinsent_{split_name}.csv'
        out.to_csv(OUTPUT_DIR / fname, index=False)
        print(f'  Saved: {OUTPUT_DIR}/{fname}')
except Exception as e:
    print(f'FAILED: {e}')
    print('\nIndoFinSent could not be loaded with the datasets library (no remote code is run).')
    print('Options:')
    print('  a) Request access from the dataset author: https://huggingface.co/datasets/intanm/IndoFinSent')
    print('  b) Skip IndoFinSent — PhraseBank alone has ~1.3K high-agreement samples')
    print('  c) Use sentences_50agree config for more data (~4.8K) if all-agree is too small')

# ── Summary ─────────────────────────────────────────────────────────────────
print('\n' + '='*60)
print('DONE — Files saved to:', OUTPUT_DIR.resolve())
print('='*60)
for f in sorted(OUTPUT_DIR.glob('*.csv')):
    df = pd.read_csv(f)
    print(f'  {f.name:<35}  {len(df):>6,} rows  cols={list(df.columns)}')
print()
print('Next: upload all CSVs to Kaggle dataset:')
print('  YOUR_KAGGLE_USER/indo-financial-sentiment')
print()
print('Kaggle CLI:')
print('  kaggle datasets init -p dataset/sentiment_raw')
print('  # edit dataset-metadata.json with your dataset info')
print('  kaggle datasets create -p dataset/sentiment_raw')
