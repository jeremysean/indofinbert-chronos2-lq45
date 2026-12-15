"""
Translate sentiment CSVs EN→ID using deep-translator (Google backend).
Run once locally; upload results to Kaggle.

Trick: gabungkan N kalimat dengan separator unik, kirim 1 request ke Google,
split balik → ~10x lebih cepat dari translate satu-satu.

Input  : dataset/sentiment_raw/
Output : dataset/sentiment_raw/ (adds text_id column, saves *_id.csv)

Files translated:
  phrasebank_allagree.csv  → phrasebank_allagree_id.csv
  fiqa_train/valid/test.csv → fiqa_*_id.csv

IndoFinSent skipped — sudah Bahasa Indonesia.

Usage:
  pip install deep-translator pandas tqdm
  python pipeline/02_sentiment_data_prep/translate_sentiment_datasets.py
"""

import sys
import subprocess

subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet',
                       'deep-translator>=1.11.4', 'pandas', 'tqdm'])

import time
import re
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from deep_translator import GoogleTranslator

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR    = Path('dataset/sentiment_raw')
CHUNK_SIZE  = 50     # kalimat per request (Google limit ~5000 char)
MAX_CHARS   = 4500   # batas karakter per request (safety margin)
SEP         = '\n∥\n'  # separator unik yang tidak mungkin ada di teks keuangan
SLEEP_SEC   = 0.5    # delay antar request
MAX_RETRIES = 4

translator = GoogleTranslator(source='en', target='id')


# ── Core function ─────────────────────────────────────────────────────────────
def make_chunks(texts: list[str], chunk_size: int, max_chars: int) -> list[list[str]]:
    """Split texts into chunks, respecting both count and char limits."""
    chunks, current, current_chars = [], [], 0
    for t in texts:
        t_len = len(t) + len(SEP)
        if current and (len(current) >= chunk_size or current_chars + t_len > max_chars):
            chunks.append(current)
            current, current_chars = [], 0
        current.append(t)
        current_chars += t_len
    if current:
        chunks.append(current)
    return chunks


def translate_texts(texts: list[str]) -> list[str]:
    chunks  = make_chunks(texts, CHUNK_SIZE, MAX_CHARS)
    results = []

    for chunk in tqdm(chunks, desc='Translating', unit='chunk'):
        joined = SEP.join(chunk)
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                translated = translator.translate(joined)
                # Split on separator; tolerate minor whitespace changes by Google
                parts = re.split(r'\s*∥\s*', translated)
                if len(parts) != len(chunk):
                    # Fallback: translate one-by-one for this chunk
                    parts = []
                    for t in chunk:
                        parts.append(translator.translate(t) or t)
                        time.sleep(0.1)
                results.extend(parts)
                time.sleep(SLEEP_SEC)
                break
            except Exception as e:
                if attempt == MAX_RETRIES:
                    print(f'\nWARN: chunk failed after {MAX_RETRIES} tries ({e}), keeping originals')
                    results.extend(chunk)
                else:
                    wait = SLEEP_SEC * (2 ** attempt)
                    print(f'\nWARN: attempt {attempt} failed ({e}), retry in {wait:.1f}s...')
                    time.sleep(wait)

    return results


def translate_csv(in_path: Path, out_path: Path, text_col: str) -> None:
    if out_path.exists():
        print(f'SKIP (already exists): {out_path.name}')
        return
    df = pd.read_csv(in_path)
    print(f'\n{in_path.name} — {len(df):,} rows')
    texts = df[text_col].fillna('').tolist()

    t0 = time.time()
    df['text_id'] = translate_texts(texts)
    elapsed = time.time() - t0

    df.to_csv(out_path, index=False)
    print(f'Saved: {out_path.name}  ({len(df):,} rows, {elapsed:.0f}s)')


# ── Run ───────────────────────────────────────────────────────────────────────
translate_csv(DATA_DIR / 'phrasebank_allagree.csv',
              DATA_DIR / 'phrasebank_allagree_id.csv', text_col='sentence')

for split in ('train', 'valid', 'test'):
    translate_csv(DATA_DIR / f'fiqa_{split}.csv',
                  DATA_DIR / f'fiqa_{split}_id.csv', text_col='sentence')

# ── Summary ───────────────────────────────────────────────────────────────────
print(f'\n{"="*60}')
print('DONE')
for f in sorted(DATA_DIR.glob('*_id.csv')):
    df = pd.read_csv(f)
    r  = df.iloc[0]
    en = r.get('sentence', '')[:70]
    id_ = r.get('text_id', '')[:70]
    print(f'\n  {f.name}  ({len(df):,} rows)')
    print(f'    EN: {en}')
    print(f'    ID: {id_}')
print(f'\nUpload *_id.csv ke Kaggle: YOUR_KAGGLE_USER/indo-financial-sentiment')
print(f'{"="*60}')
