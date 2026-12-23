# IndoFinBERT × Chronos-2: code for a text-augmented forecasting protocol on Indonesian stocks

**Kaggle notebooks and analysis scripts for a calibration-gated, presence-controlled evaluation of Chronos-2 with IndoFinBERT news covariates on 44 LQ45 stocks.**

![Notebooks](https://img.shields.io/badge/Notebooks-Kaggle%20GPU-20BEFF?logo=kaggle&logoColor=white)
![Python](https://img.shields.io/badge/Analysis-Python%203-blue?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Model-amazon%2Fchronos--2-orange)

---

## What it does

Time-series foundation models are compared with classical baselines on financial series, and text covariates are then added on top. Two things make those comparisons easy to get wrong. Baseline prediction intervals that do not widen with the forecast horizon inflate probabilistic skill. A text block can also look useful because it records that news existed, not what the news said.

This repository holds the code behind a manuscript that treats both as protocol steps. It evaluates Chronos-2 on daily prices of 44 LQ45 stocks (price panel 2021-01-04 to 2025-12-30) with news-derived covariates from IndoFinBERT, an IndoBERT model adapted to Indonesian financial text. The protocol has three parts:

- a calibration gate that baseline intervals must pass before any skill is computed;
- paired skill tests against a random-walk (Naive) baseline, with multiplicity correction;
- an ablation that separates news presence from sentiment polarity.

The IndoFinBERT encoder comes from our earlier paper, published at ICORIS 2026: [IndoFinBERT: Empirical Benchmarking of Domain-Adapted BERT and Multilingual Models for Indonesian Financial Sentiment Classification](https://doi.org/10.1109/ICORIS71889.2026.11768358). That paper covers building and benchmarking the encoder. This repository covers the forecasting work that follows it.

Two of the manuscript's results: a news-presence covariate block improves D+1 WQL skill over the unconditional model by +0.0172 (95% CI [+0.0097, +0.0254]), and adding polarity on top of presence changes it by +0.0003, which the predeclared equivalence test labels `equivalent_within_sesoi`.

## Repository layout

```
pipeline/       stages 00-05: summarisation, corpus, encoder training, sentence corpus (Kaggle notebooks)
experiments/    Experiments 1-3 (Kaggle notebooks) and two executed run records
analysis/       scripts that compute the reported statistics and figures from downloaded run outputs
docs/           DATA_CARD.md (schema and statistics of the news corpus)
LICENSE         MIT
results/        (not in the repository) where downloaded Kaggle outputs go
dataset/        (not in the repository) where your own copy of the data goes
```

## Experiments

The manuscript names three experiments.

| Experiment | Question | Notebook |
|---|---|---|
| 1. Benchmark | Does Chronos-2 beat classical baselines and a random walk, with calibrated intervals? | `experiments/experiment_1_benchmark.ipynb` |
| 1, robustness | Does the result hold after dropping the six tickers listed after 2021-01-04? | `experiments/experiment_1_robustness_38ticker.ipynb` |
| 1, calibration defect | How much skill did uncalibrated baseline intervals manufacture (the "before" half of the before/after tables)? | `experiments/experiment_1_calibration_defect.ipynb` |
| 2. Covariate ablation | Which covariate block helps Chronos-2: technical, news presence, sentiment? | `experiments/experiment_2_covariate_ablation.ipynb` |
| 3. Late fusion | Does combining Chronos signals with IndoFinBERT signals beat either alone? | `experiments/experiment_3_late_fusion.ipynb` |

`experiments/run_records/` holds two notebooks with their Kaggle outputs: `build_multiplicity_correction.py` cross-checks its results CSV against the benchmark record, and `build_paper_figures.py` reads the "before" calibration numbers from the calibration-defect record. Every other notebook is shipped without outputs. `experiment_1_calibration_defect` is the original, superseded Experiment 1 design; it exists to reproduce the "before" calibration numbers, not the headline benchmark.

### Encoder pipeline (stages 00-05)

Experiments 2 and 3 use IndoFinBERT, so the encoder is trained first.

| Stage | Notebook | Reads |
|---|---|---|
| 00 | `00_qwen_summarization/` | the raw article corpus (not distributed); writes the summarised corpus. Prompt: `summarization_prompt.txt` |
| 01 | `01_corpus_preprocessing.ipynb` | dataset `indonesian-finance-news` |
| 02 | `02_sentiment_datasets.ipynb` | dataset `indo-financial-sentiment` (built by the scripts in `pipeline/02_sentiment_data_prep/`) |
| 03 | `03_domain_adaptive_pretraining.ipynb` | output of 01 |
| 04 | `04_encoder_finetuning_and_export.ipynb` | outputs of 02 and 03 |
| 05 | `05_sentence_corpus.ipynb` | dataset `indonesian-finance-news` |

Experiment 1 reads only the dataset. Experiment 2 reads 03, 04, 05 and the dataset. Experiment 3 reads 03, 04, 05, the dataset and the output of Experiment 1.

## Running the notebooks on Kaggle

Notebooks read each other's outputs through Kaggle's `/kaggle/input/notebooks/<user>/<slug>` mounts. Upload each notebook under the slug below, with your own username in place of `YOUR_KAGGLE_USER`, and add the earlier notebooks' outputs as inputs.

| Notebook | Kaggle slug |
|---|---|
| `01_corpus_preprocessing` | `indofinbert-01-corpus-preprocessing` |
| `02_sentiment_datasets` | `indofinbert-02-sentiment-datasets` |
| `03_domain_adaptive_pretraining` | `indofinbert-03-domain-adaptive-pretraining` |
| `04_encoder_finetuning_and_export` | `indofinbert-04-encoder-finetuning` |
| `05_sentence_corpus` | `indofinbert-05-sentence-corpus` |
| `experiment_1_benchmark` | `indofinbert-exp1-benchmark` |

Two Kaggle datasets are expected, also under your username: `indonesian-finance-news` (`indofinnews_v4.jsonl` and `indonesian_stocks.csv`) and `indo-financial-sentiment` (the translated sentiment CSVs written by `pipeline/02_sentiment_data_prep/translate_sentiment_datasets.py`). Schemas and statistics for the news file are in [`docs/DATA_CARD.md`](docs/DATA_CARD.md).

Experiment 1 loads `amazon/chronos-2` and installs `chronos-forecasting==2.2.0`. Notebooks assume a Kaggle GPU session.

## Recomputing the reported statistics

The `analysis/` scripts read result files that Kaggle runs have produced and run no model. Download each notebook's output into `results/`:

| Folder under `results/` | Produced by |
|---|---|
| `exp1_benchmark/v6_output/` | `experiment_1_benchmark` |
| `exp1_robustness_38ticker/` | `experiment_1_robustness_38ticker` |
| `exp2_covariate_ablation/v7_native_fusion/` | `experiment_2_covariate_ablation` |
| `exp3_late_fusion/v6_output/` | `experiment_3_late_fusion` |

Place `indonesian_stocks.csv` in `dataset/`, and the news corpus and an IDX sector mapping (`dataset/reference/idx_sector_mapping.csv`) there for the slice scripts. Then:

```bash
pip install pandas numpy matplotlib pillow scikit-learn lxml
python analysis/build_multiplicity_correction.py
```

| Script | What it computes |
|---|---|
| `build_multiplicity_correction.py` | Holm and Benjamini-Hochberg corrections over the paired skill tests |
| `build_robustness_comparison.py` | 44-ticker versus 38-ticker comparison of Experiment 1 |
| `build_regime_slices.py` | news/no-news, volatility and sector slices |
| `build_publication_timing_slice.py` | before-close versus after-close news |
| `build_arb_regime_table.py` | IDX auto-rejection-band conformance table |
| `build_nss_sign_baseline.py` | zero-parameter `IndoFinBERT-NSS-Sign` and `XLM-R-NSS-Sign` direction baselines (Experiment 3 table) |
| `build_paper_figures.py` | calibration, leaderboard and mechanism forest plots (needs the other scripts' outputs and the calibration-defect run) |

Most scripts other than the first take path arguments (`--price-csv`, `--part5-dir` and so on); each docstring gives the exact command. Outputs go to `results/derived/`.

## Data availability

| Item | In this repository |
|---|---|
| Code and notebooks | Yes |
| News article texts and the summarised corpus | No. The articles belong to their publishers and cannot be redistributed |
| Daily price panel | No. Obtained from a commercial platform; cannot be redistributed |
| Kaggle run outputs | No |

The manuscript states that the article URLs and timestamps needed to rebuild the corpus are available from the corresponding author on request.

## Status and limitations

- The experiments are frozen. The code is published as it was run, not as a maintained package.
- All seven analysis scripts were run against the author's local copy of the outputs after this layout was created, and each completed without error. Reported numbers were not re-compared after the final trim. The notebooks were tidied for publication (input paths, comments and printed messages) and were not re-run on Kaggle afterwards. Their logic is unchanged from the executed versions.
- Stage 03 is the executed 256-token run and stage 04 is identical to its executed Kaggle source. Stages 01 and 02 differ from the executed Kaggle versions only by extra manifest notes.
- There is no automated test suite and no dependency lock file. Library versions are recorded only inside the executed notebooks.

## License

MIT, see [`LICENSE`](LICENSE). The licence covers the code only; it grants no rights to the data described above.
