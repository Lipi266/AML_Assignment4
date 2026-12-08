# AML HW4: Who Should Be in the Room

Lipi Singhal (U20230097)

This repo has the 16-number vectors for the 197 stocks and 200 investors. `design.md` explains how I built them, and `answers.md` has my answers to the six questions.

## Reproduce the tables (offline)
Copy the course `data/` folder (the four CSVs) next to `make_vectors.py`, then run:

```
pip install numpy pandas pyarrow
python make_vectors.py                       # writes stocks.csv and managers.csv
python check_tables.py stocks.csv managers.csv
```

`make_vectors.py` only reads `data/` and `external.parquet` and has nothing random in it, so it rebuilds the same tables every time.

## Files
| File | What it is |
|---|---|
| `make_vectors.py` | builds the two tables |
| `external.parquet` | per stock: SIC code, source SEC filing (form, date, URL), extracted business text, and its embeddings from bge-base-en-v1.5, e5-large-v2 and all-mpnet-base-v2 at the pinned revisions |
| `stocks.csv`, `managers.csv` | the submitted vectors |
| `tools/` | scripts I used to make `external.parquet` and run the 2025 backtests (these need internet access for EDGAR and Hugging Face) |

## tools/
1. `fetch_submissions.py`: EDGAR company metadata (SIC, filing index).
2. `fetch_docs.py`: one dated document per company (pre-IPO S-1/F-1, or annual report filed by 30 Jun 2025).
3. `extract_business.py`: cuts out the business overview.
4. `build_external.py`: embeds it locally, then writes `external.parquet`.
5. `fetch_13f_totals.py`: per-quarter 13F cover-page totals, used only by the backtests.
6. `hw4eval.py`, `backtest_final.py`: replays Tests 1–3 at 2025 decision dates using `make_vectors.build_vectors`.
7. `blockmodel.py`, `vecmodel.py`, `run_block.py`, `run_bt.py`: the variants compared in `design.md`.
