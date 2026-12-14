# FixIt — Project Documentation

FixIt is a **character-level Transformer that corrects simple grammar mistakes** in English sentences.
It is built from scratch in PyTorch: data extraction → cleaning → synthetic error generation →
splitting → tokenizer → model → training → evaluation.

This folder has one document per `.py` file. Start here, then open whichever file you need.

## The pipeline at a glance

```
PDF books (data/raw/pdfs/*.pdf)
   │  fixit/extract_pdf.py        → data/interim/big_sentences.csv
   ▼
raw sentences
   │  fixit/clean_dataset.py      → data/processed/clean.csv
   ▼
clean, unique, correct sentences
   │  fixit/noise.py              → data/processed/pairs.csv   (wrong, right, error)
   ▼
(wrong, right) training pairs
   │  fixit/split.py              → data/processed/splits/{train,val,test}.csv
   ▼
train / val / test splits
   │  fixit/tokenizer.py          → data/processed/vocab.json
   ▼
character vocabulary
   │  fixit/dataset.py            (turns CSV rows into padded tensor batches)
   │  fixit/model2.py             (the Transformer used for training)
   │  train.py                    → models/fixit.pt
   ▼
trained model
   │  fixit/evaluate.py + fixit/baselines.py  (scoring & simple baselines)
```

## How to run things (IMPORTANT)

Always run from the **project root** (`Correct_My_sentence/`), with the virtual env active:

```bash
source .venv/bin/activate
pip install -r requirements.txt

python -m fixit.extract_pdf     # step 1
python -m fixit.clean_dataset   # step 2
python -m fixit.noise           # step 3
python -m fixit.split           # step 4
python -m fixit.tokenizer       # step 5 (writes vocab.json)
python -m fixit.dataset         # sanity check: one batch
python -m fixit.baselines       # baseline scores on val
python -m fixit.model2          # untrained model shape trace
python train.py                 # step 6: train
pytest                          # run tests
```

Use `python -m fixit.<name>` (module mode), **not** `python fixit/<name>.py`.
See [module-not-found-fix.md](module-not-found-fix.md) for why.

## Documents

| File | Document | One-line summary |
|---|---|---|
| `fixit/__init__.py` | [fixit__init__.md](fixit__init__.md) | Marks `fixit/` as a Python package |
| `fixit/extract_pdf.py` | [extract_pdf.md](extract_pdf.md) | Pulls sentences out of PDF books into a CSV |
| `fixit/clean_dataset.py` | [clean_dataset.md](clean_dataset.md) | Normalises, filters and de-duplicates sentences |
| `fixit/noise.py` | [noise.md](noise.md) | Injects grammar errors to make (wrong, right) pairs |
| `fixit/split.py` | [split.md](split.md) | Shuffles and splits pairs into train/val/test |
| `fixit/evaluate.py` | [evaluate.md](evaluate.md) | Loads split CSVs and scores any correction function |
| `fixit/baselines.py` | [baselines.md](baselines.md) | Two trivial correctors to beat |
| `fixit/tokenizer.py` | [tokenizer.md](tokenizer.md) | Character ↔ integer ID conversion |
| `fixit/dataset.py` | [dataset.md](dataset.md) | PyTorch Dataset / DataLoader with padding |
| `fixit/model.py` | [model.md](model.md) | Transformer v1 (pre-norm, used by tests) |
| `fixit/model2.py` | [model2.md](model2.md) | Transformer v2 (post-norm, used by training) |
| `train.py` | [train.md](train.md) | Training loop, validation, checkpointing |
| `tests/test_smoke.py` | [test_smoke.md](test_smoke.md) | Unit tests for `fixit/model.py` |
| — | [module-not-found-fix.md](module-not-found-fix.md) | The `No module named 'evaluate'` fix |
