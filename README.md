# Correct_My_sentence (FixIt)

A **character-level Transformer that corrects simple English grammar mistakes**, built from scratch in PyTorch.
I didn't use any pretrained model or `nn.Transformer`. I wrote attention, the encoder, the decoder and generation by hand.

```text
you   : She are happy.
model : She is happy.

you   : I went to the the store.
model : I went to the store.
```

## What it fixes

The model is trained on sentences taken from books. Errors were added to those sentences on purpose, and the model learns to undo them:

| Error type | Example (wrong → right) |
|---|---|
| `agreement` | She **are** happy. → She **is** happy. |
| `repeat_word` | I went to **the the** store. → I went to **the** store. |
| `drop_article` | He bought car. → He bought **a** car. |
| `none` | The sentence is already correct and must be copied unchanged. |

It is a learning project, not a full grammar checker. It only knows these three kinds of mistakes, and it still misses some. For example, it leaves *"He bought car yesterday."* unchanged.

## The model

- Encoder–decoder Transformer that works **letter by letter** (character tokenizer)
- 3 encoder layers + 3 decoder layers, `d_model=128`, 4 attention heads, `d_ff=512`
- About **1.5 M parameters**
- Trained on about 56 k sentence pairs. The saved checkpoint (`models/fixit.pt`, epoch 9) has a validation loss of **0.020**.

## Project layout

```text
ask.py              fix sentences with the trained model (interactive or one-shot)
train.py            training loop: train / validate / save the best checkpoint
bench_device.py     speed test: CPU vs Apple MPS (GPU)
classic_diagram.py  live view of the network's activations → plots/live.html
fixit/
  extract_pdf.py    PDF books → raw sentences
  clean_dataset.py  normalise, filter, de-duplicate
  noise.py          inject errors → (wrong, right, error) pairs
  split.py          train / val / test split
  tokenizer.py      characters ↔ ids
  dataset.py        padded PyTorch batches
  model.py          Transformer v1 (pre-norm)
  model2.py         Transformer v2 (post-norm, the one used for training)
  evaluate.py       scoring helpers
  baselines.py      trivial correctors to beat
models/             fixit.pt (PyTorch checkpoint), fixit.onnx (ONNX export)
document/           one explanation page per source file
plots/              diagrams
```

## Quick start: use the trained model

```bash
git clone https://github.com/shashwatanand501/Correct_My_sentence.git
cd Correct_My_sentence
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python ask.py "She are happy."   # one sentence
python ask.py                    # interactive: type sentences, empty line quits
```

`ask.py` only needs `models/fixit.pt`, which is in this repo. You don't need the dataset for it.

## Training it yourself

The `data/` folder is **not in this repo** because it is too large. To rebuild it, put PDF books in `data/raw/pdfs/` and run the pipeline from the project root:

```bash
python -m fixit.extract_pdf     # PDFs → data/interim/big_sentences.csv
python -m fixit.clean_dataset   # → data/processed/clean.csv
python -m fixit.noise           # → data/processed/pairs.csv
python -m fixit.split           # → data/processed/splits/{train,val,test}.csv
python -m fixit.tokenizer       # → data/processed/vocab.json
python -m fixit.baselines       # baseline scores to beat

caffeinate -i python train.py   # → models/fixit.pt  (caffeinate keeps a Mac awake)
```

Always use `python -m fixit.<name>` from the project root, not `python fixit/<name>.py`.

### GPU on Mac

`train.py` uses Apple's **MPS** backend automatically when it is available (Apple silicon, or AMD GPUs on Intel Macs), and falls back to the CPU otherwise. Run `python bench_device.py` to compare speeds on your machine. On a 2019 MacBook Pro (Radeon Pro 5300M), one epoch took about **6.4 min on MPS and 18.7 min on the CPU**.

## Documentation

Every source file has a matching explanation in [`document/`](document/README.md).

## Requirements

Python 3.11, PyTorch 2.2.2, `numpy<2`, `pypdf`, `pytest`. See `requirements.txt`.
