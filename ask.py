"""Ask your trained model to fix sentences.

Run:
    python -m fixit.ask                          (interactive: type sentences, empty line to quit)
    python -m fixit.ask "She are happy."         (one sentence, then exit)
"""
import sys

import torch

from fixit.tokenizer import CharTokenizer
from fixit.model2 import TransformerModel

CKPT = "models/fixit.pt"


def load_model(path=CKPT):
    ckpt = torch.load(path, map_location="cpu")                     # 1. open the saved file
    tok = CharTokenizer.load(ckpt["vocab"])                         # 2. the same dictionary
    model = TransformerModel(vocab_size=len(tok.vocabulary),        # 3. empty brain, same shape
                             pad_id=tok.pad_id, **ckpt["config"])
    model.load_state_dict(ckpt["model"])                            # 4. pour in the learned numbers
    model.eval()                                                    # 5. "using" mode
    print(f"loaded {path}  (trained {ckpt.get('epoch', '?')} epochs, "
          f"val loss {ckpt.get('val_loss', float('nan')):.3f})")
    return model, tok


def fix(model, tok, sentence):
    unknown = sorted({ch for ch in sentence if ch not in tok.stoi})
    if unknown:
        print(f"  ⚠️  characters the model has never seen: {unknown}  (they become <UNK>)")
    src = torch.tensor([tok.encode(sentence)], dtype=torch.long)
    ids = model.generate(src, bos_id=tok.bos_id, eos_id=tok.eos_id, max_new=len(sentence) + 20)
    return tok.decode(ids[0].tolist())


def main():
    model, tok = load_model()

    if len(sys.argv) > 1:                                           # sentence given on the command line
        sentence = " ".join(sys.argv[1:])
        print(f"you   : {sentence}\nmodel : {fix(model, tok, sentence)}")
        return

    print("Type a sentence and press Enter. Empty line = quit.\n")
    while True:
        sentence = input("you   : ").strip()
        if not sentence:
            break
        answer = fix(model, tok, sentence)
        note = "(no change)" if answer == sentence else "(changed)"
        print(f"model : {answer}  {note}\n")


if __name__ == "__main__":
    main()