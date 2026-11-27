"""Step 3: export the fine-tuned model to ONNX so the Node app can run it (via transformers.js).

Writes models/devome-psalms/ in the project root:
  config.json, tokenizer files, onnx/model.onnx
and ml/data/parity.json: a few sentences with their Python embeddings, so the Node side can check
it produces the same numbers.

Run:  ml\\.venv\\Scripts\\python ml\\export.py
"""

import json
import shutil
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

ML = Path(__file__).parent
MODEL_DIR = ML / "model"
OUT = ML.parent / "models" / "devome-psalms"

PARITY_SENTENCES = [
    "I'm anxious about tomorrow and can't sleep.",
    "So grateful today.",
    "My heart is broken and I feel completely alone after the funeral.",
]


class Encoder(torch.nn.Module):
    """The transformer only; transformers.js does the mean pooling and normalizing."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "onnx").mkdir(parents=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    transformer = AutoModel.from_pretrained(MODEL_DIR).eval()
    tokenizer.save_pretrained(OUT)
    transformer.config.save_pretrained(OUT)

    sample = tokenizer(["an example sentence"], return_tensors="pt")
    torch.onnx.export(
        Encoder(transformer),
        (sample["input_ids"], sample["attention_mask"], sample["token_type_ids"]),
        str(OUT / "onnx" / "model.onnx"),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "token_type_ids": {0: "batch", 1: "sequence"},
            "last_hidden_state": {0: "batch", 1: "sequence"},
        },
        opset_version=17,
        dynamo=False,
    )
    size_mb = (OUT / "onnx" / "model.onnx").stat().st_size / 1e6
    print(f"Exported {OUT / 'onnx' / 'model.onnx'} ({size_mb:.0f} MB)")

    st = SentenceTransformer(str(MODEL_DIR), device="cpu")
    emb = st.encode(PARITY_SENTENCES, normalize_embeddings=True)
    json.dump(
        {"sentences": PARITY_SENTENCES, "embeddings": [[float(x) for x in e] for e in emb]},
        open(ML / "data" / "parity.json", "w"),
    )
    print("Wrote parity check data")


if __name__ == "__main__":
    main()
