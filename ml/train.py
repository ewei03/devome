"""Step 2: fine-tune a small sentence-embedding model on OpenBible's topic -> passage votes.

Starts from all-MiniLM-L6-v2 (a small, general-purpose English model) and teaches it that a topic
phrase like "being overwhelmed" belongs next to the passages readers voted for it. Each training
batch also treats every *other* passage in the batch as a wrong answer (contrastive learning), so
the model learns to tell good matches from bad ones.

Then:
  - tests the original and fine-tuned models on topics held back from training
  - compares both on a set of everyday feelings, written to ml/report.md for you to judge
  - saves the model to ml/model/ and the embedded Psalms to data/psalms-embeddings.json

Run:  ml\\.venv\\Scripts\\python ml\\train.py
"""

import json
import random
import time
from pathlib import Path

import torch
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses,
)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.training_args import BatchSamplers

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ML = Path(__file__).parent
DATA = ML / "data"
MODEL_DIR = ML / "model"
APP_DATA = ML.parent / "data"
SEED = 42

EPOCHS = 2
BATCH_SIZE = 64  # larger batches = more "wrong answers" per example = better contrastive learning
LEARNING_RATE = 5e-5
MAX_SEQ_LENGTH = 192  # tokens; enough for most passages

# Everyday ways people might answer "How are you feeling today?", used for the side-by-side report.
SAMPLE_FEELINGS = [
    "Honestly I'm exhausted. Work has been nonstop and I can't switch my brain off at night.",
    "My dad passed away last month and some days I can't stop crying.",
    "I got the job!! I'm so thankful, I can't believe it.",
    "I feel like nobody would notice if I disappeared. I'm so alone.",
    "I said something cruel to my sister and I can't stop thinking about it.",
    "I'm furious. My coworker took credit for my work again.",
    "I have a big exam tomorrow and my chest is tight with nerves.",
    "I'm not sure God is even listening anymore.",
    "Peaceful. Had a slow morning coffee and watched the sunrise.",
    "My friends have been talking behind my back and it really hurts.",
    "The doctor called with test results and I'm scared.",
    "Just numb. Nothing feels like it matters.",
]


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_training_rows() -> list[dict]:
    rows = []
    with open(DATA / "pairs_train.jsonl", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            # Show strongly voted links more often: score 2-4 once, 5-9 twice, 10+ three times.
            repeats = min(3, 1 + p["score"] // 5)
            rows += [{"anchor": p["topic"], "positive": p["passage"]}] * repeats
    random.Random(SEED).shuffle(rows)
    return rows


def build_evaluator() -> InformationRetrievalEvaluator:
    ev = json.load(open(DATA / "eval.json", encoding="utf-8"))
    return InformationRetrievalEvaluator(
        queries={t: t for t in ev["relevant"]},
        corpus=ev["corpus"],
        relevant_docs={t: set(ids) for t, ids in ev["relevant"].items()},
        name="heldout",
        accuracy_at_k=[1, 5, 10],
        precision_recall_at_k=[10],
        mrr_at_k=[10],
        ndcg_at_k=[10],
        map_at_k=[10],
        batch_size=256,
        show_progress_bar=False,
    )


def summarize(scores: dict) -> dict:
    pick = lambda k: next(v for key, v in scores.items() if key.endswith(k))
    return {
        "Hit@1 (best match was one readers voted for)": pick("cosine_accuracy@1"),
        "Hit@10 (a voted passage in the top 10)": pick("cosine_accuracy@10"),
        "Recall@10 (share of voted passages in the top 10)": pick("cosine_recall@10"),
        "MRR@10 (how high the first good match ranks)": pick("cosine_mrr@10"),
    }


def search_psalms(model, index, queries, k=5):
    docs = model.encode([p["text"] for p in index], batch_size=256, normalize_embeddings=True, convert_to_tensor=True)
    qs = model.encode(queries, normalize_embeddings=True, convert_to_tensor=True)
    top = torch.topk(qs @ docs.T, k=k, dim=1)
    return [[(index[i]["id"], float(s)) for s, i in zip(srow.tolist(), irow.tolist())] for srow, irow in zip(top.values, top.indices)]


def main():
    print(f"Device: {device()}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    index = json.load(open(DATA / "psalms_index.json", encoding="utf-8"))
    texts = {p["id"]: p["text"] for p in index}
    evaluator = build_evaluator()

    model = SentenceTransformer(BASE_MODEL, device=device())
    model.max_seq_length = MAX_SEQ_LENGTH

    print("\nTesting the original model on held-out topics...")
    before = summarize(evaluator(model))
    before_search = search_psalms(model, index, SAMPLE_FEELINGS)

    rows = load_training_rows()
    print(f"\nTraining on {len(rows):,} examples for {EPOCHS} epochs...")
    args = SentenceTransformerTrainingArguments(
        output_dir=str(ML / "checkpoints"),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        warmup_ratio=0.1,
        fp16=torch.cuda.is_available(),
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # never put the same topic twice in one batch
        logging_steps=200,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        seed=SEED,
        dataloader_num_workers=0,
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(rows),
        loss=losses.MultipleNegativesRankingLoss(model),
    )
    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60

    print("\nTesting the fine-tuned model on held-out topics...")
    after = summarize(evaluator(model))
    after_search = search_psalms(model, index, SAMPLE_FEELINGS)

    model.save(str(MODEL_DIR))
    print(f"Saved model to {MODEL_DIR}")

    # Embed every Psalms passage once so the app only has to embed the person's message.
    embeddings = model.encode([p["text"] for p in index], batch_size=256, normalize_embeddings=True)
    APP_DATA.mkdir(exist_ok=True)
    with open(APP_DATA / "psalms-embeddings.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "_about": "Generated by ml/train.py. Psalms passages embedded with the DevoMe model "
                "(fine-tuned on OpenBible.info topic data, CC BY 4.0). Do not edit by hand.",
                "model": "devome-psalms",
                "dimensions": int(embeddings.shape[1]),
                "passages": [
                    {
                        "id": p["id"],
                        "chapter": p["chapter"],
                        "verseStart": p["verseStart"],
                        "verseEnd": p["verseEnd"],
                        "embedding": [round(float(x), 5) for x in e],
                    }
                    for p, e in zip(index, embeddings)
                ],
            },
            f,
        )
    print(f"Saved {len(index):,} Psalms embeddings to {APP_DATA / 'psalms-embeddings.json'}")

    # ---------- Report ----------
    lines = [
        "# DevoMe model report",
        "",
        f"Base model: `{BASE_MODEL}`. Trained on {len(rows):,} examples for {EPOCHS} epochs "
        f"in {minutes:.1f} minutes on {device()}.",
        "",
        "## Held-out topics",
        "",
        "671 OpenBible topics the model never saw in training, each searched against all 14,345 passages.",
        "",
        "| Metric | Original | Fine-tuned |",
        "|---|---|---|",
        *[f"| {k} | {before[k]:.3f} | {after[k]:.3f} |" for k in before],
        "",
        "## Everyday feelings (Psalms only)",
        "",
        "Top 5 passages from each model. Judge these yourself: they're the best guide to how it will feel in the app.",
        "",
    ]
    for q, b, a in zip(SAMPLE_FEELINGS, before_search, after_search):
        lines += [f"### “{q}”", "", "| Original | Fine-tuned |", "|---|---|"]
        for (bid, bs), (aid, as_) in zip(b, a):
            lines.append(f"| {bid} ({bs:.2f}) | {aid} ({as_:.2f}) |")
        best = a[0][0]
        lines += ["", f"> Fine-tuned top pick, {best}: {texts[best][:300]}", ""]
    (ML / "report.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "\n".join(f"{k}: {before[k]:.3f} -> {after[k]:.3f}" for k in before))
    print(f"\nReport written to {ML / 'report.md'}")


if __name__ == "__main__":
    main()
