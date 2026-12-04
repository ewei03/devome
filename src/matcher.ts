// Runs DevoMe's own fine-tuned model (ml/train.py) to find passages that match what someone wrote.
// The model turns text into a list of 384 numbers (an embedding) where similar meanings land close
// together. Every passage was embedded ahead of time (ml/embed.py), so a search is one embedding plus
// about 14,000 dot products: a few milliseconds, no API calls.

import { env, pipeline } from "@huggingface/transformers";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const MODELS = path.join(root, "models");
const MODEL_NAME = "devome";
const PASSAGES = path.join(root, "data", "bible-passages.json");
const EMBEDDINGS = path.join(root, "data", "bible-embeddings.f16");

export interface ModelMatch {
  id: string; // e.g. "Psalm 34:17-18", "Romans 8:28"
  book: string; // e.g. "Psalms"
  chapter: number;
  verseStart: number;
  verseEnd: number;
  similarity: number;
}

interface IndexedPassage {
  id: string;
  book: string;
  chapter: number;
  verseStart: number;
  verseEnd: number;
  embedding: Float32Array;
}

/** True once ml/train.py and ml/export.py have produced the model and the embedded passages. */
export const modelAvailable = () =>
  existsSync(path.join(MODELS, MODEL_NAME, "onnx", "model.onnx")) && existsSync(PASSAGES) && existsSync(EMBEDDINGS);

/** How a passage is shown and remembered, e.g. "Psalm 34:17-18" (one psalm, so singular) or "Romans 8:28". */
export const passageId = (p: { book: string; chapter: number; verseStart: number; verseEnd: number }) =>
  `${p.book === "Psalms" ? "Psalm" : p.book} ${p.chapter}:${p.verseStart}${p.verseEnd > p.verseStart ? `-${p.verseEnd}` : ""}`;

let index: IndexedPassage[] | undefined;
function getIndex(): IndexedPassage[] {
  if (index) return index;
  const data = JSON.parse(readFileSync(PASSAGES, "utf8")) as {
    dimensions: number;
    passages: { book: string; chapter: number; verseStart: number; verseEnd: number }[];
  };
  const bytes = readFileSync(EMBEDDINGS);
  const all = Float32Array.from(new Float16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2));
  const dims = data.dimensions;
  if (all.length !== data.passages.length * dims) {
    throw new Error("bible-embeddings.f16 doesn't match bible-passages.json: rebuild both with ml/embed.py");
  }
  return (index = data.passages.map((p, i) => ({
    ...p,
    id: passageId(p),
    embedding: all.subarray(i * dims, (i + 1) * dims),
  })));
}

type Extractor = (
  text: string | string[],
  options: { pooling: "mean"; normalize: boolean },
) => Promise<{ data: Float32Array; dims: number[] }>;
let extractor: Promise<Extractor> | undefined;
function getExtractor(): Promise<Extractor> {
  env.localModelPath = MODELS + path.sep;
  env.allowRemoteModels = false; // only ever load our own model from disk
  return (extractor ??= pipeline("feature-extraction", MODEL_NAME, { dtype: "fp32" }) as unknown as Promise<Extractor>);
}

/** Same as the Python side: mean pooling + normalizing, so a dot product is cosine similarity. */
export async function embed(text: string): Promise<Float32Array> {
  const extract = await getExtractor();
  return (await extract(text, { pooling: "mean", normalize: true })).data;
}

/** Embeds several texts. One at a time, so no padding is involved (it matches Python exactly). */
export async function embedMany(texts: string[]): Promise<Float32Array[]> {
  const out: Float32Array[] = [];
  for (const t of texts) out.push(await embed(t));
  return out;
}

const dot = (a: Float32Array, b: Float32Array) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};

const overlaps = (a: IndexedPassage, b: IndexedPassage) =>
  a.book === b.book && a.chapter === b.chapter && a.verseStart <= b.verseEnd && b.verseStart <= a.verseEnd;

/**
 * Finds `count` passages for what someone wrote: ranks all passages by similarity, drops recent and
 * overlapping ones, then samples from the best few (favouring the closest) for variety.
 */
export async function matchPassages(text: string, recent: string[] = [], count = 4): Promise<ModelMatch[]> {
  const query = await embed(text);
  const recentSet = new Set(recent);
  const ranked = getIndex()
    .map((p) => ({ p, similarity: dot(query, p.embedding) }))
    .filter((x) => !recentSet.has(x.p.id))
    .sort((a, b) => b.similarity - a.similarity);

  const pool: typeof ranked = [];
  for (const x of ranked) {
    if (pool.length >= count * 2) break;
    if (!pool.some((y) => overlaps(x.p, y.p))) pool.push(x);
  }

  // Weighted sampling: a passage 0.05 less similar than the best is about e^-1 as likely to be picked.
  const best = pool[0]?.similarity ?? 0;
  const weight = (s: number) => Math.exp((s - best) / 0.05);
  const picked: typeof ranked = [];
  while (picked.length < count && pool.length) {
    const total = pool.reduce((sum, x) => sum + weight(x.similarity), 0);
    let r = Math.random() * total;
    const i = pool.findIndex((x) => (r -= weight(x.similarity)) <= 0);
    picked.push(...pool.splice(i === -1 ? pool.length - 1 : i, 1));
  }

  return picked
    .sort((a, b) => b.similarity - a.similarity)
    .map(({ p, similarity }) => ({
      id: p.id,
      book: p.book,
      chapter: p.chapter,
      verseStart: p.verseStart,
      verseEnd: p.verseEnd,
      similarity: Math.round(similarity * 1000) / 1000,
    }));
}
