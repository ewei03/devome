// Runs DevoMe's own fine-tuned model (ml/train.py) to find psalms that match what someone wrote.
// The model turns text into a list of 384 numbers (an embedding) where similar meanings land close
// together. Every Psalms passage was embedded ahead of time, so a search is one embedding plus
// 1,209 dot products: a few milliseconds, no API calls.

import { env, pipeline } from "@huggingface/transformers";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const MODELS = path.join(root, "models");
const MODEL_NAME = "devome-psalms";
const EMBEDDINGS = path.join(root, "data", "psalms-embeddings.json");

export interface ModelMatch {
  id: string; // e.g. "Psalm 34:17-18"
  chapter: number;
  verseStart: number;
  verseEnd: number;
  similarity: number;
}

interface IndexedPassage {
  id: string;
  chapter: number;
  verseStart: number;
  verseEnd: number;
  embedding: Float32Array;
}

/** True once ml/train.py and ml/export.py have produced the model and the embedded Psalms. */
export const modelAvailable = () =>
  existsSync(path.join(MODELS, MODEL_NAME, "onnx", "model.onnx")) && existsSync(EMBEDDINGS);

let index: IndexedPassage[] | undefined;
function getIndex(): IndexedPassage[] {
  if (index) return index;
  const data = JSON.parse(readFileSync(EMBEDDINGS, "utf8")) as {
    passages: { id: string; chapter: number; verseStart: number; verseEnd: number; embedding: number[] }[];
  };
  return (index = data.passages.map((p) => ({
    id: `Psalm ${p.chapter}:${p.verseStart}${p.verseEnd > p.verseStart ? `-${p.verseEnd}` : ""}`,
    chapter: p.chapter,
    verseStart: p.verseStart,
    verseEnd: p.verseEnd,
    embedding: Float32Array.from(p.embedding),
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
  a.chapter === b.chapter && a.verseStart <= b.verseEnd && b.verseStart <= a.verseEnd;

/**
 * Finds `count` psalms for what someone wrote: ranks all passages by similarity, drops recent and
 * overlapping ones, then samples from the best few (favouring the closest) for variety.
 */
export async function matchPsalms(text: string, recent: string[] = [], count = 4): Promise<ModelMatch[]> {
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
      chapter: p.chapter,
      verseStart: p.verseStart,
      verseEnd: p.verseEnd,
      similarity: Math.round(similarity * 1000) / 1000,
    }));
}
