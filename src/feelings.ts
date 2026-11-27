// Reads someone's emotions and checks for crisis language, all locally, without any AI service.
//
// Emotions: each of DevoMe's 18 emotions is described by its OpenBible topics (data/emotion-topics.json,
// e.g. "anxious" = anxiety, worry, nervousness, panic attacks...). DevoMe's own model embeds those
// topics once; a message's emotions are the ones whose topics sit closest to it in meaning.

import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { DetectedEmotion } from "./emotions.js";
import { embed, embedMany } from "./matcher.js";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const mapping = JSON.parse(readFileSync(path.join(root, "data", "emotion-topics.json"), "utf8")) as {
  emotions: Record<string, { label: string; topics: string[]; examples?: string[] }>;
};

let prototypes: Promise<{ emotion: string; vectors: Float32Array[] }[]> | undefined;
/** Embeds every emotion's topics once (about 330 short phrases). */
function getPrototypes() {
  return (prototypes ??= (async () =>
    Promise.all(
      Object.entries(mapping.emotions).map(async ([emotion, { label, topics, examples = [] }]) => ({
        emotion,
        vectors: await embedMany([`feeling ${label}`, ...topics.map((t) => `feeling ${t}`), ...examples]),
      })),
    ))());
}

/** Loads the model and embeds the emotion topics ahead of the first request. */
export const warmUp = () => getPrototypes().then(() => undefined);

const dot = (a: Float32Array, b: Float32Array) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};

/**
 * Scores each emotion by the average similarity of its 3 closest topics, then keeps the best one
 * plus any within a small margin of it (at most 3). Intensity reflects how clearly each stands out.
 */
export async function detectEmotions(text: string): Promise<DetectedEmotion[]> {
  const [query, protos] = await Promise.all([embed(text), getPrototypes()]);
  const scored = protos
    .map(({ emotion, vectors }) => {
      const sims = vectors.map((v) => dot(query, v)).sort((a, b) => b - a);
      return { emotion, score: (sims[0] + sims[1] + sims[2]) / 3 };
    })
    .sort((a, b) => b.score - a.score);

  const best = scored[0].score;
  return scored
    .filter((s, i) => i === 0 || s.score >= best - 0.045)
    .slice(0, 3)
    .map((s) => ({ emotion: s.emotion, intensity: s.score >= best - 0.015 ? 3 : s.score >= best - 0.03 ? 2 : 1 }));
}

// ---------- Crisis check ----------
// Deliberately broad: showing crisis-line details to someone who didn't need them costs little;
// missing someone who did costs a lot. The local AI model also flags crisis, and either one is enough.

const CRISIS_PATTERNS: RegExp[] = [
  /\bsuicid/i,
  /\bkill(ing)? my ?self\b/i,
  /\b(want|wants|wanted|going|trying|tried) to kill me\b/i,
  /\bend (it all|my life|things)\b/i,
  /\b(want|wanna|going|plan(ning)?) to die\b/i,
  /\b(don'?t|do not) want to (be alive|live|exist|wake up)\b/i,
  /\bno (reason|point) (to|in) (live|living|go on|going on)\b/i,
  /\bbetter off (dead|without me)\b/i,
  /\b(self[- ]?harm|cutting myself|cut myself|hurt(ing)? myself)\b/i,
  /\bnot (be|being) here anymore\b/i,
  /\boverdos/i,
  /\b(he|she|they|my (husband|wife|partner|boyfriend|girlfriend|dad|father|mom|mum|mother|parent)s?) (hits?|hit|beats?|beat|chokes?|choked|hurts?|abuses?|abused|threatens?|threatened) me\b/i,
  /\b(being|been|getting) (abused|beaten|hit|threatened)\b/i,
  /\b(i'?m|i am|i feel) (not safe|unsafe|in danger)\b/i,
  /\bafraid (he|she|they)('ll| will| might) (hurt|kill)\b/i,
];

export const soundsLikeCrisis = (text: string) => CRISIS_PATTERNS.some((p) => p.test(text));
