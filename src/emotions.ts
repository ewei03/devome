// Loads the Bible emotion map (built by scripts/build-emotion-map.ts from OpenBible.info data)
// and ranks passages for a set of detected emotions.

import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

interface MapPassage {
  id: string; // e.g. "Psalm 34:17-18", "Romans 8:28"
  book: string; // e.g. "Psalms"
  chapter: number;
  verseStart: number;
  verseEnd: number;
  scores: Record<string, number>; // emotion -> 0..1
  topics: Record<string, string[]>; // emotion -> OpenBible topics behind the score
}

interface EmotionMap {
  emotions: Record<string, string>; // key -> label
  passages: MapPassage[];
}

const file = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "data", "bible-emotions.json");
const map = JSON.parse(readFileSync(file, "utf8")) as EmotionMap;
const byId = new Map(map.passages.map((p) => [p.id, p]));

export const EMOTION_KEYS = Object.keys(map.emotions) as [string, ...string[]];
export const emotionLabel = (key: string) => map.emotions[key] ?? key;

export interface DetectedEmotion {
  emotion: string;
  intensity: number; // 1 = a little, 2 = clearly, 3 = strongly
}

export interface RankedPassage {
  id: string;
  book: string;
  chapter: number;
  verseStart: number;
  verseEnd: number;
  score: number;
  /** The person's emotions (as labels) that this passage is linked to, strongest link first. */
  matched: string[];
  /** OpenBible topics that connected this passage to the person's emotions. */
  topics: string[];
}

/** The person's emotions (as labels) that readers linked to this passage, strongest first. */
export function matchedLabels(id: string, detected: DetectedEmotion[]): string[] {
  const p = byId.get(id);
  if (!p) return [];
  return detected
    .filter((d) => p.scores[d.emotion])
    .sort((a, b) => b.intensity * p.scores[b.emotion] - a.intensity * p.scores[a.emotion])
    .map((d) => emotionLabel(d.emotion));
}

const overlaps = (a: MapPassage, b: MapPassage) =>
  a.book === b.book && a.chapter === b.chapter && a.verseStart <= b.verseEnd && b.verseStart <= a.verseEnd;

/**
 * Picks `count` candidate passages: ranks every passage by how strongly it matches the emotions,
 * drops recently shown and overlapping ones, then samples from the top of the list (weighted by
 * score) so the same feeling doesn't always produce the same passage.
 */
export function rankPassages(detected: DetectedEmotion[], recent: string[] = [], count = 4): RankedPassage[] {
  const recentSet = new Set(recent);
  const scored = map.passages
    .map((p) => ({
      p,
      score: detected.reduce((sum, d) => sum + d.intensity * (p.scores[d.emotion] ?? 0), 0),
    }))
    .filter((x) => x.score > 0 && !recentSet.has(x.p.id))
    .sort((a, b) => b.score - a.score);

  // Keep the best non-overlapping passages as the pool to sample from.
  const pool: typeof scored = [];
  for (const x of scored) {
    if (pool.length >= count * 2) break;
    if (!pool.some((y) => overlaps(x.p, y.p))) pool.push(x);
  }

  // Weighted sampling without replacement.
  const picked: typeof scored = [];
  while (picked.length < count && pool.length) {
    const total = pool.reduce((s, x) => s + x.score, 0);
    let r = Math.random() * total;
    const i = pool.findIndex((x) => (r -= x.score) <= 0);
    picked.push(...pool.splice(i === -1 ? pool.length - 1 : i, 1));
  }

  return picked
    .sort((a, b) => b.score - a.score)
    .map(({ p, score }) => ({
      id: p.id,
      book: p.book,
      chapter: p.chapter,
      verseStart: p.verseStart,
      verseEnd: p.verseEnd,
      score: Math.round(score * 100) / 100,
      matched: detected
        .filter((d) => p.scores[d.emotion])
        .sort((a, b) => b.intensity * p.scores[b.emotion] - a.intensity * p.scores[a.emotion])
        .map((d) => emotionLabel(d.emotion)),
      topics: [...new Set(detected.flatMap((d) => p.topics[d.emotion] ?? []))],
    }));
}
