// Fetches real passage text from bible-api.com (free, no key, public-domain translations).
// Scripture always comes from here, never from the model's memory.

/** A passage reference. Always within one chapter. */
export interface PassageRef {
  book: string; // English book name, e.g. "Psalms", "1 Corinthians"
  chapter: number;
  verseStart: number;
  verseEnd: number;
}

export interface Passage {
  reference: string;
  verses: { chapter: number; verse: number; text: string }[];
  translationName: string;
}

export const DEFAULT_TRANSLATION = "web";

export const TRANSLATIONS = [
  { id: "web", name: "World English Bible (WEB)" },
  { id: "bsb", name: "Berean Standard Bible (BSB)" },
  { id: "kjv", name: "King James Version (KJV)" },
  { id: "asv", name: "American Standard Version (ASV)" },
  { id: "bbe", name: "Bible in Basic English (BBE)" },
  { id: "darby", name: "Darby Bible" },
  { id: "dra", name: "Douay-Rheims 1899 American Edition" },
] as const;

export function isTranslationId(value: unknown): value is (typeof TRANSLATIONS)[number]["id"] {
  return TRANSLATIONS.some((t) => t.id === value);
}

const formatRef = (r: PassageRef) =>
  `${r.book} ${r.chapter}:${r.verseStart}${r.verseEnd > r.verseStart ? `-${r.verseEnd}` : ""}`;

const clean = (s: string) => s.replace(/\s+/g, " ").trim();

interface BibleApiResponse {
  reference: string;
  translation_name: string;
  verses: { chapter: number; verse: number; text: string }[];
}

/** Returns the passage, or null if the reference can't be found in that translation. */
export async function fetchPassage(ref: PassageRef, translation: string): Promise<Passage | null> {
  const url = `https://bible-api.com/${encodeURIComponent(formatRef(ref))}?translation=${translation}`;
  const res = await fetch(url, { signal: AbortSignal.timeout(10_000) });
  if (res.status === 404 || res.status === 400) return null;
  if (!res.ok) throw new Error(`Bible API returned ${res.status} for "${formatRef(ref)}"`);

  const data = (await res.json()) as BibleApiResponse;
  if (!data.verses?.length) return null;
  return {
    reference: data.reference,
    verses: data.verses.map((v) => ({ chapter: v.chapter, verse: v.verse, text: clean(v.text) })),
    translationName: data.translation_name,
  };
}
