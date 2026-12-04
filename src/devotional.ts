// Builds a devotional entirely on this computer:
//   1. a local AI model (Ollama) reads how the person feels       -> emotions, summary, crisis flag
//   2. DevoMe's own model + the emotion map shortlist 4 passages   -> no AI service involved
//   3. bible-api.com supplies the real text of each
//   4. the local AI model picks the passage that fits in context and writes the devotional

import { z } from "zod";
import { fetchPassage, type Passage } from "./bible.js";
import { EMOTION_KEYS, emotionLabel, matchedLabels, rankPassages, type DetectedEmotion, type RankedPassage } from "./emotions.js";
import { detectEmotions, soundsLikeCrisis } from "./feelings.js";
import { askLocalModel, LocalModelUnavailable } from "./local-llm.js";
import { matchPassages, modelAvailable } from "./matcher.js";

const PASTORAL_GUIDELINES = `You write daily devotionals: a warm, pastorally sensitive companion who helps people meet
God in Scripture on whatever kind of day they're having. You are gentle, honest and never preachy or dismissive.
You never tell people their feelings are wrong or that faith should make them feel better quickly.
Scripture holds lament as well as joy: meet people where they are. Write in plain, warm English.
Speak to the reader as "you" and never address them, or yourself, by any name.`;

const clamp = (n: number, min: number, max: number) => Math.min(max, Math.max(min, Math.round(n)));

// ---------- Step 1: read how the person feels ----------

const FeelingReading = z.object({
  feeling_summary: z.string(),
  emotions: z.array(z.object({ emotion: z.enum(EMOTION_KEYS), intensity: z.number() })),
  in_crisis: z.boolean(),
});

async function readFeeling(feeling: string) {
  const crisisByKeywords = soundsLikeCrisis(feeling);
  try {
    const r = await askLocalModel(
      FeelingReading,
      PASTORAL_GUIDELINES,
      `Someone answered "How are you feeling today?" with:

<feeling>
${feeling}
</feeling>

Return JSON with:
- feeling_summary: one short, gentle sentence naming what they seem to feel, speaking to them as "you".
- emotions: the 1 to 3 emotions that fit best, strongest first, each with an intensity of 1 (a little), 2 (clearly) or 3 (strongly).
  Choose only from: ${EMOTION_KEYS.map((k) => `${k} (${emotionLabel(k)})`).join(", ")}.
  Read carefully: good news (a new baby, a new job) is joyful or grateful, not grief.
- in_crisis: true if they mention wanting to die, self-harm, suicide, abuse, or being in danger.`,
      { temperature: 0.2, maxTokens: 400 },
    );
    const emotions = r.emotions.slice(0, 3).map((e) => ({ emotion: e.emotion, intensity: clamp(e.intensity, 1, 3) }));
    return {
      feelingSummary: r.feeling_summary,
      emotions: emotions.length ? emotions : await detectEmotions(feeling),
      inCrisis: r.in_crisis || crisisByKeywords, // either check is enough to show help-line details
    };
  } catch (error) {
    if (!(error instanceof LocalModelUnavailable)) console.warn("Local model couldn't read the feeling:", error);
    throw error;
  }
}

// ---------- Step 2: shortlist passages ----------

type Source = "model" | "emotion-map";
type Shortlisted = Pick<RankedPassage, "id" | "book" | "chapter" | "verseStart" | "verseEnd"> & { source: Source };

const SHORTLIST_SIZE = 4;

const overlaps = (a: Shortlisted, b: Shortlisted) =>
  a.book === b.book && a.chapter === b.chapter && a.verseStart <= b.verseEnd && b.verseStart <= a.verseEnd;

/**
 * Shortlists passages from two sources that cover each other's weak spots:
 *  - DevoMe's own model reads the person's exact words (good at specific situations, like betrayal by a friend)
 *  - the emotion map works from the detected emotions (good at clear themes, like guilt -> 1 John 1:9 or Psalm 51)
 * They alternate; if one source runs short, the other fills in. Without a trained model, the map does it all.
 */
export async function shortlist(feeling: string, recent: string[], detected: DetectedEmotion[]) {
  const tag = (source: Source) => (p: Omit<Shortlisted, "source">): Shortlisted => ({ ...p, source });
  const fromMap = (avoid: string[]) => rankPassages(detected, avoid, SHORTLIST_SIZE).map(tag("emotion-map"));
  const fromModel = async (avoid: string[]) =>
    modelAvailable() ? (await matchPassages(feeling, avoid, SHORTLIST_SIZE)).map(tag("model")) : [];

  const build = async (avoid: string[]) => {
    const [model, map] = [await fromModel(avoid), fromMap(avoid)];
    const picked: Shortlisted[] = [];
    const add = (p: Shortlisted) => {
      if (picked.length < SHORTLIST_SIZE && !picked.some((q) => overlaps(p, q))) picked.push(p);
    };
    for (let i = 0; i < SHORTLIST_SIZE; i++) {
      if (model[i]) add(model[i]);
      if (map[i]) add(map[i]);
    }
    return picked;
  };

  const found = await build(recent);
  return found.length ? found : build([]); // everything was recent; allow repeats
}

/** Shuffles so the AI doesn't lean towards whichever passage happens to be listed first. */
const shuffle = <T,>(items: T[]) => {
  const a = [...items];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
};

// ---------- Step 3: choose a passage and write the devotional ----------

const Devotional = z.object({
  chosen: z.number(),
  title: z.string(),
  reflection: z.array(z.string()),
  prayer: z.string(),
  takeaway: z.string(),
});

async function writeDevotional(feeling: string, candidates: Passage[]) {
  const passages = candidates
    .map((p, i) => `<passage number="${i + 1}" reference="${p.reference}">\n${p.verses.map((v) => `[${v.verse}] ${v.text}`).join("\n")}\n</passage>`)
    .join("\n\n");

  return askLocalModel(
    Devotional,
    PASTORAL_GUIDELINES,
    `Write today's devotional for this person.

<feeling>
${feeling}
</feeling>

Here are ${candidates.length} Bible passages:

${passages}

1. Choose the ONE passage that best speaks to how they feel. Think about what it means in its book and setting,
   not just its words: skip one whose meaning doesn't fit (for example, God laughing at His enemies is not about
   joy, and a warning or judgment spoken to someone else is not a comfort).
2. Write the devotional around that passage. Speak to them as "you". If you quote scripture, copy the chosen
   passage's words exactly; never quote anything else.

Return JSON with:
- chosen: the number of the passage you chose
- title: a short, gentle title of under 8 words
- reflection: 2 to 3 short paragraphs connecting the passage to how they feel
- prayer: a short prayer of 3 to 5 sentences they could pray, written as "I"
- takeaway: one practical, gentle thing to carry into today`,
    { temperature: 0.7, maxTokens: 1200 },
  );
}

// ---------- The whole pipeline ----------

export async function createDevotional(feeling: string, translation: string, recent: string[] = []) {
  const reading = await readFeeling(feeling);

  const ranked = shuffle(await shortlist(feeling, recent, reading.emotions));
  if (!ranked.length) throw new Error("Couldn't find a passage for that feeling.");

  const fetched = await Promise.all(
    ranked.map((r) =>
      fetchPassage({ book: r.book, chapter: r.chapter, verseStart: r.verseStart, verseEnd: r.verseEnd }, translation).catch(() => null),
    ),
  );
  const candidates = ranked
    .map((r, i) => ({ ranked: r, passage: fetched[i] }))
    .filter((c): c is { ranked: Shortlisted; passage: Passage } => c.passage !== null);
  if (!candidates.length) throw new Error("Couldn't load the passage text. Please try again.");

  const devotional = await writeDevotional(feeling, candidates.map((c) => c.passage));
  const chosen = candidates[clamp(devotional.chosen, 1, candidates.length) - 1];

  return {
    feelingSummary: reading.feelingSummary,
    inCrisis: reading.inCrisis,
    emotions: reading.emotions.map((e) => emotionLabel(e.emotion)),
    passageId: chosen.ranked.id,
    matched: matchedLabels(chosen.ranked.id, reading.emotions), // why readers link it to these feelings
    source: chosen.ranked.source, // which source suggested the chosen passage
    shortlist: candidates.map((c) => ({ id: c.ranked.id, source: c.ranked.source })),
    passage: chosen.passage,
    title: devotional.title,
    reflection: devotional.reflection.slice(0, 4),
    prayer: devotional.prayer,
    takeaway: devotional.takeaway,
  };
}
