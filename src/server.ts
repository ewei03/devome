// Load optional settings (PORT, DEVOME_LLM, OLLAMA_URL) from .env if present.
try {
  process.loadEnvFile();
} catch {
  // no .env file; the defaults are fine
}

import express from "express";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DEFAULT_TRANSLATION, TRANSLATIONS, isTranslationId } from "./bible.js";
import { createDevotional } from "./devotional.js";
import { warmUp } from "./feelings.js";
import { LOCAL_MODEL, LocalModelUnavailable } from "./local-llm.js";
import { MAX_SECONDS, SAMPLE_RATE, speechAvailable, transcribe, warmUpSpeech } from "./speech.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const app = express();
app.use(express.json({ limit: "20kb" }));
app.use(express.static(path.join(here, "..", "public")));

app.get("/api/translations", (_req, res) => {
  res.json({ default: DEFAULT_TRANSLATION, translations: TRANSLATIONS });
});

app.get("/api/features", (_req, res) => {
  res.json({ voice: speechAvailable() });
});

// Voice: the browser sends 16 kHz mono audio as raw 32-bit float samples.
app.post(
  "/api/transcribe",
  express.raw({ type: "application/octet-stream", limit: `${Math.ceil((MAX_SECONDS * SAMPLE_RATE * 4) / 1e6) + 1}mb` }),
  async (req, res) => {
    if (!speechAvailable()) return res.status(503).json({ error: "Voice isn't set up: run `npm run download:whisper`." });
    const body = req.body as Buffer;
    if (!Buffer.isBuffer(body) || body.length < 4 || body.length % 4 !== 0) {
      return res.status(400).json({ error: "That recording couldn't be read." });
    }
    // Copy into an aligned buffer, then read as floats.
    const audio = new Float32Array(body.buffer.slice(body.byteOffset, body.byteOffset + body.length));
    if (audio.length > MAX_SECONDS * SAMPLE_RATE) {
      return res.status(413).json({ error: `Please keep recordings under ${MAX_SECONDS} seconds.` });
    }
    try {
      res.json({ text: await transcribe(audio) });
    } catch (error) {
      console.error(error);
      res.status(500).json({ error: "Couldn't transcribe that recording. Please try again." });
    }
  },
);

app.post("/api/devotional", async (req, res) => {
  const feeling = typeof req.body?.feeling === "string" ? req.body.feeling.trim() : "";
  const translation = req.body?.translation;

  if (!feeling) return res.status(400).json({ error: "Tell me a little about how you're feeling." });
  if (feeling.length > 2000) return res.status(400).json({ error: "Please keep it under 2000 characters." });
  if (!isTranslationId(translation)) return res.status(400).json({ error: "Unknown translation." });

  // Passages the person was shown recently, so they get something new.
  const recent = Array.isArray(req.body?.recent)
    ? req.body.recent.filter((r: unknown): r is string => typeof r === "string").slice(0, 30)
    : [];

  try {
    res.json(await createDevotional(feeling, translation, recent));
  } catch (error) {
    console.error(error);
    if (error instanceof LocalModelUnavailable) {
      return res.status(503).json({ error: `DevoMe's local AI isn't ready: ${error.message}` });
    }
    res.status(500).json({ error: error instanceof Error ? error.message : "Something went wrong." });
  }
});

const port = Number(process.env.PORT ?? 3000);
app.listen(port, () => {
  console.log(`DevoMe running at http://localhost:${port} (writing with ${LOCAL_MODEL} via Ollama)`);
  // Load models now so they're ready before the first visitor.
  warmUp()
    .then(() => warmUpSpeech())
    .catch((e) => console.warn("Couldn't preload a model:", e));
  if (!speechAvailable()) console.log("Voice input is off. Turn it on with: npm run download:whisper");
});
