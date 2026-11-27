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

const here = path.dirname(fileURLToPath(import.meta.url));
const app = express();
app.use(express.json({ limit: "20kb" }));
app.use(express.static(path.join(here, "..", "public")));

app.get("/api/translations", (_req, res) => {
  res.json({ default: DEFAULT_TRANSLATION, translations: TRANSLATIONS });
});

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
  warmUp().catch((e) => console.warn("Couldn't preload the matching model:", e)); // ready before the first visitor
});
