# DevoMe

Answer "How are you feeling today?" and get a daily devotional from the Bible: a passage chosen
for how you feel, a short reflection, a prayer, and one thing to carry into the day.

Everything runs on your own computer. There are no API keys and no AI service bills.

## How it works

1. **Read the feeling:** a small open AI model running locally through [Ollama](https://ollama.com)
   (default `qwen3.5:4b`) tags what you wrote with 1-3 of DevoMe's 18 emotions, writes a one-line
   summary, and flags crisis language. A keyword check flags crisis language too, and either one
   shows help-line details.
2. **Shortlist passages** from the whole Bible, using two sources that cover each other's weak spots:
   - **DevoMe's own model** (`models/devome`) matches your exact words to nearby passages.
   - **The emotion map** (`data/bible-emotions.json`) ranks passages for the detected emotions.

   They alternate to make a shortlist of 4. Passages you saw recently are skipped, and there's some
   randomness so the same feeling doesn't always bring the same passage.
3. **Fetch the text:** the real text comes from [bible-api.com](https://bible-api.com) in your
   translation. Scripture is never quoted from an AI model's memory.
4. **Choose and write:** the local AI picks the passage whose meaning *in context* fits best and writes
   the devotional around its exact words.

A devotional takes about 8-10 seconds on an RTX 2060, plus about 15 seconds for the first one while
the AI model loads. After 10 idle minutes the model unloads to free the GPU.

## Run it

```sh
npm install
winget install Ollama.Ollama     # once
ollama pull qwen3.5:4b           # once, about 3 GB
npm run download:whisper         # once, about 250 MB (optional: turns on voice input)
npm run dev                      # http://localhost:3000
```

To try a different local model, `ollama pull <name>` it and set `DEVOME_LLM=<name>` in `.env`
(see `.env.example`). `phi4-mini` is faster and smaller, but its writing is plainer.

## Voice input

The **Speak** button records from the microphone. The browser converts the recording to 16 kHz audio and
sends it to DevoMe's own server, where [Whisper](https://github.com/openai/whisper) (`small.en`, run with
transformers.js) turns it into text on your computer. The voice never goes to an outside service. The
text lands in the box so you can check it before finding your devotional. Recordings stop after
90 seconds, and about 10 seconds of speech takes about 2 seconds to transcribe.

For a smaller, faster but less accurate model, run `npm run download:whisper base.en` and delete
`models/whisper-small.en`. The button only appears once a Whisper model is downloaded.

## The emotion map

Built from [OpenBible.info](https://www.openbible.info/topics)'s topic data, where readers vote on which
verses speak to topics like "anxiety" or "grief". It's licensed CC BY 4.0, so the page credits it.

- `data/emotion-topics.json`: **edit this.** For each emotion it lists the OpenBible topics behind it
  (e.g. "anxious" = anxiety, worry, nervousness, panic attacks...). It also has optional everyday
  `examples`, which help recognise the emotion when the local AI isn't available.
- `npm run build:emotions` downloads the latest OpenBible data and regenerates
  `data/bible-emotions.json`, printing the top passages per emotion so you can sanity-check it.

Votes don't capture context: for example, "joyful" includes Psalm 2:4, where God laughs at rebellious
nations. That's why the AI makes the final choice from a shortlist rather than the app taking the top score.

## DevoMe's own model

`ml/` fine-tunes a small embedding model (from `all-MiniLM-L6-v2`) on all 71,000 of OpenBible's
topic-to-passage votes, so it can match what someone writes, in their own words, to nearby passages.
It searches about 13,800 passages from across the Bible (every one OpenBible links to a topic, within one
chapter and at most 20 verses long) in about 15 ms. Their embeddings are stored as float16 in
`data/bible-embeddings.f16` (about 11 MB), with the references in `data/bible-passages.json`.

```sh
py -3.14 -m venv ml\.venv
ml\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
ml\.venv\Scripts\python -m pip install -r ml\requirements.txt
ml\.venv\Scripts\python ml\prepare.py   # download OpenBible votes + World English Bible, build training data
ml\.venv\Scripts\python ml\train.py     # fine-tune (about 25 min on an RTX 2060), embed passages, write ml/report.md
ml\.venv\Scripts\python ml\export.py    # export to ONNX for the Node app
```

To rebuild the searchable passages without retraining (for example after changing which passages
`prepare.py` includes), run `prepare.py` and then `ml\.venv\Scripts\python ml\embed.py` (a few seconds).

`ml/report.md` compares the original and fine-tuned models on held-out topics and on everyday feelings.

## Files

- `src/devotional.ts`: the pipeline (read the feeling, shortlist, fetch, write)
- `src/local-llm.ts`: talks to the local AI model through Ollama
- `src/feelings.ts`: crisis keyword check, plus emotion reading with DevoMe's own model as a fallback
- `src/matcher.ts`: runs DevoMe's own model to match text to passages
- `src/speech.ts`: speech-to-text with Whisper, for voice input
- `src/emotions.ts`: loads the emotion map and ranks passages
- `src/bible.ts`: translations list and Bible API lookup
- `src/server.ts`: Express server (`POST /api/devotional`, `GET /api/translations`)
- `scripts/build-emotion-map.ts`: builds the emotion map from OpenBible.info data
- `data/books.json`: OpenBible book codes and their English names, shared by the scripts above
- `scripts/download-whisper.ts`: downloads the Whisper speech model
- `ml/`: training, testing, embedding and export scripts for DevoMe's own model
- `public/index.html`: the web page

## Translations

The dropdown offers the public-domain English translations on [bible-api.com](https://bible-api.com/):
WEB (the default), BSB, KJV, ASV, BBE, Darby and Douay-Rheims. No key is needed and there are no
quoting limits. Copyrighted translations (ESV, NIV, NLT) were left out because each needs a
publisher's API key and licence.
