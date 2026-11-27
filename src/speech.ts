// Turns speech into text on this computer with Whisper (downloaded by `npm run download:whisper`).
// The browser records and converts the audio to 16 kHz mono samples; nothing is sent anywhere else.

import { env, pipeline } from "@huggingface/transformers";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const MODELS = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "models");
const CANDIDATES = ["whisper-small.en", "whisper-base.en"]; // first one downloaded wins
export const SAMPLE_RATE = 16_000;
export const MAX_SECONDS = 90;

const modelName = () =>
  CANDIDATES.find((m) => existsSync(path.join(MODELS, m, "onnx", "encoder_model_quantized.onnx")));

export const speechAvailable = () => modelName() !== undefined;

type Transcriber = (
  audio: Float32Array,
  options: { chunk_length_s: number; stride_length_s: number },
) => Promise<{ text: string }>;
let transcriber: Promise<Transcriber> | undefined;

function getTranscriber(): Promise<Transcriber> {
  const name = modelName();
  if (!name) throw new Error("Voice isn't set up: run `npm run download:whisper` first.");
  env.localModelPath = MODELS + path.sep;
  env.allowRemoteModels = false;
  return (transcriber ??= pipeline("automatic-speech-recognition", name, { dtype: "q8" }) as unknown as Promise<Transcriber>);
}

/** Loads Whisper ahead of time so the first recording isn't slow. */
export const warmUpSpeech = () => (speechAvailable() ? getTranscriber().then(() => undefined) : Promise.resolve());

/** `audio` is mono, 16 kHz, values between -1 and 1. */
export async function transcribe(audio: Float32Array): Promise<string> {
  const run = await getTranscriber();
  // Long recordings are handled in overlapping 30-second chunks.
  const { text } = await run(audio, { chunk_length_s: 30, stride_length_s: 5 });
  return text
    .replace(/\[(BLANK_AUDIO|MUSIC|NOISE)[^\]]*\]|\((music|silence|inaudible)\)/gi, "")
    .replace(/\s+/g, " ")
    .trim();
}
