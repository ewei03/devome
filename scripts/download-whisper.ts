// Downloads an English Whisper speech-to-text model (ONNX, quantized) into models/ so DevoMe can
// turn speech into text on this computer. Voice recordings never leave the machine.
//
// Run with: npm run download:whisper            (small.en, ~250 MB, more accurate)
//           npm run download:whisper base.en    (~77 MB, faster)

import { createWriteStream, existsSync, mkdirSync, statSync } from "node:fs";
import path from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";

const size = process.argv[2] ?? "small.en";
if (!["small.en", "base.en"].includes(size)) throw new Error(`Unknown size "${size}". Use small.en or base.en.`);

const repo = `onnx-community/whisper-${size}`;
const out = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "models", `whisper-${size}`);
const FILES = [
  "config.json",
  "generation_config.json",
  "preprocessor_config.json",
  "tokenizer.json",
  "tokenizer_config.json",
  "special_tokens_map.json",
  "added_tokens.json",
  "normalizer.json",
  "onnx/encoder_model_quantized.onnx",
  "onnx/decoder_model_merged_quantized.onnx",
];

mkdirSync(path.join(out, "onnx"), { recursive: true });
for (const file of FILES) {
  const dest = path.join(out, file);
  if (existsSync(dest) && statSync(dest).size > 0) {
    console.log(`have      ${file}`);
    continue;
  }
  const res = await fetch(`https://huggingface.co/${repo}/resolve/main/${file}`);
  if (!res.ok || !res.body) throw new Error(`Download failed for ${file}: ${res.status}`);
  await pipeline(Readable.fromWeb(res.body as never), createWriteStream(dest));
  console.log(`download  ${file} (${(statSync(dest).size / 1e6).toFixed(1)} MB)`);
}
console.log(`\nWhisper ${size} is ready in ${out}`);
