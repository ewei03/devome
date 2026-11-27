// Talks to a small open AI model running on this computer through Ollama (https://ollama.com).
// Nothing leaves the machine and there's no API key or cost.

import { z } from "zod";

const OLLAMA_URL = process.env.OLLAMA_URL ?? "http://localhost:11434";
export const LOCAL_MODEL = process.env.DEVOME_LLM ?? "qwen3.5:4b";

export class LocalModelUnavailable extends Error {}

/**
 * Asks the local model for JSON matching `schema`. Ollama constrains the output to the schema,
 * and zod checks it again before it's used.
 */
export async function askLocalModel<T extends z.ZodType>(
  schema: T,
  system: string,
  user: string,
  options: { temperature?: number; maxTokens?: number } = {},
): Promise<z.infer<T>> {
  let res: Response;
  try {
    res = await fetch(`${OLLAMA_URL}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: AbortSignal.timeout(180_000),
      body: JSON.stringify({
        model: LOCAL_MODEL,
        stream: false,
        think: false, // answer directly; thinking makes small models much slower here
        keep_alive: "10m", // stay loaded between devotionals, then free the GPU for other things
        format: z.toJSONSchema(schema),
        options: { temperature: options.temperature ?? 0.7, num_predict: options.maxTokens ?? 1500, num_ctx: 4096 }, // prompts use ~1,500 tokens; a smaller context leaves more GPU memory free
        messages: [
          { role: "system", content: system },
          { role: "user", content: user },
        ],
      }),
    });
  } catch (error) {
    throw new LocalModelUnavailable(
      `Couldn't reach Ollama at ${OLLAMA_URL}. Is it running? (${error instanceof Error ? error.message : error})`,
    );
  }
  if (res.status === 404) {
    throw new LocalModelUnavailable(`The model "${LOCAL_MODEL}" isn't downloaded. Run: ollama pull ${LOCAL_MODEL}`);
  }
  if (!res.ok) throw new Error(`Ollama returned ${res.status}: ${await res.text()}`);

  const data = (await res.json()) as { message?: { content?: string } };
  const raw = data.message?.content ?? "";
  try {
    return schema.parse(JSON.parse(raw));
  } catch {
    throw new Error(`The local model's answer wasn't in the expected format: ${raw.slice(0, 200)}`);
  }
}
