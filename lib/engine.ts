import { Tokenizer } from "@huggingface/tokenizers";
import { WebGPUModel } from "@/lib/webgpu/model";

export type ChatRole = "user" | "assistant";

export type MessageStatus = "pending" | "streaming" | "complete" | "stopped";

export interface ChatMessage {
  id: string;
  role: ChatRole;
  content: string;
  status: MessageStatus;
}

export interface StreamReplyOptions {
  signal?: AbortSignal;
  seed?: number;
  temperature?: number;
  maxNewTokens?: number;
  repetitionPenalty?: number;
  noRepeatNgram?: number;
}

const CONTEXT = 1024;
const MAX_NEW_TOKENS = 96;
const TEMPERATURE = 0.4;
const TOP_K = 40;
const TOP_P = 0.9;
const REPETITION_PENALTY = 1.2;
const NO_REPEAT_NGRAM = 4;
const IM_START_ID = 2;
const IM_END_ID = 3;
const TOKENIZER_URL = "/models/tokenizer.json";

interface TokenizerAssets {
  tokenizer: Tokenizer;
  roleIds: { user: number[]; assistant: number[] };
  newlineId: number;
}

interface EngineAssets extends TokenizerAssets {
  model: WebGPUModel;
}

interface FittedPrompt {
  promptIds: number[];
  maxNewTokens: number;
}

let assetsPromise: Promise<EngineAssets> | null = null;

function createAbortError(): DOMException {
  return new DOMException("Generation stopped.", "AbortError");
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) throw createAbortError();
}

export function isAbortError(error: unknown): boolean {
  if (error instanceof DOMException && error.name === "AbortError") {
    return true;
  }
  return (
    typeof error === "object" &&
    error !== null &&
    "name" in error &&
    (error as { name?: unknown }).name === "AbortError"
  );
}

async function loadTokenizer(): Promise<TokenizerAssets> {
  const response = await fetch(TOKENIZER_URL);
  if (!response.ok) {
    throw new Error("Could not load the tokenizer.");
  }

  const data: unknown = await response.json();
  const tokenizer = new Tokenizer(data as object, {});
  const roleIds = {
    user: tokenizer.encode("user\n", { add_special_tokens: false }).ids,
    assistant: tokenizer.encode("assistant\n", { add_special_tokens: false }).ids,
  };
  const newlineIds = tokenizer.encode("\n", { add_special_tokens: false }).ids;

  if (
    newlineIds.length !== 1 ||
    tokenizer.token_to_id("<|im_start|>") !== IM_START_ID ||
    tokenizer.token_to_id("<|im_end|>") !== IM_END_ID
  ) {
    throw new Error("Could not load the tokenizer.");
  }

  return { tokenizer, roleIds, newlineId: newlineIds[0] };
}

function loadAssets(): Promise<EngineAssets> {
  if (!assetsPromise) {
    assetsPromise = Promise.all([loadTokenizer(), WebGPUModel.load()])
      .then(([tokenizerAssets, model]) => ({ ...tokenizerAssets, model }))
      .catch((error: unknown) => {
        assetsPromise = null;
        throw error;
      });
  }
  return assetsPromise;
}

export function preloadEngine(): Promise<void> {
  return loadAssets().then(() => undefined);
}

function buildPromptIds(
  assets: TokenizerAssets,
  messages: Array<{ role: ChatRole; content: string }>,
): number[] {
  const ids: number[] = [];

  for (const message of messages) {
    const content = assets.tokenizer.encode(message.content, {
      add_special_tokens: false,
    }).ids;
    ids.push(
      IM_START_ID,
      ...assets.roleIds[message.role],
      ...content,
      IM_END_ID,
      assets.newlineId,
    );
  }

  ids.push(IM_START_ID, ...assets.roleIds.assistant);
  return ids;
}

function fitPrompt(
  assets: TokenizerAssets,
  messages: ChatMessage[],
): FittedPrompt {
  const turns = messages.map(({ role, content }) => ({ role, content }));

  for (;;) {
    const promptIds = buildPromptIds(assets, turns);
    if (promptIds.length < CONTEXT) {
      return {
        promptIds,
        maxNewTokens: Math.min(MAX_NEW_TOKENS, CONTEXT - promptIds.length),
      };
    }

    if (turns.length <= 1) {
      throw new Error("That message is too long for this model.");
    }

    turns.shift();
    if (turns.length > 0 && turns[0].role === "assistant") {
      turns.shift();
    }
  }
}

function randomSeed(): number {
  if (typeof crypto !== "undefined" && "getRandomValues" in crypto) {
    return crypto.getRandomValues(new Uint32Array(1))[0];
  }
  return Math.floor(Math.random() * 0xffffffff) >>> 0;
}

function commonPrefixLength(a: string, b: string): number {
  const limit = Math.min(a.length, b.length);
  let index = 0;
  while (index < limit && a.charCodeAt(index) === b.charCodeAt(index)) {
    index += 1;
  }
  return index;
}

export async function* streamReply(
  messages: ChatMessage[],
  options: StreamReplyOptions = {},
): AsyncGenerator<string, void, void> {
  const assets = await loadAssets();
  throwIfAborted(options.signal);

  const { promptIds, maxNewTokens } = fitPrompt(assets, messages);
  const limit = Math.min(options.maxNewTokens ?? maxNewTokens, maxNewTokens);
  const generated: number[] = [];
  let text = "";

  for await (const tokenId of assets.model.generate(promptIds, {
    maxNewTokens: limit,
    stopTokenId: IM_END_ID,
    temperature: options.temperature ?? TEMPERATURE,
    topK: TOP_K,
    topP: TOP_P,
    seed: options.seed ?? randomSeed(),
    repetitionPenalty: options.repetitionPenalty ?? REPETITION_PENALTY,
    noRepeatNgram: options.noRepeatNgram ?? NO_REPEAT_NGRAM,
    signal: options.signal,
  })) {
    generated.push(tokenId);
    const next = assets.tokenizer.decode(generated, {
      skip_special_tokens: true,
    });
    const prefix = commonPrefixLength(text, next);
    if (next.length > prefix) {
      yield next.slice(prefix);
    }
    text = next;
  }
}
