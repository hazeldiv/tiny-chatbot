import { Tokenizer } from "@huggingface/tokenizers";
import {
  fetchModelManifest,
  loadModelAssets,
  type ModelLoadProgress,
} from "@/lib/model-assets";
import { requestWebGPUAdapter, WebGPUModel } from "@/lib/webgpu/model";

export type ChatRole = "user" | "assistant";

export type EngineStatus =
  | { phase: "starting" }
  | ({ phase: "downloading" } & ModelLoadProgress)
  | { phase: "preparing" }
  | { phase: "ready" }
  | { phase: "error"; message: string };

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
const INITIAL_STATUS: EngineStatus = { phase: "starting" };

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
let loadAttempt = 0;
let engineStatus: EngineStatus = INITIAL_STATUS;
const engineStatusListeners = new Set<() => void>();

function setEngineStatus(status: EngineStatus): void {
  engineStatus = status;
  for (const listener of engineStatusListeners) listener();
}

export function subscribeEngineStatus(listener: () => void): () => void {
  engineStatusListeners.add(listener);
  return () => {
    engineStatusListeners.delete(listener);
  };
}

export function getEngineStatusSnapshot(): EngineStatus {
  return engineStatus;
}

export function getEngineServerStatusSnapshot(): EngineStatus {
  return INITIAL_STATUS;
}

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

function createTokenizerAssets(data: Uint8Array<ArrayBuffer>): TokenizerAssets {
  try {
    const parsed: unknown = JSON.parse(new TextDecoder().decode(data));
    const tokenizer = new Tokenizer(parsed as object, {});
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
  } catch {
    throw new Error("Could not load the tokenizer.");
  }
}

function loadErrorMessage(error: unknown): string {
  if (
    error instanceof Error &&
    error.message.length > 0 &&
    error.message.length <= 120
  ) {
    return error.message;
  }
  return "Could not load the model.";
}

async function loadAssets(attempt: number): Promise<EngineAssets> {
  setEngineStatus({ phase: "starting" });
  const manifest = await fetchModelManifest();
  const adapter = await requestWebGPUAdapter();
  const loaded = await loadModelAssets(manifest, (progress) => {
    if (loadAttempt !== attempt) return;
    setEngineStatus({ phase: "downloading", ...progress });
  });

  if (loadAttempt !== attempt) {
    throw new Error("Model load was superseded.");
  }

  setEngineStatus({ phase: "preparing" });
  const tokenizerAssets = createTokenizerAssets(loaded.tokenizer);
  const model = await WebGPUModel.load(adapter, loaded.weights);

  if (loadAttempt === attempt) {
    setEngineStatus({ phase: "ready" });
  }
  return { ...tokenizerAssets, model };
}

function loadEngine(): Promise<EngineAssets> {
  if (!assetsPromise) {
    const attempt = ++loadAttempt;
    assetsPromise = loadAssets(attempt).catch((error: unknown) => {
      if (loadAttempt === attempt) {
        assetsPromise = null;
        console.error("[tiny] Model load failed:", error);
        setEngineStatus({ phase: "error", message: loadErrorMessage(error) });
      }
      throw error;
    });
  }
  return assetsPromise;
}

export function preloadEngine(): Promise<void> {
  return loadEngine().then(() => undefined);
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
  const assets = await loadEngine();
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
