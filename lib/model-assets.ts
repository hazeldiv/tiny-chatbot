const MANIFEST_URL = "/models/manifest.json";
const CACHE_PREFIX = "tiny-llm.model.";
const PROGRESS_INTERVAL_MS = 100;

export interface ModelAsset {
  url: string;
  bytes: number;
  sha256: string;
}

export interface ModelManifest {
  version: string;
  tokenizer: ModelAsset;
  weights: {
    bytes: number;
    sha256: string;
    parts: ModelAsset[];
  };
}

export interface ModelLoadProgress {
  loadedBytes: number;
  totalBytes: number;
  bytesPerSecond: number;
  source: "cache" | "network" | null;
}

export interface LoadedModelAssets {
  tokenizer: Uint8Array<ArrayBuffer>;
  weights: Uint8Array<ArrayBuffer>[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isSha256(value: unknown): value is string {
  return typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
}

function isAsset(value: unknown): value is ModelAsset {
  return (
    isRecord(value) &&
    typeof value.url === "string" &&
    typeof value.bytes === "number" &&
    Number.isInteger(value.bytes) &&
    value.bytes > 0 &&
    isSha256(value.sha256)
  );
}

function parseManifest(value: unknown): ModelManifest {
  if (
    !isRecord(value) ||
    !isSha256(value.version) ||
    !isAsset(value.tokenizer) ||
    !isRecord(value.weights)
  ) {
    throw new Error("Could not load the model manifest.");
  }

  const { weights } = value;
  if (
    typeof weights.bytes !== "number" ||
    !isSha256(weights.sha256) ||
    !Array.isArray(weights.parts) ||
    weights.parts.length === 0 ||
    !weights.parts.every(isAsset)
  ) {
    throw new Error("Could not load the model manifest.");
  }

  const partsBytes = weights.parts.reduce((total, part) => total + part.bytes, 0);
  if (partsBytes !== weights.bytes) {
    throw new Error("Could not load the model manifest.");
  }

  return value as unknown as ModelManifest;
}

export async function fetchModelManifest(): Promise<ModelManifest> {
  let response: Response;
  try {
    response = await fetch(MANIFEST_URL, { cache: "no-store" });
  } catch {
    throw new Error("Could not load the model manifest.");
  }
  if (!response.ok) {
    throw new Error("Could not load the model manifest.");
  }

  let data: unknown;
  try {
    data = await response.json();
  } catch {
    throw new Error("Could not load the model manifest.");
  }
  return parseManifest(data);
}

function assetKey(asset: ModelAsset): string {
  const separator = asset.url.includes("?") ? "&" : "?";
  return `${asset.url}${separator}v=${asset.sha256}`;
}

function cacheName(version: string): string {
  return `${CACHE_PREFIX}${version}`;
}

async function digestHex(data: BufferSource): Promise<string> {
  try {
    const digest = await crypto.subtle.digest("SHA-256", data);
    return Array.from(new Uint8Array(digest), (byte) =>
      byte.toString(16).padStart(2, "0"),
    ).join("");
  } catch {
    throw new Error("Could not verify the model files.");
  }
}

async function isValidAsset(
  asset: ModelAsset,
  data: Uint8Array<ArrayBuffer>,
): Promise<boolean> {
  return (
    data.byteLength === asset.bytes && (await digestHex(data)) === asset.sha256
  );
}

function createProgressTracker(
  totalBytes: number,
  onProgress: (progress: ModelLoadProgress) => void,
) {
  const startedAt = performance.now();
  let loadedBytes = 0;
  let cachedBytes = 0;
  let networkBytes = 0;
  let lastEmit = 0;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let finished = false;

  const emit = () => {
    const now = performance.now();
    lastEmit = now;
    const elapsedSeconds = Math.max((now - startedAt) / 1000, 0.001);
    onProgress({
      loadedBytes,
      totalBytes,
      bytesPerSecond: Math.round(networkBytes / elapsedSeconds),
      source:
        networkBytes > 0 ? "network" : cachedBytes > 0 ? "cache" : null,
    });
  };

  const schedule = () => {
    const elapsed = performance.now() - lastEmit;
    if (elapsed >= PROGRESS_INTERVAL_MS) {
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      emit();
      return;
    }
    if (timer !== null) return;
    timer = setTimeout(() => {
      timer = null;
      emit();
    }, PROGRESS_INTERVAL_MS - elapsed);
  };

  return {
    add(bytes: number, fromCache: boolean) {
      if (finished) return;
      loadedBytes += bytes;
      if (fromCache) {
        cachedBytes += bytes;
      } else {
        networkBytes += bytes;
      }
      schedule();
    },
    finish() {
      if (finished) return;
      finished = true;
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      emit();
    },
  };
}

async function requestPersistentStorage(): Promise<void> {
  try {
    await navigator.storage?.persist?.();
  } catch {
    return;
  }
}

async function openAssetCache(version: string): Promise<Cache | null> {
  if (typeof caches === "undefined") return null;
  try {
    return await caches.open(cacheName(version));
  } catch {
    return null;
  }
}

async function pruneOldCaches(version: string): Promise<void> {
  if (typeof caches === "undefined") return;
  const activeName = cacheName(version);
  try {
    const names = await caches.keys();
    await Promise.all(
      names
        .filter((name) => name.startsWith(CACHE_PREFIX) && name !== activeName)
        .map((name) => caches.delete(name)),
    );
  } catch {
    return;
  }
}

async function storeAsset(
  cache: Cache | null,
  key: string,
  data: Uint8Array<ArrayBuffer>,
): Promise<void> {
  if (!cache) return;
  try {
    await cache.put(
      key,
      new Response(data, {
        headers: {
          "Content-Type": "application/octet-stream",
          "Content-Length": String(data.byteLength),
        },
      }),
    );
  } catch (error) {
    console.warn("[tiny] Could not save model files:", error);
  }
}

async function downloadAsset(
  asset: ModelAsset,
  key: string,
  signal: AbortSignal,
  onChunk: (bytes: number) => void,
): Promise<Uint8Array<ArrayBuffer>> {
  let response: Response;
  try {
    response = await fetch(key, { signal });
  } catch {
    throw new Error("Could not download the model files.");
  }

  if (!response.ok) {
    throw new Error("Could not download the model files.");
  }

  const reader = response.body?.getReader();
  if (!reader) {
    let data: ArrayBuffer;
    try {
      data = await response.arrayBuffer();
    } catch {
      throw new Error("Could not download the model files.");
    }
    onChunk(data.byteLength);
    if (data.byteLength !== asset.bytes) {
      throw new Error("The downloaded model has an unexpected size.");
    }
    return new Uint8Array(data);
  }

  const chunks: Uint8Array[] = [];
  let received = 0;

  for (;;) {
    let chunk: ReadableStreamReadResult<Uint8Array>;
    try {
      chunk = await reader.read();
    } catch {
      throw new Error("Could not download the model files.");
    }
    if (chunk.done) break;
    chunks.push(chunk.value);
    received += chunk.value.byteLength;
    onChunk(chunk.value.byteLength);
    if (received > asset.bytes) {
      await reader.cancel().catch(() => undefined);
      throw new Error("The downloaded model has an unexpected size.");
    }
  }

  if (received !== asset.bytes) {
    throw new Error("The downloaded model has an unexpected size.");
  }

  const data = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    data.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return data;
}

async function loadAsset(
  asset: ModelAsset,
  cache: Cache | null,
  progress: ReturnType<typeof createProgressTracker>,
  signal: AbortSignal,
): Promise<Uint8Array<ArrayBuffer>> {
  const key = assetKey(asset);

  if (cache) {
    try {
      const cached = await cache.match(key);
      if (cached) {
        const data = new Uint8Array(await cached.arrayBuffer());
        if (await isValidAsset(asset, data)) {
          progress.add(asset.bytes, true);
          return data;
        }
        await cache.delete(key);
      }
    } catch {
      await cache.delete(key).catch(() => undefined);
    }
  }

  const data = await downloadAsset(asset, key, signal, (bytes) => {
    progress.add(bytes, false);
  });
  if (!(await isValidAsset(asset, data))) {
    throw new Error("The downloaded model failed verification.");
  }
  await storeAsset(cache, key, data);
  return data;
}

export async function loadModelAssets(
  manifest: ModelManifest,
  onProgress: (progress: ModelLoadProgress) => void,
): Promise<LoadedModelAssets> {
  void requestPersistentStorage();

  const totalBytes = manifest.tokenizer.bytes + manifest.weights.bytes;
  const progress = createProgressTracker(totalBytes, onProgress);
  const cache = await openAssetCache(manifest.version);
  const controller = new AbortController();

  try {
    const [tokenizer, weights] = await Promise.all([
      loadAsset(manifest.tokenizer, cache, progress, controller.signal),
      Promise.all(
        manifest.weights.parts.map((part) =>
          loadAsset(part, cache, progress, controller.signal),
        ),
      ),
    ]);

    await pruneOldCaches(manifest.version);
    return { tokenizer, weights };
  } catch (error) {
    controller.abort();
    throw error;
  } finally {
    progress.finish();
  }
}
