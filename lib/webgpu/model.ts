import {
  ATTENTION_SHADER,
  COPY_V_SHADER,
  EMBED_SHADER,
  MATVEC_SHADER,
  MATVEC_T_SHADER,
  QK_NORM_ROPE_SHADER,
  RMSNORM_SHADER,
  SWIGLU_SHADER,
} from "@/lib/webgpu/shaders";

const LAYERS = 16;
const HIDDEN = 384;
const Q_HEADS = 6;
const KV_HEADS = 3;
const HEAD_DIM = 64;
const Q_WIDTH = Q_HEADS * HEAD_DIM;
const KV_WIDTH = KV_HEADS * HEAD_DIM;
const FFN = 1280;
const VOCAB = 24576;
const CONTEXT = 1024;

const LAYER_STRIDE = 1917824;
const LAYER_BYTES = LAYER_STRIDE * 4;
const EMB_OFFSET = 30685184;
const EMB_FLOATS = VOCAB * HIDDEN;
const EMB_BYTES = EMB_FLOATS * 4;
const TOTAL_BYTES = (EMB_OFFSET + EMB_FLOATS) * 4;

const WEIGHT_PARTS = [
  { url: "/models/model-000.bin", bytes: TOTAL_BYTES / 2 },
  { url: "/models/model-001.bin", bytes: TOTAL_BYTES / 2 },
] as const;

const WEIGHTS = {
  g1: 0,
  g2: 384,
  wq: 768,
  wk: 148224,
  wv: 221952,
  wo: 295680,
  gq: 443136,
  gk: 443200,
  wgate: 443264,
  wup: 934784,
  wdown: 1426304,
} as const;

function buildActivationLayout() {
  let cursor = 0;
  const slot = (size: number) => {
    const offset = cursor;
    cursor += size;
    return offset;
  };

  const layout = {
    x: slot(HIDDEN),
    n1: slot(HIDDEN),
    qRaw: slot(Q_WIDTH),
    q: slot(Q_WIDTH),
    kRaw: slot(KV_WIDTH),
    v: slot(KV_WIDTH),
    ctx: slot(Q_WIDTH),
    h: slot(HIDDEN),
    n2: slot(HIDDEN),
    gate: slot(FFN),
    up: slot(FFN),
    prod: slot(FFN),
    logits: slot(VOCAB),
  };

  return { ...layout, total: cursor };
}

const ACTS = buildActivationLayout();

const PARAMS = {
  embed: 0,
  logits: 1,
  wq: 2,
  wk: 3,
  wv: 4,
  wo: 5,
  gate: 6,
  up: 7,
  down: 8,
  norm1: 9,
  norm2: 10,
  swiglu: 11,
  qkBase: 12,
  cacheBase: 28,
} as const;

const PARAM_SLOTS = 44;
const PARAM_UNIT = 256;
const PARAM_BYTES = PARAM_SLOTS * PARAM_UNIT;

const KV_FLOATS = 2 * LAYERS * CONTEXT * KV_WIDTH;
const KV_BYTES = KV_FLOATS * 4;
const ACTS_BYTES = ACTS.total * 4;
const LOGITS_BYTES = VOCAB * 4;

const DISPATCH = {
  embed: 6,
  swiglu: 5,
  qk: 9,
  copyV: 3,
  attention: 6,
  logits: VOCAB / 8,
} as const;

export interface GenerateOptions {
  maxNewTokens: number;
  stopTokenId: number;
  temperature: number;
  topK: number;
  topP: number;
  seed: number;
  repetitionPenalty: number;
  noRepeatNgram: number;
  signal?: AbortSignal;
}

interface Buffers {
  weights: GPUBuffer;
  acts: GPUBuffer;
  kv: GPUBuffer;
  params: GPUBuffer;
  state: GPUBuffer;
  readback: GPUBuffer;
}

interface BindGroups {
  weightedLayer: GPUBindGroup;
  weightedEmb: GPUBindGroup;
  qk: GPUBindGroup;
  cache: GPUBindGroup;
}

interface Pipelines {
  embed: GPUComputePipeline;
  matvec: GPUComputePipeline;
  matvecT: GPUComputePipeline;
  rmsnorm: GPUComputePipeline;
  swiglu: GPUComputePipeline;
  qk: GPUComputePipeline;
  copyV: GPUComputePipeline;
  attention: GPUComputePipeline;
}

interface Layouts {
  weighted: GPUBindGroupLayout;
  qk: GPUBindGroupLayout;
  cache: GPUBindGroupLayout;
}

function abortError(): DOMException {
  return new DOMException("Generation stopped.", "AbortError");
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) throw abortError();
}

function createRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function writeParam(
  queue: GPUQueue,
  buffer: GPUBuffer,
  slot: number,
  values: number[],
): void {
  queue.writeBuffer(buffer, slot * PARAM_UNIT, new Uint32Array(values));
}

function createLayouts(device: GPUDevice): Layouts {
  const compute = GPUShaderStage.COMPUTE;

  const weighted = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: compute,
        buffer: { type: "read-only-storage", hasDynamicOffset: true },
      },
      { binding: 1, visibility: compute, buffer: { type: "storage" } },
      {
        binding: 2,
        visibility: compute,
        buffer: { type: "uniform", hasDynamicOffset: true },
      },
    ],
  });

  const qk = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: compute,
        buffer: { type: "read-only-storage", hasDynamicOffset: true },
      },
      { binding: 1, visibility: compute, buffer: { type: "storage" } },
      { binding: 2, visibility: compute, buffer: { type: "storage" } },
      { binding: 3, visibility: compute, buffer: { type: "uniform" } },
      {
        binding: 4,
        visibility: compute,
        buffer: { type: "uniform", hasDynamicOffset: true },
      },
    ],
  });

  const cache = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: compute, buffer: { type: "storage" } },
      { binding: 1, visibility: compute, buffer: { type: "storage" } },
      { binding: 2, visibility: compute, buffer: { type: "uniform" } },
      {
        binding: 3,
        visibility: compute,
        buffer: { type: "uniform", hasDynamicOffset: true },
      },
    ],
  });

  return { weighted, qk, cache };
}

async function createPipeline(
  device: GPUDevice,
  layout: GPUBindGroupLayout,
  code: string,
): Promise<GPUComputePipeline> {
  const shaderModule = device.createShaderModule({ code });
  const pipelineLayout = device.createPipelineLayout({
    bindGroupLayouts: [layout],
  });
  return device.createComputePipelineAsync({
    layout: pipelineLayout,
    compute: { module: shaderModule, entryPoint: "main" },
  });
}

async function createPipelines(
  device: GPUDevice,
  layouts: Layouts,
): Promise<Pipelines> {
  const [embed, matvec, matvecT, rmsnorm, swiglu, qk, copyV, attention] =
    await Promise.all([
      createPipeline(device, layouts.weighted, EMBED_SHADER),
      createPipeline(device, layouts.weighted, MATVEC_SHADER),
      createPipeline(device, layouts.weighted, MATVEC_T_SHADER),
      createPipeline(device, layouts.weighted, RMSNORM_SHADER),
      createPipeline(device, layouts.weighted, SWIGLU_SHADER),
      createPipeline(device, layouts.qk, QK_NORM_ROPE_SHADER),
      createPipeline(device, layouts.cache, COPY_V_SHADER),
      createPipeline(device, layouts.cache, ATTENTION_SHADER),
    ]);

  return { embed, matvec, matvecT, rmsnorm, swiglu, qk, copyV, attention };
}

function createBuffers(device: GPUDevice, weights: GPUBuffer): Buffers {
  return {
    weights,
    acts: device.createBuffer({
      size: ACTS_BYTES,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    }),
    kv: device.createBuffer({
      size: KV_BYTES,
      usage: GPUBufferUsage.STORAGE,
    }),
    params: device.createBuffer({
      size: PARAM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }),
    state: device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }),
    readback: device.createBuffer({
      size: LOGITS_BYTES,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    }),
  };
}

function writeStaticParams(queue: GPUQueue, buffer: GPUBuffer): void {
  writeParam(queue, buffer, PARAMS.logits, [
    HIDDEN,
    VOCAB,
    0,
    ACTS.x,
    ACTS.logits,
  ]);
  writeParam(queue, buffer, PARAMS.wq, [
    HIDDEN,
    Q_WIDTH,
    WEIGHTS.wq,
    ACTS.n1,
    ACTS.qRaw,
    0,
    0,
  ]);
  writeParam(queue, buffer, PARAMS.wk, [
    HIDDEN,
    KV_WIDTH,
    WEIGHTS.wk,
    ACTS.n1,
    ACTS.kRaw,
    0,
    0,
  ]);
  writeParam(queue, buffer, PARAMS.wv, [
    HIDDEN,
    KV_WIDTH,
    WEIGHTS.wv,
    ACTS.n1,
    ACTS.v,
    0,
    0,
  ]);
  writeParam(queue, buffer, PARAMS.wo, [
    Q_WIDTH,
    HIDDEN,
    WEIGHTS.wo,
    ACTS.ctx,
    ACTS.h,
    ACTS.x,
    1,
  ]);
  writeParam(queue, buffer, PARAMS.gate, [
    HIDDEN,
    FFN,
    WEIGHTS.wgate,
    ACTS.n2,
    ACTS.gate,
    0,
    0,
  ]);
  writeParam(queue, buffer, PARAMS.up, [
    HIDDEN,
    FFN,
    WEIGHTS.wup,
    ACTS.n2,
    ACTS.up,
    0,
    0,
  ]);
  writeParam(queue, buffer, PARAMS.down, [
    FFN,
    HIDDEN,
    WEIGHTS.wdown,
    ACTS.prod,
    ACTS.x,
    ACTS.h,
    1,
  ]);
  writeParam(queue, buffer, PARAMS.norm1, [ACTS.x, ACTS.n1, WEIGHTS.g1]);
  writeParam(queue, buffer, PARAMS.norm2, [ACTS.h, ACTS.n2, WEIGHTS.g2]);
  writeParam(queue, buffer, PARAMS.swiglu, [ACTS.gate, ACTS.up, ACTS.prod]);

  for (let layer = 0; layer < LAYERS; layer += 1) {
    writeParam(queue, buffer, PARAMS.qkBase + layer, [
      layer,
      ACTS.qRaw,
      ACTS.q,
      ACTS.kRaw,
      WEIGHTS.gq,
      WEIGHTS.gk,
    ]);
    writeParam(queue, buffer, PARAMS.cacheBase + layer, [
      layer,
      ACTS.q,
      ACTS.ctx,
      ACTS.v,
    ]);
  }
}

function createBindGroups(
  device: GPUDevice,
  layouts: Layouts,
  buffers: Buffers,
): BindGroups {
  const weightedEntries = (weightBytes: number): GPUBindGroupEntry[] => [
    {
      binding: 0,
      resource: { buffer: buffers.weights, size: weightBytes },
    },
    { binding: 1, resource: { buffer: buffers.acts } },
    {
      binding: 2,
      resource: { buffer: buffers.params, size: PARAM_UNIT },
    },
  ];

  const weightedLayer = device.createBindGroup({
    layout: layouts.weighted,
    entries: weightedEntries(LAYER_BYTES),
  });

  const weightedEmb = device.createBindGroup({
    layout: layouts.weighted,
    entries: weightedEntries(EMB_BYTES),
  });

  const qk = device.createBindGroup({
    layout: layouts.qk,
    entries: [
      {
        binding: 0,
        resource: { buffer: buffers.weights, size: LAYER_BYTES },
      },
      { binding: 1, resource: { buffer: buffers.acts } },
      { binding: 2, resource: { buffer: buffers.kv } },
      { binding: 3, resource: { buffer: buffers.state } },
      {
        binding: 4,
        resource: { buffer: buffers.params, size: PARAM_UNIT },
      },
    ],
  });

  const cache = device.createBindGroup({
    layout: layouts.cache,
    entries: [
      { binding: 0, resource: { buffer: buffers.acts } },
      { binding: 1, resource: { buffer: buffers.kv } },
      { binding: 2, resource: { buffer: buffers.state } },
      {
        binding: 3,
        resource: { buffer: buffers.params, size: PARAM_UNIT },
      },
    ],
  });

  return { weightedLayer, weightedEmb, qk, cache };
}

async function downloadWeights(
  device: GPUDevice,
  parts: readonly { url: string; bytes: number }[],
): Promise<GPUBuffer> {
  const buffer = device.createBuffer({
    size: TOTAL_BYTES,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });

  let offset = 0;

  try {
    for (const part of parts) {
      let response: Response;
      try {
        response = await fetch(part.url);
      } catch {
        throw new Error("Could not load the model weights.");
      }

      if (!response.ok) {
        throw new Error("Could not load the model weights.");
      }

      const bytes = new Uint8Array(await response.arrayBuffer());
      if (bytes.byteLength !== part.bytes || offset + part.bytes > TOTAL_BYTES) {
        throw new Error("Model weights have an unexpected size.");
      }

      device.queue.writeBuffer(buffer, offset, bytes);
      offset += part.bytes;
    }

    if (offset !== TOTAL_BYTES) {
      throw new Error("Model weights have an unexpected size.");
    }

    return buffer;
  } catch (error) {
    buffer.destroy();
    throw error;
  }
}

function applyDecodeGuard(
  logits: Float32Array,
  history: number[],
  seen: Uint8Array,
  repetitionPenalty: number,
  noRepeatNgram: number,
): void {
  if (repetitionPenalty > 1 && history.length > 0) {
    seen.fill(0);
    for (const id of history) {
      seen[id] = 1;
    }
    for (let id = 0; id < VOCAB; id += 1) {
      if (!seen[id]) continue;
      const value = logits[id];
      logits[id] = value > 0 ? value / repetitionPenalty : value * repetitionPenalty;
    }
  }

  if (noRepeatNgram > 1 && history.length >= noRepeatNgram) {
    seen.fill(0);
    const tailLength = noRepeatNgram - 1;
    const tailStart = history.length - tailLength;
    let banned = false;

    for (let start = 0; start <= history.length - noRepeatNgram; start += 1) {
      let match = true;
      for (let offset = 0; offset < tailLength; offset += 1) {
        if (history[start + offset] !== history[tailStart + offset]) {
          match = false;
          break;
        }
      }
      if (match) {
        seen[history[start + tailLength]] = 1;
        banned = true;
      }
    }

    if (banned) {
      for (let id = 0; id < VOCAB; id += 1) {
        if (seen[id]) logits[id] = -1e30;
      }
    }
  }
}

function sampleToken(
  logits: Float32Array,
  expScratch: Float64Array,
  temperature: number,
  topK: number,
  topP: number,
  random: () => number,
): number {
  if (temperature <= 0) {
    let best = 0;
    for (let i = 1; i < VOCAB; i += 1) {
      if (logits[i] > logits[best]) best = i;
    }
    return best;
  }

  let maxLogit = -Infinity;
  for (let i = 0; i < VOCAB; i += 1) {
    if (logits[i] > maxLogit) maxLogit = logits[i];
  }

  let sum = 0;
  for (let i = 0; i < VOCAB; i += 1) {
    const value = Math.exp((logits[i] - maxLogit) / temperature);
    expScratch[i] = value;
    sum += value;
  }
  if (!(sum > 0)) return 0;

  const limit = topK > 0 && topK < VOCAB ? topK : VOCAB;
  const topIds: number[] = [];

  for (let i = 0; i < VOCAB; i += 1) {
    const weight = expScratch[i];
    if (topIds.length === limit) {
      const lastWeight = expScratch[topIds[topIds.length - 1]];
      if (weight < lastWeight || (weight === lastWeight && i > topIds[topIds.length - 1])) {
        continue;
      }
    }

    let low = 0;
    let high = topIds.length;
    while (low < high) {
      const mid = (low + high) >> 1;
      const other = topIds[mid];
      const otherWeight = expScratch[other];
      if (otherWeight > weight || (otherWeight === weight && other < i)) {
        low = mid + 1;
      } else {
        high = mid;
      }
    }

    topIds.splice(low, 0, i);
    if (topIds.length > limit) topIds.pop();
  }

  let keep = topIds.length;
  if (topP > 0 && topP < 1) {
    let acc = 0;
    let count = 0;
    for (let i = 0; i < topIds.length; i += 1) {
      acc += expScratch[topIds[i]] / sum;
      count = i + 1;
      if (acc >= topP) break;
    }
    keep = count;
  }

  let total = 0;
  for (let i = 0; i < keep; i += 1) {
    total += expScratch[topIds[i]];
  }
  if (!(total > 0)) return topIds[0];

  const threshold = random() * total;
  let acc = 0;
  for (let i = 0; i < keep; i += 1) {
    acc += expScratch[topIds[i]];
    if (threshold <= acc) return topIds[i];
  }
  return topIds[keep - 1];
}

export class WebGPUModel {
  private readonly device: GPUDevice;
  private readonly buffers: Buffers;
  private readonly bindGroups: BindGroups;
  private readonly pipelines: Pipelines;
  private readonly logits = new Float32Array(VOCAB);
  private readonly expScratch = new Float64Array(VOCAB);
  private readonly guardScratch = new Uint8Array(VOCAB);

  private constructor(
    device: GPUDevice,
    buffers: Buffers,
    bindGroups: BindGroups,
    pipelines: Pipelines,
  ) {
    this.device = device;
    this.buffers = buffers;
    this.bindGroups = bindGroups;
    this.pipelines = pipelines;
  }

  static async load(
    parts: readonly { url: string; bytes: number }[] = WEIGHT_PARTS,
  ): Promise<WebGPUModel> {
    if (typeof navigator === "undefined" || !navigator.gpu) {
      throw new Error("WebGPU is not available in this browser.");
    }

    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      throw new Error("No WebGPU adapter was found.");
    }
    if (adapter.limits.maxBufferSize < TOTAL_BYTES) {
      throw new Error("This GPU cannot hold the model weights.");
    }

    const device = await adapter.requestDevice();
    const weights = await downloadWeights(device, parts);
    const buffers = createBuffers(device, weights);
    const layouts = createLayouts(device);

    try {
      const pipelines = await createPipelines(device, layouts);
      writeStaticParams(device.queue, buffers.params);
      const bindGroups = createBindGroups(device, layouts, buffers);
      return new WebGPUModel(device, buffers, bindGroups, pipelines);
    } catch (error) {
      console.error("[tiny] WebGPU initialization failed:", error);
      buffers.weights.destroy();
      buffers.acts.destroy();
      buffers.kv.destroy();
      buffers.params.destroy();
      buffers.state.destroy();
      buffers.readback.destroy();
      device.destroy();
      throw new Error("Could not initialize the WebGPU engine.");
    }
  }

  async *generate(
    promptIds: number[],
    options: GenerateOptions,
  ): AsyncGenerator<number, void, void> {
    const { signal, stopTokenId, temperature, topK, topP, seed } = options;
    const { repetitionPenalty, noRepeatNgram } = options;
    if (promptIds.length === 0 || promptIds.length >= CONTEXT) {
      throw new Error("Prompt does not fit the model context.");
    }

    const maxNewTokens = Math.min(options.maxNewTokens, CONTEXT - promptIds.length);
    if (maxNewTokens <= 0) return;

    const random = createRandom(seed);
    const history = [...promptIds];
    let pos = 0;
    let logits: Float32Array | null = null;

    for (let i = 0; i < promptIds.length; i += 1) {
      throwIfAborted(signal);
      logits = await this.step(promptIds[i], pos, i === promptIds.length - 1);
      pos += 1;
    }

    for (let generated = 0; generated < maxNewTokens; generated += 1) {
      throwIfAborted(signal);
      if (!logits) return;

      applyDecodeGuard(
        logits,
        history,
        this.guardScratch,
        repetitionPenalty,
        noRepeatNgram,
      );

      const token = sampleToken(
        logits,
        this.expScratch,
        temperature,
        topK,
        topP,
        random,
      );

      if (token === stopTokenId) return;

      history.push(token);
      yield token;

      if (generated + 1 >= maxNewTokens || pos >= CONTEXT) return;

      throwIfAborted(signal);
      logits = await this.step(token, pos, true);
      pos += 1;
    }
  }

  private async step(
    token: number,
    pos: number,
    needLogits: boolean,
  ): Promise<Float32Array | null> {
    const { device, buffers, bindGroups, pipelines } = this;

    device.queue.writeBuffer(
      buffers.params,
      PARAMS.embed * PARAM_UNIT,
      new Uint32Array([token, ACTS.x, 0]),
    );
    device.queue.writeBuffer(
      buffers.state,
      0,
      new Uint32Array([pos, 0, 0, 0]),
    );

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();

    const dispatch = (
      pipeline: GPUComputePipeline,
      group: GPUBindGroup,
      offsets: number[],
      count: number,
    ) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group, offsets);
      pass.dispatchWorkgroups(count);
    };

    dispatch(
      pipelines.embed,
      bindGroups.weightedEmb,
      [EMB_OFFSET * 4, PARAMS.embed * PARAM_UNIT],
      DISPATCH.embed,
    );

    for (let layer = 0; layer < LAYERS; layer += 1) {
      const weightOffset = layer * LAYER_BYTES;
      const qkOffset = (PARAMS.qkBase + layer) * PARAM_UNIT;
      const cacheOffset = (PARAMS.cacheBase + layer) * PARAM_UNIT;

      const weighted = (
        pipeline: GPUComputePipeline,
        slot: number,
        count: number,
      ) => {
        dispatch(
          pipeline,
          bindGroups.weightedLayer,
          [weightOffset, slot * PARAM_UNIT],
          count,
        );
      };

      weighted(pipelines.rmsnorm, PARAMS.norm1, 1);
      weighted(pipelines.matvec, PARAMS.wq, Q_WIDTH / 32);
      weighted(pipelines.matvec, PARAMS.wk, KV_WIDTH / 32);
      weighted(pipelines.matvec, PARAMS.wv, KV_WIDTH / 32);
      dispatch(pipelines.qk, bindGroups.qk, [weightOffset, qkOffset], DISPATCH.qk);
      dispatch(pipelines.copyV, bindGroups.cache, [cacheOffset], DISPATCH.copyV);
      dispatch(
        pipelines.attention,
        bindGroups.cache,
        [cacheOffset],
        DISPATCH.attention,
      );
      weighted(pipelines.matvec, PARAMS.wo, HIDDEN / 32);
      weighted(pipelines.rmsnorm, PARAMS.norm2, 1);
      weighted(pipelines.matvec, PARAMS.gate, FFN / 32);
      weighted(pipelines.matvec, PARAMS.up, FFN / 32);
      weighted(pipelines.swiglu, PARAMS.swiglu, DISPATCH.swiglu);
      weighted(pipelines.matvec, PARAMS.down, HIDDEN / 32);
    }

    let copiedLogits = false;
    if (needLogits) {
      dispatch(
        pipelines.matvecT,
        bindGroups.weightedEmb,
        [EMB_OFFSET * 4, PARAMS.logits * PARAM_UNIT],
        DISPATCH.logits,
      );
      copiedLogits = true;
    }

    pass.end();

    if (copiedLogits) {
      encoder.copyBufferToBuffer(
        buffers.acts,
        ACTS.logits * 4,
        buffers.readback,
        0,
        LOGITS_BYTES,
      );
    }

    device.queue.submit([encoder.finish()]);

    if (!needLogits) return null;

    await buffers.readback.mapAsync(GPUMapMode.READ);
    const mapped = buffers.readback.getMappedRange();
    this.logits.set(new Float32Array(mapped));
    buffers.readback.unmap();
    return this.logits;
  }
}
