export const EMBED_SHADER = `
struct Params {
  token: u32,
  xOff: u32,
  wOff: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read_write> acts: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < 384u) {
    acts[params.xOff + i] = weights[params.wOff + params.token * 384u + i];
  }
}
`;

export const MATVEC_SHADER = `
struct Params {
  inDim: u32,
  outDim: u32,
  wOff: u32,
  xOff: u32,
  yOff: u32,
  resOff: u32,
  hasRes: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read_write> acts: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> partials: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  let lane = tid % 32u;
  let warp = tid / 32u;
  let n = wg.x * 32u + lane;
  var sum = 0.0;

  if (n < params.outDim) {
    var k = warp;
    loop {
      if (k >= params.inDim) {
        break;
      }
      sum = sum + acts[params.xOff + k] * weights[params.wOff + k * params.outDim + n];
      k = k + 8u;
    }
  }

  partials[tid] = sum;
  workgroupBarrier();

  if (warp == 0u) {
    var total = partials[lane];
    for (var w = 1u; w < 8u; w = w + 1u) {
      total = total + partials[w * 32u + lane];
    }
    if (n < params.outDim) {
      if (params.hasRes != 0u) {
        total = total + acts[params.resOff + n];
      }
      acts[params.yOff + n] = total;
    }
  }
}
`;

export const MATVEC_T_SHADER = `
struct Params {
  inDim: u32,
  outDim: u32,
  wOff: u32,
  xOff: u32,
  yOff: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read_write> acts: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> partials: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  let lane = tid % 32u;
  let warp = tid / 32u;
  let n = wg.x * 8u + warp;
  var sum = 0.0;

  if (n < params.outDim) {
    var k = lane;
    loop {
      if (k >= params.inDim) {
        break;
      }
      sum = sum + acts[params.xOff + k] * weights[params.wOff + n * params.inDim + k];
      k = k + 32u;
    }
  }

  partials[tid] = sum;
  workgroupBarrier();

  var stride = 16u;
  loop {
    if (stride == 0u) {
      break;
    }
    if (lane < stride) {
      partials[tid] = partials[tid] + partials[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  if (lane == 0u && n < params.outDim) {
    acts[params.yOff + n] = partials[tid];
  }
}
`;

export const RMSNORM_SHADER = `
struct Params {
  xOff: u32,
  yOff: u32,
  gOff: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read_write> acts: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> partials: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) tid: u32) {
  var acc = 0.0;
  for (var i = tid; i < 384u; i = i + 64u) {
    let v = acts[params.xOff + i];
    acc = acc + v * v;
  }

  partials[tid] = acc;
  workgroupBarrier();

  var stride = 32u;
  loop {
    if (stride == 0u) {
      break;
    }
    if (tid < stride) {
      partials[tid] = partials[tid] + partials[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let inv = inverseSqrt(partials[0] / 384.0 + 1e-5);
  for (var i = tid; i < 384u; i = i + 64u) {
    acts[params.yOff + i] = acts[params.xOff + i] * inv * weights[params.gOff + i];
  }
}
`;

export const SWIGLU_SHADER = `
struct Params {
  gateOff: u32,
  upOff: u32,
  prodOff: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read_write> acts: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < 1280u) {
    let gate = acts[params.gateOff + i];
    let up = acts[params.upOff + i];
    let silu = gate / (1.0 + exp(-gate));
    acts[params.prodOff + i] = silu * up;
  }
}
`;

export const QK_NORM_ROPE_SHADER = `
struct Params {
  layer: u32,
  qIn: u32,
  qOut: u32,
  kIn: u32,
  gqOff: u32,
  gkOff: u32,
}

struct State {
  pos: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read_write> acts: array<f32>;
@group(0) @binding(2) var<storage, read_write> kv: array<f32>;
@group(0) @binding(3) var<uniform> state: State;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> scratch: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  let isQuery = wg.x < 6u;
  let head = select(wg.x - 6u, wg.x, isQuery);
  let src = select(params.kIn + head * 64u, params.qIn + head * 64u, isQuery);
  let gOff = select(params.gkOff, params.gqOff, isQuery);

  let x = acts[src + tid];
  scratch[tid] = x * x;
  workgroupBarrier();

  var stride = 32u;
  loop {
    if (stride == 0u) {
      break;
    }
    if (tid < stride) {
      scratch[tid] = scratch[tid] + scratch[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let inv = inverseSqrt(scratch[0] / 64.0 + 1e-5);
  workgroupBarrier();

  let value = x * inv * weights[gOff + tid];
  scratch[tid] = value;
  workgroupBarrier();

  let pos = f32(state.pos);
  var rotated = 0.0;

  if (tid < 32u) {
    let angle = pos * pow(10000.0, -f32(tid) / 32.0);
    rotated = scratch[tid] * cos(angle) - scratch[tid + 32u] * sin(angle);
  } else {
    let i = tid - 32u;
    let angle = pos * pow(10000.0, -f32(i) / 32.0);
    rotated = scratch[tid] * cos(angle) + scratch[i] * sin(angle);
  }

  if (isQuery) {
    acts[params.qOut + head * 64u + tid] = rotated;
  } else {
    let base = (params.layer * 1024u + state.pos) * 192u + head * 64u;
    kv[base + tid] = rotated;
  }
}
`;

export const COPY_V_SHADER = `
struct Params {
  layer: u32,
  qOff: u32,
  ctxOff: u32,
  vOff: u32,
}

struct State {
  pos: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<storage, read_write> acts: array<f32>;
@group(0) @binding(1) var<storage, read_write> kv: array<f32>;
@group(0) @binding(2) var<uniform> state: State;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < 192u) {
    let base = ((16u + params.layer) * 1024u + state.pos) * 192u;
    kv[base + i] = acts[params.vOff + i];
  }
}
`;

export const ATTENTION_SHADER = `
struct Params {
  layer: u32,
  qOff: u32,
  ctxOff: u32,
  vOff: u32,
}

struct State {
  pos: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

@group(0) @binding(0) var<storage, read_write> acts: array<f32>;
@group(0) @binding(1) var<storage, read_write> kv: array<f32>;
@group(0) @binding(2) var<uniform> state: State;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> query: array<f32, 64>;
var<workgroup> scores: array<f32, 1024>;
var<workgroup> reduce: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  let head = wg.x;
  let kvHead = head / 2u;
  let pos = state.pos;

  query[tid] = acts[params.qOff + head * 64u + tid];
  workgroupBarrier();

  for (var t = tid; t <= pos; t = t + 64u) {
    let kBase = (params.layer * 1024u + t) * 192u + kvHead * 64u;
    var dot = 0.0;
    for (var d = 0u; d < 64u; d = d + 1u) {
      dot = dot + query[d] * kv[kBase + d];
    }
    scores[t] = dot * 0.125;
  }
  workgroupBarrier();

  var localMax = -1e30;
  for (var t = tid; t <= pos; t = t + 64u) {
    localMax = max(localMax, scores[t]);
  }
  reduce[tid] = localMax;
  workgroupBarrier();

  var stride = 32u;
  loop {
    if (stride == 0u) {
      break;
    }
    if (tid < stride) {
      reduce[tid] = max(reduce[tid], reduce[tid + stride]);
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let maxVal = reduce[0];
  workgroupBarrier();

  var localSum = 0.0;
  for (var t = tid; t <= pos; t = t + 64u) {
    let value = exp(scores[t] - maxVal);
    scores[t] = value;
    localSum = localSum + value;
  }
  reduce[tid] = localSum;
  workgroupBarrier();

  stride = 32u;
  loop {
    if (stride == 0u) {
      break;
    }
    if (tid < stride) {
      reduce[tid] = reduce[tid] + reduce[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let invSum = 1.0 / reduce[0];
  workgroupBarrier();

  let vBase = (16u + params.layer) * 1024u * 192u + kvHead * 64u + tid;
  var acc = 0.0;
  for (var t = 0u; t <= pos; t = t + 1u) {
    acc = acc + scores[t] * kv[vBase + t * 192u];
  }
  acts[params.ctxOff + head * 64u + tid] = acc * invSum;
}
`;
