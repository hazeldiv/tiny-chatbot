# Tiny LLM

A minimal local chatbot. The UI is Next.js; the model runs entirely in the browser on WebGPU. No backend, no accounts, no settings.

## Run

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) in a WebGPU-capable browser (Chrome/Edge 113+, Safari 26+).

```bash
npm run build
npm start
npm run lint
```

## Model

- Architecture: 16 layers, hidden 384, 6 Q / 3 KV heads, head dim 64, FFN 1280, vocab 24576, tied embeddings, context 1024.
- Weights: `public/models/model-000.bin` + `public/models/model-001.bin` — fp32 copy of `checkpoints/sft/plain-ce-v3-lr2e5/model_step_001648.bin` (160.5 MB total), selected in `SFT_ITERATIONS_REPORT.md`. Split into two 80,244,736-byte parts (76.5 MiB each) to stay under GitHub's 100 MB per-file limit. Concatenated SHA-256: `3387a5429c477b024756298b11f7c411840f93142de8e8d9812e6994b2b7ea23`.
- Tokenizer: `public/models/tokenizer.json` — 24576-token byte-level BPE, unchanged from v2.
- Runtime: WebGPU compute in fp32. Weight and KV-cache buffers are allocated once; each token runs embed → 16 layers → tied-embedding logits.
- Sampling: temperature 0.4, top-k 40, top-p 0.9, max 96 new tokens, stop on `<|im_end|>`.
- Decode guard (from `SFT_ITERATIONS_REPORT.md`): repetition penalty `1.2` over all history tokens plus a ban on repeating any seen 4-gram, applied to the prompt and generated tokens before sampling. It eliminates long repetition loops but does not improve factual accuracy.

## Files

- `app/page.tsx` — mounts the chat.
- `app/layout.tsx` — fonts, metadata, viewport.
- `app/globals.css` — themes, sidebar, chat layout, motion.
- `components/chat.tsx` — sidebar, sessions, streaming, composer.
- `components/icons.tsx` — inline SVG icons.
- `lib/engine.ts` — tokenizer, ChatML prompt builder, context trimming, sampling bridge, `preloadEngine()`.
- `lib/webgpu/model.ts` — WebGPU buffers, bind groups, pipelines, forward pass, sampling.
- `lib/webgpu/shaders.ts` — WGSL compute kernels: embed, matvec, transposed matvec, RMSNorm, RoPE/QK-norm, KV copy, GQA attention, SwiGLU.
- `lib/sessions.ts` — `localStorage` persistence and shared client store.

## UI behaviour

- Sidebar: `Tiny LLM` title, `New chat`, saved conversations with delete. Becomes a drawer under 900px.
- Sessions: saved under `tiny-llm.chat.v1`, auto-titled from the first message, restored on reload.
- Composer: `Enter` sends, `Shift + Enter` adds a newline, auto-growing textarea, stop button while replying.
- Errors: one short line above the composer, e.g. when WebGPU is unavailable.

## Requirements

- A WebGPU-capable browser and GPU adapter.
- About 160 MB of static model files; the weights are fetched once when the page loads, then kept in GPU memory.
- To run on a phone, serve over HTTPS (WebGPU requires a secure context).
