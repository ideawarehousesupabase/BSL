// Whisper speech recognition in a Web Worker, so transcribing never blocks the page.
// The model is downloaded from Hugging Face on first use and cached by the browser; the audio itself
// never leaves the device. It runs on the GPU (WebGPU) where the browser supports it, about five times
// faster than on the CPU.
import { env, pipeline } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2';

env.backends.onnx.logLevel = 'error';   // the engine's routine performance warnings are not useful here

const ON_GPU = { model: 'onnx-community/whisper-base.en', device: 'webgpu',
  dtype: { encoder_model: 'fp32', decoder_model_merged: 'q4' } };
const ON_CPU = { model: 'Xenova/whisper-base.en', device: 'wasm', dtype: 'q8' };
let transcriber = null;

const progress = p => {
  if (p.status === 'progress' && p.total) self.postMessage({ type: 'progress', file: p.file, loaded: p.loaded, total: p.total });
};

async function create({ model, device, dtype }) {
  const asr = await pipeline('automatic-speech-recognition', model, {
    device, dtype, progress_callback: progress, session_options: { logSeverityLevel: 3 },
  });
  await asr(new Float32Array(16000));   // warm-up, so the first real sentence is not slow
  return asr;
}

function load() {
  transcriber ||= (async () => {
    if (self.navigator.gpu) {
      try { return await create(ON_GPU); } catch (err) { console.warn('WebGPU not usable, using the CPU', err); }
    }
    return create(ON_CPU);
  })().catch(err => { transcriber = null; throw err; });
  return transcriber;
}

async function handle(data) {
  try {
    const asr = await load();
    if (data.type === 'load') self.postMessage({ type: 'ready' });
    if (data.type === 'transcribe') {
      const out = await asr(data.audio, { chunk_length_s: 30 });
      self.postMessage({ type: 'text', text: out.text || '', speechMs: data.speechMs });
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err?.message || err) });
  }
}

// The model runs one request at a time, so utterances are transcribed in order.
let queue = Promise.resolve();
self.onmessage = ({ data }) => { queue = queue.then(() => handle(data)); };
