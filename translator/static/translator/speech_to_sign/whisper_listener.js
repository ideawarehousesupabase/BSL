// Speech recognition on this device (Whisper), for browsers without a working built-in speech service.
// Listens to the microphone, cuts the audio into utterances at pauses and sends each one to the worker.
const WHISPER_RATE = 16000;          // Whisper expects 16 kHz mono
const BUFFER = 4096;                 // samples per audio callback
const END_SILENCE_MS = 700;          // a pause this long ends an utterance
const MIN_SPEECH_MS = 300;           // shorter sounds (clicks, coughs) are ignored
const MAX_UTTERANCE_MS = 15000;
const PRE_ROLL = 2;                  // buffers kept from before speech started, so the first word is not cut
// What Whisper tends to "hear" in near-silence.
const FILLER = new Set(['you', 'thank you', 'thanks for watching', 'bye', 'okay']);

function resample(samples, from, to) {
  if (from === to) return samples;
  const out = new Float32Array(Math.round(samples.length * to / from));
  const step = from / to;
  for (let i = 0; i < out.length; i++) {
    const x = i * step, k = Math.floor(x), f = x - k;
    out[i] = samples[k] * (1 - f) + (samples[k + 1] ?? samples[k]) * f;
  }
  return out;
}

function concat(chunks) {
  const out = new Float32Array(chunks.reduce((n, c) => n + c.length, 0));
  let at = 0;
  for (const c of chunks) { out.set(c, at); at += c.length; }
  return out;
}

export class WhisperListener {
  // onText(text): a finished utterance; onStatus(text): loading progress and state for the user
  constructor({ onText, onStatus }) {
    this.onText = onText;
    this.onStatus = onStatus;
    this.progress = {};
    this.ready = false;
  }

  async start() {
    if (!this.worker) {
      this.worker = new Worker(new URL('./whisper_worker.js', import.meta.url), { type: 'module' });
      this.worker.onmessage = ({ data }) => this.onWorker(data);
      this.worker.postMessage({ type: 'load' });
      this.onStatus('Loading speech recognition (first time only)…');
    }
    // getUserMedia errors (permission, no microphone) are left to the caller
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    this.ctx = new AudioContext();
    const source = this.ctx.createMediaStreamSource(this.stream);
    this.node = this.ctx.createScriptProcessor(BUFFER, 1, 1);
    this.node.onaudioprocess = e => this.onAudio(e.inputBuffer.getChannelData(0));
    source.connect(this.node);
    this.node.connect(this.ctx.destination);   // the node only runs when connected; its output is silent
    this.reset();
    this.noise = 0.01;
    if (this.ready) this.onStatus('Listening (speech is recognised on this device)…');
  }

  stop() {
    this.stream?.getTracks().forEach(t => t.stop());
    this.node?.disconnect();
    this.ctx?.close();
    this.stream = this.ctx = this.node = null;
    this.reset();
  }

  reset() {
    this.speaking = false;
    this.chunks = [];
    this.preRoll = [];
    this.speechMs = this.silenceMs = this.totalMs = 0;
  }

  onAudio(input) {
    const samples = new Float32Array(input);   // the browser reuses its buffer
    let sum = 0;
    for (const s of samples) sum += s * s;
    const rms = Math.sqrt(sum / samples.length);
    const ms = 1000 * samples.length / this.ctx.sampleRate;
    const loud = rms > Math.max(0.015, this.noise * 3);
    if (!this.speaking) {
      this.noise = 0.95 * this.noise + 0.05 * rms;   // follow the background noise level
      this.preRoll = [...this.preRoll, samples].slice(-PRE_ROLL);
      if (loud) {
        this.speaking = true;
        this.chunks = [...this.preRoll];
        this.speechMs = ms;
        this.silenceMs = 0;
        this.totalMs = ms * this.chunks.length;
      }
      return;
    }
    this.chunks.push(samples);
    this.totalMs += ms;
    if (loud) { this.speechMs += ms; this.silenceMs = 0; } else this.silenceMs += ms;
    if (this.silenceMs >= END_SILENCE_MS || this.totalMs >= MAX_UTTERANCE_MS) this.finishUtterance();
  }

  finishUtterance() {
    const { chunks, speechMs } = this;
    const rate = this.ctx.sampleRate;
    this.reset();
    if (speechMs < MIN_SPEECH_MS) return;
    const audio = resample(concat(chunks), rate, WHISPER_RATE);
    this.worker.postMessage({ type: 'transcribe', audio, speechMs }, [audio.buffer]);
  }

  onWorker(msg) {
    if (msg.type === 'progress') {
      this.progress[msg.file] = msg;
      const files = Object.values(this.progress);
      const pct = Math.round(100 * files.reduce((n, f) => n + f.loaded, 0) / files.reduce((n, f) => n + f.total, 0));
      this.onStatus(`Loading speech recognition (first time only): ${pct}%`);
    } else if (msg.type === 'ready') {
      this.ready = true;
      if (this.stream) this.onStatus('Listening (speech is recognised on this device)…');
    } else if (msg.type === 'text') {
      const text = msg.text.replace(/\[[^\]]*\]|\([^)]*\)/g, ' ').replace(/\s+/g, ' ').trim();
      const bare = text.toLowerCase().replace(/[^a-z ]/g, '').trim();
      if (!bare || (FILLER.has(bare) && msg.speechMs < 1500)) return;
      this.onText(text);
    } else if (msg.type === 'error') {
      console.error('speech recognition', msg.message);
      this.onStatus('On-device speech recognition could not start. Please type below instead.');
    }
  }
}
