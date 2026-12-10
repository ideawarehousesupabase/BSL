// Speech -> Sign page: listens in British English (or takes typed text) and plays the matching BSL videos
// in order. Two video players take turns, so the next video is already loaded when one ends.
import { createLookup } from './word_lookup.js';
import { WhisperListener } from './whisper_listener.js';

const $ = id => document.getElementById(id);
const heard = $('heard'), caption = $('signCaption'), chips = $('signChips'), glossLine = $('signGloss');
const players = [$('signPlayer'), $('signPlayerNext')];
const letterCard = $('letterCard');
const startBtn = $('startRec'), stopBtn = $('stopRec'), clearBtn = $('clearRec'), replayBtn = $('replaySigns');
const speedSel = $('signSpeed'), orderBox = $('bslOrder'), statusLine = $('speechStatus');
const typed = $('typedText'), typedForm = $('typedForm');

let translate = null;
let rec = null, listening = false;
let queue = [], pos = 0, playing = false, active = 0, cardTimer = null;

const store = {   // per-browser preference only; works without storage
  get(k) { try { return localStorage.getItem(k); } catch (_) { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (_) { /* private mode */ } },
};
if (orderBox) orderBox.checked = store.get('gestureflow.bslOrder') !== '0';

const ready = fetch('/static/translator/data/speech_index.json').then(r => r.json()).then(index => {
  translate = createLookup(index);
}).catch(() => status('Could not load the sign dictionary.'));

function status(t) { if (statusLine) statusLine.textContent = t; }
function show(t, interim = false) { heard.textContent = 'Heard: ' + t; heard.classList.toggle('interim', interim); }

// ---------- playback
function speed(item) {
  const base = parseFloat(speedSel?.value || '1');
  return item?.kind === 'letter' ? base * 1.5 : base;
}

function renderChips() {
  chips.innerHTML = '';
  queue.forEach((item, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chip' + (item.kind === 'letter' ? ' letter' : '') + (i === pos && playing ? ' current' : '') + (i < pos ? ' done' : '');
    b.textContent = item.label;
    b.title = item.kind === 'letter' ? `fingerspelling "${item.word}"`
      : `heard "${item.heard}"` + (item.via === 'word' || item.via === 'phrase' ? '' : ` (${item.via} of ${item.label})`);
    b.addEventListener('click', () => playFrom(i));
    chips.appendChild(b);
  });
}

// Gloss: the signs in the order they are shown, fingerspelled words as fs-NAME.
function renderGloss() {
  const parts = [];
  for (const it of queue) {
    const last = parts.at(-1);
    if (it.kind === 'letter') {
      if (last && last.word === it.word && last.fs) last.text += it.label; else parts.push({ fs: true, word: it.word, text: it.label });
    } else parts.push({ text: it.label.toUpperCase() });
  }
  glossLine.textContent = parts.length ? 'Signs: ' + parts.map(p => (p.fs ? 'fs-' : '') + p.text).join(' ') : '';
}

// Load an item into a player without showing it yet.
function load(player, item) {
  if (!item?.url) { player.removeAttribute('src'); player.dataset.url = ''; return; }
  if (player.dataset.url === item.url) return;
  player.dataset.url = item.url;
  player.src = item.url;
  player.load();
}

function playFrom(i) {
  clearTimeout(cardTimer);
  if (i >= queue.length) { playing = false; renderChips(); return; }
  pos = i;
  playing = true;
  const item = queue[i];
  caption.textContent = item.kind === 'letter' ? `Fingerspelling: ${item.word.toUpperCase()} — ${item.label}` : item.label;
  renderChips();
  players.forEach(p => p.pause());
  if (!item.url) {    // no clip for this letter / digit: show it as a large card briefly
    letterCard.textContent = item.label;
    letterCard.hidden = false;
    cardTimer = setTimeout(() => { if (queue[pos] === item) playFrom(pos + 1); }, 800 / speed(item));
    load(players[1 - active], queue[i + 1]);
    return;
  }
  letterCard.hidden = true;
  if (players[1 - active].dataset.url === item.url && players[active].dataset.url !== item.url) active = 1 - active;
  const p = players[active];
  load(p, item);
  players.forEach((v, k) => v.classList.toggle('shown', k === active));
  p.currentTime = 0;
  p.playbackRate = speed(item);
  p.play().catch(() => {});
  load(players[1 - active], queue[i + 1]);   // preload the next clip in the other player
}

players.forEach((p, k) => {
  p.addEventListener('ended', () => { if (k === active && playing) playFrom(pos + 1); });
  p.addEventListener('error', () => { if (k === active && playing && p.dataset.url) playFrom(pos + 1); });
  p.addEventListener('loadedmetadata', () => { if (k === active) p.playbackRate = speed(queue[pos]); });
});
speedSel?.addEventListener('change', () => { players[active].playbackRate = speed(queue[pos]); });

function enqueue(text) {
  if (!translate) return;
  const items = translate(text, { bslOrder: orderBox ? orderBox.checked : true });
  if (!items.length) return;
  const startAt = queue.length;
  queue.push(...items);
  renderGloss();
  if (!playing) playFrom(startAt); else renderChips();
}

// ---------- typed text (any browser, no microphone needed)
typedForm?.addEventListener('submit', e => {
  e.preventDefault();
  const t = typed.value.trim();
  if (!t) return;
  ready.then(() => { show(t); enqueue(t); typed.value = ''; });
});
document.querySelectorAll('[data-say]').forEach(b => b.addEventListener('click', () => {
  ready.then(() => { show(b.dataset.say); enqueue(b.dataset.say); });
}));
orderBox?.addEventListener('change', () => store.set('gestureflow.bslOrder', orderBox.checked ? '1' : '0'));

// ---------- listening
// The browser's own speech service is used where it works (Chrome, Edge, Safari). Elsewhere, or when it
// fails (Firefox has none; Brave and Opera have the API but no service), Whisper runs on the device.
const MIC_PROBLEM = {
  'not-allowed': 'microphone permission denied — allow the microphone for this site, or type below.',
  'audio-capture': 'no microphone found — connect one, or type below.',
};
const NO_SERVICE = new Set(['network', 'service-not-allowed', 'language-not-supported']);
const ENGINE_KEY = 'gestureflow.speechEngine';
let whisper = null;

function setListening(on) {
  listening = on;
  startBtn.disabled = on;
  stopBtn.disabled = !on;
  startBtn.textContent = on ? 'Listening…' : 'Start Listening';
}

async function startWhisper() {
  whisper ||= new WhisperListener({
    onText: text => { show(text); enqueue(text); },
    onStatus: status,
  });
  setListening(true);
  try {
    await whisper.start();
  } catch (err) {
    setListening(false);
    status('');
    show(err?.name === 'NotFoundError' ? MIC_PROBLEM['audio-capture'] : MIC_PROBLEM['not-allowed']);
  }
}

function start() {
  if (listening) return;
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR || store.get(ENGINE_KEY) === 'whisper') { ready.then(startWhisper); return; }
  ready.then(() => {
    if (!translate) return;
    rec = new SR();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = 'en-GB';
    rec.onresult = e => {
      let interim = '';
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const r = e.results[i];
        if (r.isFinal) { show(r[0].transcript.trim()); enqueue(r[0].transcript); } else interim += r[0].transcript;
      }
      if (interim) show(interim.trim() + ' …', true);
    };
    rec.onerror = e => {
      if (MIC_PROBLEM[e.error]) { setListening(false); show(MIC_PROBLEM[e.error]); return; }
      if (NO_SERVICE.has(e.error)) {          // no working speech service: use Whisper from now on
        store.set(ENGINE_KEY, 'whisper');
        const failed = rec;
        rec = null;
        failed.onend = null;
        failed.abort();
        startWhisper();
      }                                        // 'no-speech' / 'aborted': keep going
    };
    // Chrome stops recognition after a pause; restart while the user still wants to listen.
    rec.onend = () => { if (listening) setTimeout(() => { try { rec.start(); } catch (_) { /* already started */ } }, 250); };
    setListening(true);
    rec.start();
    show('Listening…');
  });
}

function stop() {
  setListening(false);
  if (rec) { rec.stop(); rec = null; }
  whisper?.stop();
  status('');
  show('Stopped listening.');
}

function clearAll() {
  clearTimeout(cardTimer);
  queue = []; pos = 0; playing = false;
  players.forEach(p => { p.pause(); p.removeAttribute('src'); p.dataset.url = ''; p.load(); });
  letterCard.hidden = true;
  caption.textContent = '—';
  heard.textContent = 'Heard: —';
  renderGloss();
  renderChips();
}

startBtn?.addEventListener('click', start);
stopBtn?.addEventListener('click', stop);
clearBtn?.addEventListener('click', clearAll);
replayBtn?.addEventListener('click', () => { if (queue.length) playFrom(0); });
setListening(false);
