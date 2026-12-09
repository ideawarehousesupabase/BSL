// Shared helpers for the tests that replay recorded dictionary landmarks (from process_videos.py).
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

export const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
export const DATA = path.join(ROOT, 'translator/static/translator/data');
export const readJson = file => JSON.parse(fs.readFileSync(file, 'utf8'));

// Landmark recordings of the given words, each word's sorted by video name: { word: [recording, ...] }.
// A recording is the landmark file's content plus `clip`, its video name without extension.
export function landmarksByWord(dir, words) {
  const wanted = new Set(words), out = {};
  for (const file of fs.readdirSync(dir).filter(f => f.endsWith('.json')).sort()) {
    let data;
    try { data = readJson(path.join(dir, file)); } catch { continue; }
    if (wanted.has(data.word)) (out[data.word] ||= []).push({ ...data, clip: file.replace(/\.json$/, '') });
  }
  return out;
}
