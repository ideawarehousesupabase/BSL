// Speech -> Sign: English text -> list of BSL videos to play.
// Data: data/speech_index.json (data_pipeline/speech_to_sign/build_speech_index.py). For each word, in order:
//   phrase (the longest phrase that has its own sign, up to 7 words: "where does it hurt") -> number ->
//   name (a capitalised word mid-sentence is a place/day/month sign, else it is fingerspelled) ->
//   the word's own sign -> its dictionary form (went -> go) -> BSLDict alternative -> synonym
//   (physician -> doctor) -> fingerspelling.
// BSL word order (default on): grammar words BSL leaves out are dropped, time words come first, and
// "not" / "can't" and a leading question word (what, where ...) go to the end of the clause.
// Off: signed English, word by word (grammar words are signed when they have a sign).

// Same as data_pipeline/speech_to_sign/sign_names.py, so phrase names match.
export const CONTRACTIONS = {
  "don't": 'do not', "doesn't": 'does not', "didn't": 'did not', "can't": 'cannot', "won't": 'will not',
  "isn't": 'is not', "aren't": 'are not', "wasn't": 'was not', "weren't": 'were not', "haven't": 'have not',
  "hasn't": 'has not', "hadn't": 'had not', "shouldn't": 'should not', "wouldn't": 'would not',
  "couldn't": 'could not', "mustn't": 'must not', "i'm": 'i am', "you're": 'you are', "we're": 'we are',
  "they're": 'they are', "it's": 'it is', "that's": 'that is', "i've": 'i have', "you've": 'you have',
  "we've": 'we have', "they've": 'they have', "i'll": 'i will', "you'll": 'you will', "we'll": 'we will',
  "they'll": 'they will', "he'll": 'he will', "she'll": 'she will', "i'd": 'i would', "you'd": 'you would',
  "he's": 'he is', "she's": 'she is', "let's": 'let us', "what's": 'what is', "where's": 'where is',
  "who's": 'who is', "how's": 'how is', "when's": 'when is', "there's": 'there is', "here's": 'here is',
};
const NOT_BARE = new Set(['its', 'well', 'hell', 'shell', 'were', 'id', 'ill', 'wed', 'lets']);
const BARE = Object.fromEntries(Object.entries(CONTRACTIONS).map(([k, v]) => [k.replace("'", ''), v])
  .filter(([k]) => !NOT_BARE.has(k)));

// Never signed (BSL shows these by grammar, not with a sign).
const ALWAYS_DROP = new Set(['a', 'an', 'the', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'um', 'uh',
  'er', 'erm', 'ah', 'hmm', 'mm', 'oh', 'oclock']);
// Grammar words: dropped in BSL order; in signed English kept only when they have a sign (never fingerspelled).
const GRAMMAR = new Set(['to', 'of', 'and', 'in', 'on', 'at', 'by', 'for', 'it', 'its', 'that', 'this', 'these',
  'those', 'there', 'do', 'does', 'did', 'will', 'would', 'shall', 'could', 'might', 'may', 'have', 'has', 'had',
  'than', 'as', 'so', 'just', 'very', 'really', 'let', 'into', 'onto', 'then']);
// Grammar words that are content words in some positions (see grammarDrop).
const PRONOUNS = new Set(['i', 'you', 'we', 'they', 'he', 'she', 'it', 'me', 'us', 'them', 'him', 'her', 'not']);
const PARTICIPLE = /(ed|en|wn)$/;
const PARTICIPLES = new Set(['been', 'done', 'gone', 'seen', 'made', 'had', 'got', 'said', 'told', 'heard', 'found',
  'left', 'lost', 'bought', 'brought', 'thought', 'taught', 'caught', 'sent', 'spent', 'met', 'read', 'put', 'come',
  'become', 'run', 'won', 'understood', 'slept', 'felt', 'kept', 'paid', 'sold']);
// English word -> the sign BSL uses for it, when the word has no sign of its own.
const PRONOUN_SIGN = { i: 'me', myself: 'me', mine: 'my', yours: 'your', him: 'he', himself: 'he', his: 'he',
  her: 'she', herself: 'she', hers: 'she', them: 'they', themselves: 'they', their: 'they', theirs: 'they',
  ourselves: 'we', us: 'we' };
const QUESTION = new Set(['what', 'where', 'when', 'who', 'why', 'which', 'how', 'how-many', 'how-much', 'how-long',
  'how-often', 'how-old']);
const NEGATION = new Set(['not', 'cannot']);
const TIME = new Set(['yesterday', 'today', 'tomorrow', 'tonight', 'last-week', 'next-week', 'next-year', 'monday',
  'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']);
const TIME_AFTER = new Set(['week', 'month', 'year', 'weekend', 'morning', 'afternoon', 'evening', 'night', 'monday',
  'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday', 'time']);  // last ... / next ...
const CLAUSE_START = new Set(['but', 'because']);
const MAX_PHRASE = 7;
const BREAK = { brk: true };

// Text -> [{w, cap, start}] with BREAK between clauses. cap: a capitalised word mid-sentence (a name).
export function words(text) {
  const s = text.replace(/[’‘]/g, "'").replace(/(\d),(?=\d{3}\b)/g, '$1')
    .replace(/£\s?(\d+(?:\.\d+)?)/g, '$1 pounds ').replace(/(\d+(?:\.\d+)?)\s?%/g, '$1 percent ')
    .replace(/\b(\d{1,2}):(\d{2})\b/g, '$1 $2').replace(/(\d+)\.(\d+)/g, '$1 point $2');
  const out = [];
  let start = true;
  for (const [raw] of s.matchAll(/[A-Za-z0-9]+(?:'[A-Za-z]+)?|[.?!;,]/g)) {
    if (/^[.?!;,]$/.test(raw)) {
      if (out.length && out.at(-1) !== BREAK) out.push(BREAK);
      start = start || /[.?!]/.test(raw);
      continue;
    }
    const low = raw.toLowerCase();
    const exp = CONTRACTIONS[low] || BARE[low];
    const parts = exp ? exp.split(' ') : [low.replace(/'s$/, '').replace(/'/g, '')];
    const name = /^[A-Z][a-z]/.test(raw) && !start;   // "London", "Sarah" (not "I", not "GP")
    parts.forEach((w, i) => out.push({ w, cap: name && i === 0, start: start && i === 0 }));
    start = false;
  }
  return out;
}

// Mirror of sign_names.tokens() in the data pipeline.
export function tokenize(text) { return words(text).filter(t => t !== BREAK).map(t => t.w); }

export function createLookup(index) {
  const signs = index.signs || {};
  const forms = index.forms || {}, synonyms = index.synonyms || {}, alternatives = index.alternatives || {};
  const names = new Set(index.names || []);
  const has = k => Object.prototype.hasOwnProperty.call(signs, k);
  const isLetter = k => /^[a-z]$/.test(k);

  const sign = (key, heard, via) => ({ kind: 'sign', key, label: signs[key].label, heard, via, url: signs[key].clip });

  // cap: capitalised mid-sentence. That is a place, day or month ("London", "May"), a word like "Deaf",
  // or a person's name: shown as its sign if it has one and is not a first name, else fingerspelled.
  function resolve(w, cap) {
    if (cap) return has(w) && !isLetter(w) && !names.has(w) ? { key: w, via: 'word' } : null;
    if (w === 'may' || w === 'march') return null;                 // lower case: the verb, not the month
    const p = PRONOUN_SIGN[w];                                      // "i" -> me ("i" is also the letter I)
    if (p && has(p) && (!has(w) || isLetter(w))) return { key: p, via: 'word' };
    if (has(w) && !isLetter(w)) return { key: w, via: 'word' };
    for (const [map, via] of [[forms, 'form'], [alternatives, 'alternative'], [synonyms, 'synonym']]) {
      if (map[w] && has(map[w])) return { key: map[w], via };
    }
    return null;
  }

  // Letters (and digits) of a word; letters without a clip are shown as a text card.
  function fingerspell(w) {
    return [...w].map(ch => ({ kind: 'letter', key: ch, label: ch.toUpperCase(), word: w, url: has(ch) ? signs[ch].clip : null }));
  }

  // 25 -> 20 5, 3000 -> 3 thousand ... with the number signs there are, or null (then digit by digit).
  const UNITS = [[1e6, ['1000000', 'million']], [1000, ['1000', 'thousand']], [100, ['100', 'hundred']]];
  function numberKeys(n) {
    const s = String(n);
    if (has(s)) return [s];
    if (n < 100) {
      const tens = n - n % 10, units = n % 10;
      return tens && has(String(tens)) && (!units || has(String(units))) ? [String(tens), ...(units ? [String(units)] : [])] : null;
    }
    for (const [big, unitKeys] of UNITS) {
      if (n < big) continue;
      const unit = unitKeys.find(has);
      if (!unit) return null;
      const head = Math.floor(n / big), rest = n % big;
      const h = head === 1 ? [] : numberKeys(head), r = rest ? numberKeys(rest) : [];
      return h && r ? [...h, unit, ...r] : null;
    }
    return null;
  }

  function number(w) {
    const m = w.match(/^(\d+)(st|nd|rd|th)?$/);
    if (!m) return null;
    if (has(w)) return [sign(w, w, 'number')];
    const keys = m[1].length < 10 && !/^0\d/.test(m[1]) ? numberKeys(Number(m[1])) : null;
    if (keys) return keys.map(k => sign(k, w, 'number'));
    return [...m[1]].map(d => has(d) ? sign(d, w, 'number') : d === '0' && has('zero') ? sign('zero', w, 'number')
      : { kind: 'letter', key: d, label: d, word: w, url: null });
  }

  // Grammar-only uses that are not signed even in signed English (look at the next word):
  // "there is" (not "over there"), auxiliary "do you" / "did not", "have eaten" (not "have a car").
  function auxiliary(w, next) {
    if (!next) return false;
    if (w === 'there') return ['is', 'are', 'was', 'were'].includes(next);
    if (['do', 'does', 'did'].includes(w)) return PRONOUNS.has(next);
    if (['have', 'has', 'had'].includes(w)) return PARTICIPLES.has(next) || (PARTICIPLE.test(next) && !has(next)) || next === 'not';
    return false;
  }

  // Is this word left out? BSL order: every grammar word except content uses of there / do / have.
  // Signed English: auxiliaries, and grammar words without a sign (they are never fingerspelled).
  function dropped(w, next, bslOrder) {
    if (!GRAMMAR.has(w)) return false;
    if (auxiliary(w, next)) return true;
    if (bslOrder) return !['there', 'do', 'does', 'did', 'have', 'has', 'had'].includes(w);
    return !resolve(w, false);
  }

  // text -> units: [{items, tag}] per clause; tag: time | question | negation | null
  function units(text, bslOrder) {
    const ws = words(text);
    const clauses = [[]];
    const said = [];                                      // words consumed so far (for "my name is ...")
    for (let i = 0; i < ws.length;) {
      const t = ws[i];
      if (t === BREAK) { clauses.push([]); i++; continue; }
      if (CLAUSE_START.has(t.w) && clauses.at(-1).length) clauses.push([]);
      const out = clauses.at(-1);
      let matched = 0;                                    // longest phrase sign (never across a clause break)
      for (let n = MAX_PHRASE; n >= 2 && !matched; n--) {
        const run = ws.slice(i, i + n);
        if (run.length < n || run.includes(BREAK)) continue;
        const key = run.map(x => x.w).join('-');
        if (has(key)) { out.push({ items: [sign(key, run.map(x => x.w).join(' '), 'phrase')], key }); matched = n; }
      }
      if (matched) { said.push(...ws.slice(i, i + matched).map(x => x.w)); i += matched; continue; }
      const next = ws[i + 1] && ws[i + 1] !== BREAK ? ws[i + 1].w : null;
      i++;
      const w = t.w;
      const nameCue = ['called', 'named'].includes(said.at(-1)) || (said.at(-2) === 'name' && said.at(-1) === 'is');
      said.push(w);
      if (ALWAYS_DROP.has(w)) continue;
      if (nameCue && !GRAMMAR.has(w) && !/^\d/.test(w)) { out.push({ items: fingerspell(w), key: w, spelled: true }); continue; }
      if (/^\d/.test(w)) {
        const nums = number(w);
        out.push({ items: nums || fingerspell(w), key: w });
        continue;
      }
      if (!t.cap && dropped(w, next, bslOrder)) continue;
      const hit = resolve(w, t.cap);
      if (hit) out.push({ items: [sign(hit.key, w, hit.via)], key: hit.key });
      else if (!GRAMMAR.has(w)) out.push({ items: fingerspell(w), key: w, spelled: true });
    }
    return clauses.filter(c => c.length);
  }

  // BSL order inside one clause: time first, then the rest, then not / can't, then a leading question word.
  function reorder(clause) {
    const time = [], rest = [];
    for (let k = 0; k < clause.length; k++) {
      const u = clause[k], nxt = clause[k + 1];
      if (TIME.has(u.key)) time.push(u);
      else if ((u.key === 'last' || u.key === 'next') && nxt && TIME_AFTER.has(nxt.key)) { time.push(u, nxt); k++; }
      else rest.push(u);
    }
    const q = rest.length > 1 && QUESTION.has(rest[0].key) ? rest.shift() : null;
    const neg = rest.filter(u => NEGATION.has(u.key) && rest.length > 1);
    return [...time, ...rest.filter(u => !neg.includes(u)), ...neg, ...(q ? [q] : [])];
  }

  // Returns the playlist for a piece of text.
  return function translate(text, { bslOrder = true } = {}) {
    const cs = units(text, bslOrder);
    return (bslOrder ? cs.map(reorder) : cs).flat().flatMap(u => u.items);
  };
}
