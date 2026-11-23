// Speech -> Sign lookup test, without a microphone.
//  1. Rules: expected BSL glosses for sentences that exercise each lookup rule (fails loudly).
//  2. Coverage: on 100 everyday sentences (health, council, school, shops, travel, work, social), how many
//     content words are shown as a real sign, fingerspelled, or lost. Grammar words BSL leaves out, numbers
//     and names are not counted.
// With an old version's folder (speech_lookup.js + sign_clips.json + synonyms.json) both are compared and
// the words they show differently are listed for review.
//
// Usage: node scripts/test_speech_lookup.mjs [old_version_dir] [--list]
import fs from 'fs';
import path from 'path';
import { fileURLToPath, pathToFileURL } from 'url';
import { createLookup, tokenize } from '../demo/static/demo/speech_lookup.js';

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const index = JSON.parse(fs.readFileSync(path.join(root, 'demo/static/demo/data/speech_index.json'), 'utf8'));
const translate = createLookup(index);
const args = process.argv.slice(2);
const oldDir = args.find(a => !a.startsWith('--'));
const list = args.includes('--list');

// item list -> "TOILET WHERE fs:SARAH"
export function gloss(items) {
  const out = [];
  for (const it of items) {
    if (it.kind === 'letter') {
      const last = out.at(-1);
      if (last && last.word === it.word && last.fs) last.text += it.label; else out.push({ fs: true, word: it.word, text: it.label });
    } else out.push({ text: it.key ? it.key.toUpperCase() : it.label.toUpperCase().replace(/ /g, '-') });
  }
  return out.map(o => (o.fs ? 'fs:' : '') + o.text).join(' ');
}

const RULES = [
  // phrases and BSL order: question word last, time first, negation last
  ['Where is the toilet?', 'TOILET WHERE'],
  ['What is your address?', 'YOUR ADDRESS WHAT'],
  ['What is your name?', 'WHAT-IS-YOUR-NAME'],
  ['Where does it hurt?', 'WHERE-DOES-IT-HURT'],
  ['Hello, how are you?', 'HELLO HOW-ARE-YOU'],
  ['Come at nine o\'clock', 'COME NINE-OCLOCK'],
  ['I do not understand', 'I-DO-NOT-UNDERSTAND'],
  ['I don\'t like coffee', 'ME LIKE COFFEE NOT'],
  ['I will go to the doctor tomorrow', 'TOMORROW ME GO DOCTOR'],
  ['I went home yesterday', 'YESTERDAY ME GO HOME'],
  ['Thank you for helping me', 'THANK-YOU HELP ME'],
  ['I have to go now', 'ME HAVE-TO GO NOW'],
  // names: capitalised mid-sentence, or after "my name is"
  ['My name is Sarah', 'MY-NAME-IS fs:SARAH'],
  ['My name is Hope', 'MY-NAME-IS fs:HOPE'],
  ['I met Grace in London', 'ME MEET fs:GRACE LONDON'],
  ['I am Deaf', 'ME DEAF'],
  // word forms, synonyms, contractions, pronouns
  ['The children went to school', 'CHILDREN GO SCHOOL'],
  ['She bought two apples', 'SHE BOUGHT TWO APPLE'],
  ['My mum is poorly', 'MY MUM ILL'],
  ['The lavatory is upstairs', 'TOILET UPSTAIRS'],
  ['I saw him', 'ME SEE HIM'],
  ['I felt sick yesterday', 'YESTERDAY ME FEEL SICK'],
  ['Can you help us', 'CAN YOU HELP US'],
  ['The sites are open', 'SITE OPEN'],
  // phrases that would change the meaning are not used: "see you" (goodbye), "have not" (haven't got)
  ['I can see you', 'ME CAN SEE YOU'],
  ['I have not eaten', 'ME EAT NOT'],
  // numbers
  ['It costs £25', 'COST 25 POUND'],
  ['It costs £1,999', 'COST 1 9 9 9 POUND'],
  ['There are 3000 people', '3 THOUSAND PEOPLE'],
  ['Room 30', 'ROOM 3 ZERO'],
  ['I am 9 years old', 'ME 9 YEAR OLD'],
  // "may" the verb is dropped, "May" the month is signed
  ['May I come in?', 'ME COME'],
  ['We meet in May', 'fs:WE MEET MAY'],
];
const RULES_ENGLISH = [
  ['Where is the toilet?', 'WHERE TOILET'],
  ['I don\'t like coffee', 'ME NOT LIKE COFFEE'],
];

const SENTENCES = `Hello, how are you?
I need to see a doctor.
Where does it hurt?
I have a headache and a sore throat.
My stomach hurts.
When did the pain start?
Do you have any allergies?
Take two tablets three times a day.
Your appointment is on Monday at 10 o'clock.
Please wait in the waiting room.
The nurse will call your name.
Are you pregnant?
I feel sick and tired.
I cannot sleep at night.
Have you taken any medicine today?
You need a blood test.
Is it an emergency?
Call an ambulance!
Where is the hospital?
I am deaf, please write it down.
Do you need an interpreter?
Breathe in slowly.
My mum is in hospital.
The chemist is closed on Sunday.
How long have you been ill?
What is your name?
What is your address?
What is your date of birth?
Please sign here.
Can I help you?
I lost my bag yesterday.
Someone stole my phone.
The police are coming.
Fill in this form, please.
You can pay by card or cash.
The children are learning sign language.
Open your books on page 25.
Do you understand the question?
I don't understand.
Please say that again.
The teacher is very kind.
School finishes at half past three.
Homework is due next week.
My brother goes to university.
We have a test tomorrow.
How much does this cost?
It costs £5.
Would you like a drink?
I would like a cup of tea with milk.
Do you have any coffee?
Can I have the bill, please?
The shop opens at nine.
I want to buy new shoes.
This is too expensive.
Do you sell bread?
Good morning!
Nice to meet you.
My name is Sarah.
I live in London.
I was born in Birmingham.
My husband works in a factory.
We went to the beach last summer.
I like watching films.
What time is it?
It is raining today.
The weather is cold and windy.
I am happy to see you.
See you later.
Thank you for helping me.
Sorry, I am late.
I am going home now.
Where do you live?
How old are you?
I have two children, a boy and a girl.
My daughter is ten years old.
Happy birthday!
Merry Christmas!
I love my family.
Let's go to the cinema on Friday.
My favourite colour is blue.
Where is the train station?
The bus is late again.
Turn left at the traffic lights.
I need a taxi.
How far is the airport?
My flight leaves at 7.
I work as a nurse.
I started a new job last month.
The meeting is cancelled.
Can you send me an email?
I am self-employed.
My boss is angry.
I didn't see him.
She has finished her homework.
They aren't coming.
I've never been to Scotland.
Is there a toilet here?
There are 100 people in the hall.
I met Grace at the deaf club.
Mark and Rose are my friends.`.split('\n');

// Words that are not counted: grammar words BSL leaves out (or shows by grammar), numbers, names.
const NOT_COUNTED = new Set(`a an the am is are was were be been being to of and in on at by for it its that this
these those there do does did will would shall could might may have has had than as so just very really let into
onto then oclock sarah grace mark rose`.split(/\s+/));

function coverage(fn) {
  const per = { sign: 0, spelled: 0, lost: 0 }, rows = [];
  for (const s of SENTENCES) {
    const items = fn(s);
    const signed = new Set(items.filter(i => i.kind === 'sign').flatMap(i => i.heard.split(' ')));
    const spelled = new Set(items.filter(i => i.kind === 'letter').map(i => i.word));
    for (const w of tokenize(s)) {
      if (NOT_COUNTED.has(w) || /^\d/.test(w)) continue;
      const r = signed.has(w) ? 'sign' : spelled.has(w) ? 'spelled' : 'lost';
      per[r]++;
      const it = items.find(i => i.kind === 'sign' && i.heard.split(' ').includes(w));
      rows.push({ s, w, r, key: it ? it.key || it.label : null, via: it ? it.via : null });
    }
  }
  return { per, rows };
}

let failed = 0;
for (const [text, want, opts] of [...RULES, ...RULES_ENGLISH.map(([t, w]) => [t, w, { bslOrder: false }])]) {
  const got = gloss(translate(text, opts));
  if (got !== want) { failed++; console.log(`FAIL ${opts ? '(English order) ' : ''}"${text}"\n  want ${want}\n  got  ${got}`); }
}
console.log(`rules: ${RULES.length + RULES_ENGLISH.length - failed}/${RULES.length + RULES_ENGLISH.length} pass`);

const pct = (x, n) => `${x} (${(100 * x / n).toFixed(1)}%)`;
const show = (name, { per }) => {
  const n = per.sign + per.spelled + per.lost;
  console.log(`${name}: ${n} content words: sign ${pct(per.sign, n)} | fingerspelled ${pct(per.spelled, n)} | lost ${pct(per.lost, n)}`);
};
const now = coverage(s => translate(s));
show('new', now);
if (list) for (const r of now.rows) if (r.via && r.via !== 'word' && r.via !== 'phrase') console.log(`  ${r.w} -> ${r.key} (${r.via})`);

if (oldDir) {
  const mod = await import(pathToFileURL(path.join(oldDir, 'speech_lookup.js')).href);
  const old = mod.createLookup(JSON.parse(fs.readFileSync(path.join(oldDir, 'sign_clips.json'), 'utf8')),
    JSON.parse(fs.readFileSync(path.join(oldDir, 'synonyms.json'), 'utf8')));
  const before = coverage(s => old(s));
  show('old', before);
  if (list) {
    console.log('words shown differently (old -> new):');
    before.rows.forEach((r, k) => {
      const n = now.rows[k];
      if (r.key !== n.key || r.r !== n.r) console.log(`  ${r.w}: ${r.r === 'sign' ? r.key : r.r} -> ${n.r === 'sign' ? n.key : n.r}   [${r.s}]`);
    });
  }
}
process.exitCode = failed ? 1 : 0;
