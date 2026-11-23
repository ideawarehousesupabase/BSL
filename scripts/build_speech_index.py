"""Build demo/static/demo/data/speech_index.json: everything Speech -> Sign needs to turn English into clips.

  signs        word or phrase -> {label, clip}. One clip per word: its everyday meaning (speech_data.senses),
               then the clip most of that meaning's other clips agree with (landmark DTW), preferring a clear
               studio source; client recordings (own_*.mp4) always come first. Left out: UNUSED (misleading
               phrases and glossary meanings) and glossary-only signs whose dictionary form has an everyday sign.
  forms        inflections -> sign word: children -> child, went -> go, quickly -> quick (WordNet morphology
               over the 50,000 most common English words). The closest dictionary form decides, so "sites" is
               not read as "sit" nor "rates" as "rat"; a few ambiguous ones are fixed by hand (FORM_FIX).
  synonyms     physician -> doctor (WordNet: shared main meaning only, as before) plus a hand-checked list of
               everyday British words (mum -> mother, loo -> toilet); pairs found wrong by review are blocked.
  alternatives BSLDict's own alternative words for a clip.
  names        first names that are also signs (Grace, Mark). In speech, a capitalised word in the middle of a
               sentence is shown as its sign unless it is one of these or has no sign; then it is fingerspelled.

Usage:
    python build_speech_index.py --clips <project>/media/signs --meta bsldict_meta.json --landmarks <landmark_dir> \
        --nltk-data <dir> --out <project>/demo/static/demo/data/speech_index.json
Needs: pip install nltk wordfreq numpy; python -c "import nltk; nltk.download('wordnet', download_dir='<dir>')"
"""
import argparse
import collections
import json
import os
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sign_features as sf  # noqa: E402
import speech_data as sd  # noqa: E402

VOCAB = 50000        # English words (most common first) that get an inflection / synonym entry
MEDOID_MIN = 3       # with this many clips of the chosen meaning, pick the one the others agree with most

# Inflections WordNet reads differently from everyday speech. Some past tenses are also signs with another
# meaning (found a company, an old saw = proverb, felt fabric, fell a tree, a wheel spoke, an LED), but in
# speech they are nearly always the past of find / see / feel / fall / speak / lead, so they are shown as that.
FORM_FIX = {"born": "birth", "lives": "live", "leaves": "leave", "found": "find", "saw": "see", "felt": "feel",
            "fell": "fall", "spoke": "speak", "led": "lead", "bore": None, "wound": None, "ground": None,
            "rose": None, "lay": None, "bit": None, "might": None, "lying": None, "data": None, "media": None,
            "goods": None, "mining": None, "willing": None, "james": None, "pleased": None, "shortly": None,
            "fairly": None, "primarily": None, "kidding": None}
FORCE = {"found", "saw", "felt", "fell", "spoke", "led"}    # FORM_FIX words that replace their own sign

# Hand-checked everyday British words -> sign (only used where the sign exists).
EVERYDAY = {
    "mum": "mother", "mummy": "mother", "mam": "mother", "mom": "mother", "dad": "father", "daddy": "father",
    "kid": "child", "kids": "child", "mate": "friend", "mates": "friend", "pal": "friend", "lad": "boy",
    "lass": "girl", "bloke": "man", "fella": "man", "folks": "people", "loo": "toilet", "lavatory": "toilet",
    "restroom": "toilet", "cuppa": "tea", "cheers": "thanks", "ta": "thanks", "thankyou": "thank-you",
    "hiya": "hi", "hey": "hello", "alright": "all-right", "telly": "television", "tv": "television",
    "mobile": "phone", "cellphone": "phone", "tummy": "stomach", "belly": "stomach", "poorly": "ill",
    "unwell": "ill", "gp": "doctor", "doc": "doctor", "pharmacy": "chemist", "medication": "medicine",
    "meds": "medicine", "pill": "tablet", "pills": "tablet", "hubby": "husband", "missus": "wife",
    "grandad": "grandfather", "granddad": "grandfather", "grandpa": "grandfather", "nan": "grandmother",
    "nana": "grandmother", "nanna": "grandmother", "gran": "grandmother", "auntie": "aunt", "aunty": "aunt",
    "footie": "football", "uni": "university", "brekkie": "breakfast", "sarnie": "sandwich", "bike": "bicycle",
    "yeah": "yes", "yep": "yes", "yup": "yes", "aye": "yes", "nope": "no", "nah": "no", "lorry": "truck",
    "shut": "close", "shuts": "close", "shutting": "close",
}
# Phrases with no clip of their own, shown with another sign's clip: "shut up" is QUIET (not CLOSE UP).
PHRASE_AS = {"shut-up": "quiet", "be-quiet": "quiet", "keep-quiet": "quiet"}

# First names that are also signs: "I met Grace" fingerspells G-R-A-C-E instead of signing grace. Months are
# left out ("in June" is the month); right after "my name is" / "called" any word is fingerspelled.
NAMES = set("""grace hope rose faith joy mark bill will jack frank ray rob sue pat sandy holly ivy lily daisy poppy
jasmine amber ruby pearl crystal summer autumn victoria jordan chase hunter mason taylor carter
cooper archer fisher baker brook river sky rain storm dawn eve angel melody harmony star sunny bob nick dot
penny kitty kim lee art buck chip chuck dean duke earl guy hank jay jean ken max miles norm pete rich rod ted tom
van wade warren grant lane glen dale cliff heath iris jade olive opal violet hazel heather sage willow scarlett
rowan robin wren drew phoenix eden georgia sydney austin chelsea kent devon troy mercy patience charity
destiny trinity cherry ginger pepper rocky""".split())

# WordNet / BSLDict pairs that review found wrong in everyday speech (hulk -> whale, works -> plant ...).
BLOCK = {"hulk", "thicket", "scrap", "fleck", "roaring", "crisp", "antic", "epitome", "nebulous", "works",
         "scores", "move", "employ", "populate", "correspond", "consternation", "portrayal", "engineering",
         "fencing", "mode", "framework", "affair", "coalesce", "contrive", "contemporaries", "just", "zero",
         "acclaim", "communicating", "deliver", "inter", "redeem", "transparency", "john", "found", "thought",
         "earlier", "lords-day", "dominicus", "moon-s", "set", "along", "stuff", "lay", "circumstance", "bound",
         "passage", "respective", "reasonably", "cardinal", "wander", "mill", "mendes", "sting", "rowdy", "deepen",
         "smuggler", "cheery", "pale", "mating", "mated", "bellied", "cagey", "roughneck", "fundamental",
         "incorporate", "accommodate", "seize", "creator", "remark", "stomp", "twinkle", "supra", "volition",
         "croak", "pathetic", "hapless", "piteous", "comic", "ensure", "task", "musing", "redundant", "deserving",
         "traverse", "advocate", "kidding", "relate", "related", "sorted", "sorting", "regard", "settlement",
         "forth", "johnny", "arena", "engagement", "recover", "regain", "coalition", "integrity", "motivate",
         "setup", "withdraw", "premise", "premises", "goddamn", "clash", "sanction", "enroll", "enrol", "lend",
         "mint", "honorable", "conception", "frighten", "fearful", "protagonist", "furnish", "oppress", "swear",
         "acquaint", "implant", "lash", "constellation", "unification", "vacate", "rupture", "stung", "potency",
         "incite", "particulars", "fig", "trespass", "transgress"}   # with all their forms (blocked())

# Signs left out of the index (their clips stay in media/signs).
#  * Phrases that would take over ordinary sentences with another meaning: "see you" is goodbye (not "I can
#    see you"), "have not" is "haven't got" (not "I have not eaten"), "the promise" is the Scouts' promise.
#  * Subject-glossary signs whose specialist meaning misleads in everyday speech ("nor" as a logic gate,
#    "recover" files, "fired" pottery, "depression" in economics). Fingerspelling is clearer.
UNUSED = {"have-not", "see-you", "the-promise", "the-left-handshake", "nor", "hang", "sort", "cookie", "flame",
          "recover", "border", "terminal", "pan", "depression", "legend", "server", "fired", "firing", "throwing",
          "chasing", "leading"}


def glossary_only(clip: str, meta: dict) -> bool:
    """True when the chosen clip is from a subject glossary (choose_clip only does that when there is no other)."""
    v = meta.get(Path(clip).name)
    return bool(v) and sd.source(v) in sd.GLOSSARY


def choose_clip(word: str, files: list[Path], meta: dict, by_word: dict, lmdir: Path | None) -> Path:
    own = [f for f in files if f.name.startswith("own_")]
    if own:
        return own[0]
    info = {f.name: meta[f.name] for f in files if f.name in meta}
    if not info:
        return files[0]
    bsl_word = next(iter(info.values()))["word"]
    if len(word) == 1:   # letters and digits: the studio fingerspelling clip
        for f in files:
            v = info.get(f.name)
            if v and sd.source(v) == "signstation" and Path(v["video_link_db"]).stem.lower() == word:
                return f
    for group in sd.senses(bsl_word, by_word[bsl_word]):
        have = [f for v in group for f in files if f.name == v["name"]]
        general = [f for f in have if sd.source(info[f.name]) in sd.GENERAL]
        have = general or have       # a subject glossary's clip only if there is no other
        if have:
            return medoid(have, lmdir) if lmdir and len(have) >= MEDOID_MIN else have[0]
    return files[0]


def medoid(files: list[Path], lmdir: Path) -> Path:
    """The clip closest (DTW over hand features) to the others; earlier (clearer) sources win near-ties."""
    seqs = []
    for f in files:
        lm = lmdir / (f.stem + ".json")
        if lm.exists():
            d = json.loads(lm.read_text(encoding="utf-8"))
            a, b = d["core"]
            seqs.append(sf.sequence_vectors(d["frames"][a:b + 1]))
        else:
            seqs.append(None)
    ok = [i for i, s in enumerate(seqs) if s]
    if len(ok) < MEDOID_MIN:
        return files[0]
    cost = {i: sum(sf.dtw(seqs[i], seqs[j]) for j in ok if j != i) / (len(ok) - 1) * (1 + 0.05 * i) for i in ok}
    return files[min(cost, key=cost.get)]


def wordnet_synonyms(signs: set, wn) -> dict:
    """physician -> doctor: other words for a sign word's main meaning that are used and not more common
    (same rules as the old build_synonyms.py)."""
    norm = lambda s: s.lower().replace("_", "-")  # noqa: E731

    def main_sense(word):
        best = None
        for syn in wn.synsets(word.replace("-", "_")):
            c = next((l.count() for l in syn.lemmas() if norm(l.name()) == word), 0)
            if c >= 1 and (best is None or c > best[1]):
                best = (syn, c)
        return best

    out, strength = {}, {}
    for w in signs:
        if len(w) == 1 or w.isdigit() or "-" in w:
            continue
        best = main_sense(w)
        if not best:
            continue
        syn, c = best
        for lem in syn.lemmas():
            src = norm(lem.name())
            if src == w or src in signs or not src.isalpha() or len(src) < 3:
                continue
            src_main = main_sense(src)
            if src_main is None or src_main[0] != syn:
                continue
            if 1 <= lem.count() <= c and c > strength.get(src, 0):
                out[src], strength[src] = w, c
    return out


def dictionary_form(f: str, signs: set, wn) -> str | None:
    """The word f is a form of: WordNet's irregular forms first (went -> go, children -> child), else of all
    its dictionary forms (signs or not) the one sharing the longest start with it ("sites" -> site, not sit;
    "acutely" -> acute, not sharp), then the longer, then the more common word. Single letters never count."""
    from wordfreq import zipf_frequency
    irregular = {b for m in wn._exception_map.values() for b in m.get(f, []) if b in signs}
    if irregular:
        return max(sorted(irregular), key=lambda b: zipf_frequency(b, "en"))
    bases = {b for pos in "vnar" for b in wn._morphy(f, pos) if b != f and len(b) > 1}
    if f.endswith("ly"):  # quickly -> quick
        bases |= {p.name() for s in wn.synsets(f, "r") for lem in s.lemmas() if lem.name() == f
                  for p in lem.pertainyms()}
    if not bases:
        return None
    return max(sorted(bases), key=lambda b: (len(os.path.commonprefix([f, b])), len(b), zipf_frequency(b, "en")))


def british(word: str) -> str | None:
    """British spelling of a US one (center, color, program, realize, analyze, gray), else None. Only used
    when the result is a sign, and only for words of 5+ letters ("for" is not "four")."""
    if len(word) < 5:
        return None
    for us, uk in (("ter", "tre"), ("ber", "bre"), ("or", "our"), ("gram", "gramme"), ("ize", "ise"), ("yze", "yse"),
                   ("izing", "ising"), ("ized", "ised"), ("izes", "ises"), ("ors", "ours"), ("ters", "tres")):
        if word.endswith(us):
            return word[: -len(us)] + uk
    return {"gray": "grey", "favorite": "favourite", "favorites": "favourite", "mom": "mum"}.get(word)


def inflections(signs: set, vocab: list[str], wn) -> dict:
    """English word -> sign word it is a form of (dictionary_form), with the hand fixes in FORM_FIX."""
    from wordfreq import zipf_frequency
    forms = {}
    extra = {f for m in wn._exception_map.values() for f in m if zipf_frequency(f, "en") > 0}
    for f in [*vocab, *sorted(extra)]:
        if (f in signs and f not in FORCE) or f in forms or not f.isalpha():
            continue
        if f in FORM_FIX:
            if FORM_FIX[f] in signs:
                forms[f] = FORM_FIX[f]
            continue
        best = dictionary_form(f, signs, wn)
        if best in signs:
            forms[f] = best
    return forms


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--landmarks", type=Path, help="landmark dir from process_clips.py (picks the typical clip)")
    p.add_argument("--nltk-data", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--media-url", default="/media/signs/")
    a = p.parse_args()

    import nltk
    nltk.data.path.insert(0, a.nltk_data)
    from nltk.corpus import wordnet as wn
    from wordfreq import top_n_list

    meta_list = json.loads(a.meta.read_text(encoding="utf-8"))["videos"]
    meta = {v["name"]: v for v in meta_list}
    by_word = collections.defaultdict(list)
    for v in meta_list:
        by_word[v["word"]].append(v)

    signs = {}
    alternatives = {}
    for d in sorted(a.clips.iterdir()):
        files = sorted(d.glob("*.mp4"))
        if not d.is_dir() or not files:
            continue
        clip = choose_clip(d.name, files, meta, by_word, a.landmarks)
        label = d.name.replace("-", " ").replace("oclock", "o'clock")
        signs[d.name] = {"label": label, "clip": f"{a.media_url}{d.name}/{clip.name}"}
        for f in files:
            for alt in (meta.get(f.name) or {}).get("alternative_words") or []:
                alt = sd.key(str(alt))
                if alt and alt != d.name:
                    alternatives.setdefault(alt, d.name)
    for phrase, w in PHRASE_AS.items():
        if w in signs and phrase not in signs:
            signs[phrase] = {"label": phrase.replace("-", " "), "clip": signs[w]["clip"]}
    for w in FORCE | UNUSED:
        signs.pop(w, None)
    # A sign known only from a subject glossary gives way to the everyday sign of its dictionary form
    # ("feeling" from an art glossary -> feel, "offering" from church signs -> offer).
    general = {w for w, s in signs.items() if not glossary_only(s["clip"], meta)}
    for w in [w for w in signs if w not in general]:
        if dictionary_form(w, general, wn) in general:
            signs.pop(w)
    names = set(signs)

    vocab = [w for w in top_n_list("en", VOCAB) if w.isalpha()]
    forms = inflections(names, vocab, wn)
    for k, v in EVERYDAY.items():        # the hand-checked meaning wins: "poorly" is ill, not poor
        if v in names:
            forms.pop(k, None)
    blocked = lambda k: k in BLOCK or dictionary_form(k, set(), wn) in BLOCK  # noqa: E731 - "withdrew" too
    keep = lambda m: {k: v for k, v in m.items() if not blocked(k) and k not in names}  # noqa: E731
    synonyms = keep({k: v for k, v in wordnet_synonyms(names, wn).items() if k not in forms})
    synonyms.update({k: v for k, v in EVERYDAY.items() if v in names and k not in names})
    for f in vocab:                      # US spellings: center -> centre, color -> colour, program -> programme
        if f not in names and f not in forms and f not in synonyms:
            uk = british(f)
            if uk in names:
                synonyms[f] = uk
            elif uk in forms:
                synonyms[f] = forms[uk]
    for f in vocab:                      # inflected synonyms: kids -> kid -> child
        if f not in names and f not in forms and f not in synonyms and not blocked(f):
            for b in sorted({b for pos in "vnar" for b in wn._morphy(f, pos)}, key=len, reverse=True):
                if b in synonyms:
                    synonyms[f] = synonyms[b]
                    break
    out = {
        "generated": date.today().isoformat(),
        "source": "Own recordings (own_*) and BSLDict (University of Oxford VGG, CC BY 4.0; video copyright remains "
                  "with the original owners); word forms and synonyms from Princeton WordNet 3.0 (WordNet licence)",
        "signs": signs,
        "forms": dict(sorted(forms.items())),
        "synonyms": dict(sorted(keep(synonyms).items())),
        "alternatives": dict(sorted(keep(alternatives).items())),
        "names": sorted(NAMES & names),
    }
    a.out.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"{len(signs)} signs ({sum('-' in k for k in signs)} phrases), {len(out['forms'])} word forms, "
          f"{len(out['synonyms'])} synonyms, {len(out['alternatives'])} alternatives, {len(out['names'])} names "
          f"-> {a.out} ({a.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
