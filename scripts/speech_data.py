"""Shared helpers for the Speech -> Sign data scripts (extend_speech_vocab.py, build_speech_index.py).

BSLDict collects each word's videos from many online dictionaries. Two things matter when choosing the one
to play:
  * the sense: signbsl.com files a word's videos under different meanings (its "sign link"), e.g. "like"
    as in similar vs. "like" as in enjoy. The meaning with the most clips from general dictionaries is
    taken as the everyday one.
  * the source: general dictionaries come before subject glossaries (science, ICT, engineering, hairdressing,
    church signs), whose sign is often the specialist meaning (e.g. "finish" as a surface coating).
"""
import collections
import re

# General dictionaries, best first (clear front-on studio clips first), then subject glossaries.
GENERAL = ["own", "signstation", "signmonkey", "gpnhs", "nf", "signon", "corpusngt", "winkball",
           "ExeterDeafAcademyVoiceOff", "jessicaboland", "youtube"]
GLOSSARY = ["ssc", "ict", "wolver", "BenFletcherTechSigns", "hairandbeauty", "cs"]
PRIORITY = {s: i for i, s in enumerate(GENERAL + GLOSSARY)}

# Clips whose original file is the sign for another word (found by comparing the source file name with
# the word): alarm -> "wire", friction -> "force", save -> "redeemer".
BAD_CLIPS = {"c_015_016_001_consternation.mp4", "c_009_037_000_clash.mp4", "s_002_026_000_save.mp4"}

# Same as speech_lookup.js `CONTRACTIONS`, so phrase names match what the browser looks up.
CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not", "can't": "cannot", "won't": "will not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not", "haven't": "have not",
    "hasn't": "has not", "hadn't": "had not", "shouldn't": "should not", "wouldn't": "would not",
    "couldn't": "could not", "mustn't": "must not", "i'm": "i am", "you're": "you are", "we're": "we are",
    "they're": "they are", "it's": "it is", "that's": "that is", "i've": "i have", "you've": "you have",
    "we've": "we have", "they've": "they have", "i'll": "i will", "you'll": "you will", "we'll": "we will",
    "they'll": "they will", "he'll": "he will", "she'll": "she will", "i'd": "i would", "you'd": "you would",
    "he's": "he is", "she's": "she is", "let's": "let us", "what's": "what is", "where's": "where is",
    "who's": "who is", "how's": "how is", "when's": "when is", "there's": "there is", "here's": "here is",
}
# The same contractions typed without the apostrophe ("dont"), except where that is another word (its, well, were ...).
BARE = {k.replace("'", ""): v for k, v in CONTRACTIONS.items()
        if k.replace("'", "") not in {"its", "well", "hell", "shell", "were", "id", "ill", "wed", "lets"}}


def tokens(text: str) -> list[str]:
    """English text -> lower-case words (mirror of tokenize() in speech_lookup.js). "o'clock" and
    "o clock" are one word, "oclock"."""
    s = text.lower().replace("’", "'").replace("‘", "'")
    s = re.sub(r"[a-z]+'[a-z]+", lambda m: CONTRACTIONS.get(m.group(0)) or re.sub(r"'s$", "", m.group(0)).replace("'", ""), s)
    s = re.sub(r"[^a-z0-9'\s-]", " ", s).replace("'", "")
    out = [x for t in re.split(r"[\s-]+", s) if t for x in BARE.get(t, t).split()]
    for i in range(len(out) - 1, 0, -1):
        if out[i - 1] == "o" and out[i] == "clock":
            out[i - 1:i + 1] = ["oclock"]
    return out


def key(text: str) -> str:
    """Folder / lookup name of a word or phrase: "Where's the toilet?" -> "where-is-the-toilet"."""
    return "-".join(tokens(text))


def source(video: dict) -> str:
    link = video.get("video_link_db") or ""
    if "youtube" in link:
        return "youtube"
    m = re.search(r"/videos/(?:bsl/)?([^/]+)/", link)
    return m.group(1) if m else "other"


def sense(video: dict) -> str:
    return (video.get("sign_link_db") or "").rsplit("/", 1)[-1].lower()


def senses(word: str, videos: list[dict]) -> list[list[dict]]:
    """A word's videos grouped by meaning, everyday meaning first; each group best source first."""
    groups = collections.defaultdict(list)
    for v in videos:
        if v["name"] not in BAD_CLIPS:
            groups[sense(v)].append(v)

    def score(s):
        g = groups[s]
        return (sum(source(v) in GENERAL for v in g), s == word, len(g))

    return [sorted(groups[s], key=lambda v: PRIORITY.get(source(v), len(PRIORITY))) for s in sorted(groups, key=score, reverse=True)]
