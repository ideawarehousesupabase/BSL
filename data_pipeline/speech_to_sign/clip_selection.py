"""Choosing which BSLDict video to play for a word.

BSLDict collects each word's videos from many online dictionaries. Two things decide the choice:
  * the meaning: signbsl.com files a word's videos under different meanings ("like" as in similar or as in
    enjoy). The meaning with the most videos from general dictionaries is taken as the everyday one.
  * the source: general dictionaries come before subject glossaries (science, ICT, engineering, hairdressing,
    church signs), whose sign is often the specialist meaning ("finish" as a surface coating).
"""
import collections
import re

# General dictionaries, clearest first, then subject glossaries.
GENERAL = ["own", "signstation", "signmonkey", "gpnhs", "nf", "signon", "corpusngt", "winkball",
           "ExeterDeafAcademyVoiceOff", "jessicaboland", "youtube"]
GLOSSARY = ["ssc", "ict", "wolver", "BenFletcherTechSigns", "hairandbeauty", "cs"]
PRIORITY = {s: i for i, s in enumerate(GENERAL + GLOSSARY)}

# Videos whose source file is the sign for another word (alarm -> "wire", friction -> "force", save -> "redeemer").
BAD_CLIPS = {"c_015_016_001_consternation.mp4", "c_009_037_000_clash.mp4", "s_002_026_000_save.mp4"}


def source(video):
    link = video.get("video_link_db") or ""
    if "youtube" in link:
        return "youtube"
    m = re.search(r"/videos/(?:bsl/)?([^/]+)/", link)
    return m.group(1) if m else "other"


def sense(video):
    return (video.get("sign_link_db") or "").rsplit("/", 1)[-1].lower()


def senses(word, videos):
    """A word's videos grouped by meaning, everyday meaning first; each group best source first."""
    groups = collections.defaultdict(list)
    for v in videos:
        if v["name"] not in BAD_CLIPS:
            groups[sense(v)].append(v)

    def score(s):
        g = groups[s]
        return sum(source(v) in GENERAL for v in g), s == word, len(g)

    by_source = lambda v: PRIORITY.get(source(v), len(PRIORITY))  # noqa: E731
    return [sorted(groups[s], key=by_source) for s in sorted(groups, key=score, reverse=True)]
