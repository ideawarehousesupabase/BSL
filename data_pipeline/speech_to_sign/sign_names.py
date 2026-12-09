"""Sign names (folder and lookup names) from English text: "Where's the toilet?" -> "where-is-the-toilet".

Must match tokenize() in translator/static/translator/speech_to_sign/word_lookup.js, which the browser uses
to look up what was said.
"""
import re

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
# The same contractions typed without the apostrophe ("dont"), except where that is another word.
BARE = {k.replace("'", ""): v for k, v in CONTRACTIONS.items()
        if k.replace("'", "") not in {"its", "well", "hell", "shell", "were", "id", "ill", "wed", "lets"}}


def tokens(text):
    """English text -> lower-case words. "o'clock" and "o clock" become one word, "oclock"."""
    s = text.lower().replace("’", "'").replace("‘", "'")
    s = re.sub(r"[a-z]+'[a-z]+",
               lambda m: CONTRACTIONS.get(m.group(0)) or re.sub(r"'s$", "", m.group(0)).replace("'", ""), s)
    s = re.sub(r"[^a-z0-9'\s-]", " ", s).replace("'", "")
    words = [x for t in re.split(r"[\s-]+", s) if t for x in BARE.get(t, t).split()]
    for i in range(len(words) - 1, 0, -1):
        if words[i - 1] == "o" and words[i] == "clock":
            words[i - 1:i + 1] = ["oclock"]
    return words


def key(text):
    return "-".join(tokens(text))
