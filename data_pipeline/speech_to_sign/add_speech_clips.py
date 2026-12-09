"""Add one BSL video per everyday word to Speech -> Sign (media/signs/<word>/).

Chosen: every BSLDict word among the most common English words (or the dictionary form of one), BSLDict
phrases made of common words ("where does it hurt") and numbers. The video comes from the word's everyday
meaning and the best source (clip_selection.senses). Each trimmed video is decoded once; a broken one is
deleted and the next video tried. Only videos already in --raw are used unless --download is given.

Usage:
    python -m data_pipeline.speech_to_sign.add_speech_clips --meta bsldict_meta.json --raw <raw_video_dir> \
        --nltk-data <dir> [--top 10000] [--gpu] [--download]
"""
import argparse
import collections
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from data_pipeline.bsldict import download_videos, process_videos
from data_pipeline.speech_to_sign import clip_selection, sign_names
from data_pipeline.speech_to_sign.build_speech_index import FORCE, PROJECT, UNUSED

PAD = process_videos.PAD
MIN_SECONDS = 0.3          # shorter trimmed clips are broken downloads
MIN_PHRASE_ZIPF = 3.0      # every word of a phrase is at least this common (wordfreq Zipf scale)
MAX_PHRASE_WORDS = 7
BLOCK = {"fuck", "fucking", "shit", "bitch", "ass", "damn", "bastard", "crap", "piss", "wank", "bollocks"}


def playable(clip: Path) -> None:
    """Raise unless the trimmed clip decodes cleanly and lasts at least MIN_SECONDS (some downloads are cut short)."""
    run = subprocess.run([process_videos._ffmpeg(), "-v", "error", "-i", str(clip), "-f", "null", "-"], capture_output=True, text=True)
    info = subprocess.run([process_videos._ffmpeg(), "-i", str(clip)], capture_output=True, text=True).stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    seconds = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0
    if run.returncode or run.stderr.strip() or seconds < MIN_SECONDS:
        raise RuntimeError(f"unplayable clip ({seconds:.2f} s): {run.stderr.strip()[:80]}")


def everyday(vids: dict, have: set, top: int, wn) -> dict:
    """BSLDict word -> folder name, for words not yet in media/signs."""
    from wordfreq import top_n_list, zipf_frequency
    out = {}
    for w in top_n_list("en", top):
        if not w.isalpha() or len(w) < 2 or w in BLOCK:
            continue
        for b in {w, *(b for pos in "vnar" for b in wn._morphy(w, pos))}:
            if b in vids and b not in have:
                out[b] = b
    for k in vids:
        name = sign_names.key(k)
        parts = name.split("-")
        if (len(parts) < 2 or len(parts) > MAX_PHRASE_WORDS or name in have or "," in k
                or re.search(r"-\d+$|\(\w*\)", k) or any(p in BLOCK for p in parts)):
            continue
        if all(zipf_frequency(p, "en") >= MIN_PHRASE_ZIPF for p in parts) and \
                any(clip_selection.source(v) in clip_selection.GENERAL for v in vids[k]):
            out.setdefault(k, name)
    for k in vids:
        if re.fullmatch(r"\d+(st|nd|rd|th)?", k) and k not in have:
            out[k] = k
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--clips", type=Path, default=PROJECT / "media" / "signs")
    p.add_argument("--nltk-data", required=True)
    p.add_argument("--top", type=int, default=10000, help="how many of the most common English words to cover")
    p.add_argument("--gpu", action="store_true", help="encode clips on an NVIDIA GPU (h264_nvenc)")
    p.add_argument("--download", action="store_true", help="download videos that are not in --raw yet")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    import nltk
    nltk.data.path.insert(0, a.nltk_data)
    from nltk.corpus import wordnet as wn

    meta = json.loads(a.meta.read_text(encoding="utf-8"))
    vids = collections.defaultdict(list)
    for v in meta["videos"]:
        vids[v["word"]].append(v)
    # words the speech index leaves out on purpose are not added again
    have = {d.name for d in a.clips.iterdir() if d.is_dir()} | UNUSED | FORCE
    wanted = everyday(vids, have, a.top, wn)
    raw = {f.name for f in a.raw.glob("*.mp4")}
    print(f"{len(wanted)} words to add")

    def add(word: str, folder: str) -> str:
        """Trim the best available clip of the word's everyday meaning -> 'ok' / 'no clip' / error."""
        result = "no clip"
        for v in clip_selection.senses(word, vids[word])[0]:
            if v["name"] not in raw:
                if not a.download:
                    continue
                if download_videos.download(v, a.raw)[1]:
                    continue
            s, e = v["temp_interval"]
            dst = a.clips / folder / v["name"]
            try:
                process_videos.trim(a.raw / v["name"], dst, max(0, s - PAD), min(v["v360"]["T"] - 1, e + PAD), gpu=a.gpu)
                playable(dst)
                return "ok"
            except Exception as err:  # noqa: BLE001 - try the next clip of the same meaning
                result = str(err)[:120]
                dst.unlink(missing_ok=True)
        if (a.clips / folder).is_dir() and not any((a.clips / folder).iterdir()):
            (a.clips / folder).rmdir()
        return result

    results = collections.Counter()
    failed = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(add, w, f): w for w, f in wanted.items()}
        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            results["ok" if r == "ok" else "no clip" if r == "no clip" else "failed"] += 1
            if r not in ("ok", "no clip"):
                failed.append(f"{futures[fut]}\t{r}")
            if i % 200 == 0:
                print(f"  {i}/{len(wanted)}: {dict(results)}", flush=True)
    print(f"finished: {dict(results)}" + (f"; failed: {failed[:5]}" if failed else ""))


if __name__ == "__main__":
    main()
