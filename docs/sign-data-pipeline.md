# Sign data pipeline

Both translation pages use British Sign Language videos from **BSLDict** (University of Oxford VGG). The
website only needs the built data in the repository:

| Used by | Data | Built by |
|---|---|---|
| Speech → Sign | `media/signs/<word>/*.mp4`: one video per sign (4,191 words and phrases, letters and numbers) | `add_speech_clips.py` |
| Speech → Sign | `translator/static/translator/data/speech_index.json`: video per sign, word forms, synonyms, names | `build_speech_index.py` |
| Sign → Speech | `translator/static/translator/data/sign_templates.json`: landmark examples of the 44 words, held shapes, embedding networks | `build_sign_templates.py` |
| (report) | `data_pipeline/sign_to_speech/eval_report.json`: measured accuracy | `build_sign_templates.py` |

The scripts in `data_pipeline/` are only needed to rebuild or extend this data.

## How Sign → Speech recognises signs

1. MediaPipe finds 21 points per hand and the shoulders in every camera frame.
2. Hand points are smoothed over 5 frames. Each frame becomes finger-joint angles and finger spread
   (handshape), pointing and palm direction (orientation) and wrist position relative to the shoulders
   (location). Angles do not change with hand size, rotation or distance from the camera.
3. A finished sign (12 frames x 53 numbers) is compared with every dictionary example in two ways:
   - dynamic time warping (DTW) over the frames;
   - the sign embedding: 4 small neural networks (`train_embedding.py`) that each turn the sign into 64
     numbers, so the same sign by different signers lands close together. They were trained on other
     dictionary words, never on the 44 words they recognise, and run in the browser as plain JavaScript.

   The two distances are combined (`dtw/dtwScale + 2 x embedding/embScale`). The closest word wins if it is
   close and clear enough.
4. **Vocabulary** (`vocabulary.txt`): agree, baby, black, boat, brother, cake, chocolate, choose, dark, date,
   daughter, dinner, donkey, door, England, father, fog, frog, fruit, helicopter, how, how much,
   I understand, internet, interview, life, many, orange, own, partner, picture, plant, rabbit, rat, sad,
   stop, Sunday, tea, temperature, tool, weekend, what, when, yesterday. Chosen by `select_words.py` from
   the everyday BSLDict words with at least 4 videos: the words whose examples are most clearly closer to
   each other than to any other word. `excluded_words.txt` lists words never chosen.
5. **Any webcam speed**: timings are in milliseconds, and each finished sign is resampled to 25 fps before
   matching, so a slow webcam behaves like the 25 fps dictionary videos.
6. **Held hand shapes** (`sign_session.js`): a short raise followed by a still hold is a held hand shape.
   Demo gestures come from MediaPipe's Gesture Recognizer (waving open palm: Hello, V: Peace, thumbs up:
   Good job, thumbs down: No, pointing up: Help, I-love-you: Love); `gesture_rules.js` adds Three and Four.
   Open `/?debug=1` to see how each sign was decided.
7. **Held-shape words** (`held_vocabulary.txt`): boat, England, father, frog, helicopter, I understand,
   rabbit, Sunday and temperature can also be signed by holding the hand shape still for about a second.
8. **Personal calibration**: 3 recordings per sign, kept in the browser (localStorage), never uploaded.

### Measured accuracy

All tests replay dictionary videos by other signers, with each video's own example removed (no camera):

| Test | Result |
|---|---|
| Held-out top-1 within the 44 words (`eval_report.json`, 216 videos) | 71.8% |
| Live sign splitter, 25 fps (`tests/sign_session.test.mjs`) | 62% right, 14% wrong, 25% "not sure" |
| Same at 7 fps | 58% right, 16% wrong, 26% "not sure" |
| Held-shape words (`tests/held_shapes.test.mjs`) | 97% right (35/36) |
| Same person after calibrating (`tests/calibration.test.mjs`) | 100% (44/44) at 25 and 7 fps |

The live figure is lower because the page must also find where each sign starts and ends, and stays quiet
when unsure (the "Confidence %" slider). The limit is the data: BSLDict has only 4 to 7 videos per word,
often regional variants. Real users vary more than dictionary signers, so expect live webcam results below
these figures, and confirm with Deaf signers before quoting numbers.

## How Speech → Sign chooses signs

1. **Which video**: BSLDict files a word's videos under its different meanings ("like" as in similar or as
   in enjoy). The meaning with the most videos from general dictionaries is used, then the video most of
   those agree with, preferring clear studio sources (`clip_selection.py`). Subject glossaries (science,
   ICT, church signs) are used only when there is nothing else, and not when the word's dictionary form has
   an everyday sign or the specialist meaning would mislead (`UNUSED` in `build_speech_index.py`). Letters
   use studio fingerspelling videos. Your own recordings (`own_*.mp4`) always come first.
2. **Which word** (`word_lookup.js`): whole phrases first (up to 7 words), then numbers, then the word itself,
   its dictionary form (went: go, quickly: quick), BSLDict alternatives and synonyms (physician: doctor,
   loo: toilet, color: colour), else fingerspelling. A capitalised first name mid-sentence (Grace, Mark),
   or any word after "my name is", is fingerspelled.
3. **Order**: with "BSL word order" on, grammar words BSL leaves out are dropped, time words come first, and
   "not" and a leading question word go last ("Where is the toilet?" becomes TOILET WHERE). Off: signed
   English, word by word.

Check after any change: `node tests/word_lookup.test.mjs` (rule checks, and how many words of 100 everyday
sentences get a real sign).

## One-off setup

Keep the downloaded data outside the project folder, for example in `C:\bsl-data`:

```bat
cd C:\bsl-data
py -m venv .venv
.venv\Scripts\python -m pip install mediapipe opencv-python yt-dlp imageio-ffmpeg nltk numpy wordfreq
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
curl -L -o models\hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
curl -L -o models\pose_landmarker_lite.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
curl -L -o meta\bsldict_v1.pkl https://www.robots.ox.ac.uk/~vgg/research/bsldict/data/bsldict_v1.pkl
.venv\Scripts\python -c "import nltk; nltk.download('wordnet', download_dir='nltk_data')"
```

With an NVIDIA GPU, a second environment with the CUDA build of PyTorch trains the networks about 4 times
faster (`py -m venv .venv-gpu`, then `pip install numpy torch --index-url https://download.pytorch.org/whl/cu130`).
`train_embedding.py` uses the GPU automatically.

`bsldict_v1.pkl` is a Python pickle: convert it with `convert_metadata.py`, which only accepts numpy arrays.
Never load it with plain `pickle.load`.

## Building the data

Run from the project folder with the data environment (`D` is the data folder):

```bat
set D=C:\bsl-data
set PY=%D%\.venv\Scripts\python
set P=data_pipeline\sign_to_speech
%PY% -m data_pipeline.bsldict.convert_metadata %D%\meta\bsldict_v1.pkl %D%\meta\bsldict_meta.json
%PY% -m data_pipeline.sign_to_speech.list_candidate_words --meta %D%\meta\bsldict_meta.json --out %P%\candidate_words.txt
%PY% -m data_pipeline.bsldict.download_videos --meta %D%\meta\bsldict_meta.json --words %P%\candidate_words.txt --out %D%\raw_videos
%PY% -m data_pipeline.bsldict.process_videos --meta %D%\meta\bsldict_meta.json --raw %D%\raw_videos --clips media\signs --landmarks %D%\landmarks --models %D%\models

rem Sign -> Speech: k-fold networks for word choice (4 network types, about 10 minutes each on a GPU)
%PY% -m data_pipeline.sign_to_speech.train_embedding --landmarks %D%\landmarks --words %P%\candidate_words.txt --folds 5 --out-dir %D%\emb_base
%PY% -m data_pipeline.sign_to_speech.train_embedding --landmarks %D%\landmarks --words %P%\candidate_words.txt --folds 5 --out-dir %D%\emb_reg --dropout 0.4 --weight-decay 0.01
%PY% -m data_pipeline.sign_to_speech.train_embedding --landmarks %D%\landmarks --words %P%\candidate_words.txt --folds 5 --out-dir %D%\emb_ep150 --epochs 150
%PY% -m data_pipeline.sign_to_speech.train_embedding --landmarks %D%\landmarks --words %P%\candidate_words.txt --folds 5 --out-dir %D%\emb_bigreg --hidden 512,256 --dropout 0.4 --weight-decay 0.01
%PY% -m data_pipeline.sign_to_speech.select_words --landmarks %D%\landmarks --words %P%\candidate_words.txt --skip %P%\excluded_words.txt --oof %D%\emb_base\oof_embeddings.json,%D%\emb_reg\oof_embeddings.json,%D%\emb_ep150\oof_embeddings.json,%D%\emb_bigreg\oof_embeddings.json --target 45 --holdout --out-moving %D%\sel\vocabulary.txt --out-static %D%\sel\held_vocabulary.txt
rem copy the chosen lists to %P% (check the held words by hand), then train the final networks:
rem the same 4 commands with --folds 0 --exclude %P%\vocabulary.txt --out-dir %D%\final_<type>
%PY% -m data_pipeline.sign_to_speech.merge_embeddings %D%\final_base\sign_embedding.json %D%\final_reg\sign_embedding.json %D%\final_ep150\sign_embedding.json %D%\final_bigreg\sign_embedding.json --out %P%\sign_embedding.json
%PY% -m data_pipeline.sign_to_speech.build_sign_templates --landmarks %D%\landmarks --vocab %P%\vocabulary.txt --static-vocab %P%\held_vocabulary.txt --embedding %P%\sign_embedding.json --emb-weight 2.0

rem Speech -> Sign: one video per everyday word (--download fetches missing videos), then the lookup index
%PY% -m data_pipeline.speech_to_sign.add_speech_clips --meta %D%\meta\bsldict_meta.json --raw %D%\raw_videos --nltk-data %D%\nltk_data --gpu
%PY% -m data_pipeline.speech_to_sign.build_speech_index --meta %D%\meta\bsldict_meta.json --landmarks %D%\landmarks --nltk-data %D%\nltk_data
```

`--gpu` encodes videos on an NVIDIA GPU (`h264_nvenc`); leave it out on other machines. Each step skips work
already done, so re-running after adding words is quick. Some YouTube-hosted BSLDict videos have been
deleted; those are listed in `raw_videos/failed.txt`.

Video file names keep BSLDict's original names. Some borrow a related dictionary page's name (for example
`media/signs/hello/h_005_058_000_his.mp4`), but each is the video BSLDict lists for that word.

After any change, run the tests (no camera needed):
`node tests/sign_session.test.mjs %D%\landmarks`, `node tests/held_shapes.test.mjs %D%\landmarks` and
`node tests/calibration.test.mjs %D%\landmarks`.

## Adding your own recordings

Put videos in one folder per sign (BSLDict spelling), for example `recordings\doctor\take1.mp4`. Use a plain
background and good light, film waist-up, start and end with hands down, one sign per video, and 5 to 10
takes per sign from 2 to 5 signers. Then:

```bat
%PY% -m data_pipeline.bsldict.add_own_recordings --recordings recordings --clips media\signs --landmarks %D%\landmarks --models %D%\models
```

and rebuild `sign_templates.json` and `speech_index.json` (the last two commands of each part above). The
script finds where each sign starts and stops, saves it as `media/signs/<word>/own_*.mp4` (shown first on
Speech → Sign) and adds the examples for Sign → Speech. Get written consent from everyone recorded.

## Keeping Python and JavaScript in step

`data_pipeline/sign_to_speech/sign_features.py` and `translator/static/translator/sign_to_speech/sign_matcher.js`
implement the same features and matching; a change to one needs the same change in the other. Likewise
`speech_to_sign/sign_names.py` and `word_lookup.js` must turn text into sign names the same way. The
matching weights travel inside `sign_templates.json` (`params`), so tuning them needs no JavaScript change.

## Licences

- **BSLDict**: CC BY 4.0 for the dataset; copyright in each video stays with its original owner (the source
  site is recorded per video in the metadata). Get the owners' permission or replace the videos with your
  own recordings before charging customers.
- **WordNet**: Princeton WordNet licence. **MediaPipe** models and library: Apache 2.0.
- **PyTorch** (BSD) and **wordfreq** (MIT; word data CC BY-SA) are used only by the offline scripts. The
  sign embedding networks are our own, trained on BSLDict landmarks.
