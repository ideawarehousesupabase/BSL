# BSL Translator

A web app that translates between British Sign Language and English, built with Django and plain
JavaScript.

- **Sign → Speech**: sign in front of the webcam; recognised signs are shown and spoken, and can be
  built into sentences. Recognises 44 BSL words and 8 demo gestures. Hand tracking runs in the browser
  (MediaPipe), so the camera video never leaves the device. Users can calibrate signs to their own signing.
- **Speech → Sign**: speak or type English and see it as BSL videos: 4,191 signs including 630 whole
  phrases, with word forms, synonyms, numbers and an optional BSL word order. Names and unknown words are
  fingerspelled.
- Accounts (signup, login), a subscription page and a contact form.

## Running it locally

On Windows, double-click `run_windows.bat`. It installs the requirements, creates a local `.env`, sets
up the database and opens http://127.0.0.1:8000/.

By hand:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then set DJANGO_DEBUG=1 and a DJANGO_SECRET_KEY
python manage.py migrate
python manage.py createsuperuser
python manage.py runserver
```

Speech recognition uses the browser's own service in Chrome, Edge and Safari, and Whisper on the device in
other browsers (`translator/static/translator/speech_to_sign/whisper_*.js`).

## Project structure

```
config/             Django settings, URLs, WSGI, health check
translator/         the two translation pages
  static/translator/
    sign_to_speech/   camera page, sign splitting, matching, calibration, demo gestures
    speech_to_sign/   speech/text input, word lookup, video player
    models/           MediaPipe models (served to the browser)
    data/             sign_templates.json (Sign → Speech), speech_index.json (Speech → Sign)
accounts/           signup, login, logout, subscriptions
contact/            contact form (messages appear in the admin)
templates/          base page layout
static/css/         site styles
media/signs/        one BSL video per sign, <word>/<video>.mp4
data_pipeline/      offline scripts that build the sign data (not needed to run the site)
  bsldict/            download and process BSLDict videos, add your own recordings
  sign_to_speech/     word selection, embedding training, sign templates
  speech_to_sign/     videos and lookup index for Speech → Sign
tests/              JavaScript tests for sign recognition and word lookup
docs/               client guide, deployment, sign data pipeline
```

## Tests

```bash
python manage.py test
node tests/word_lookup.test.mjs
node tests/sign_session.test.mjs <landmark_dir>
node tests/held_shapes.test.mjs <landmark_dir>
node tests/calibration.test.mjs <landmark_dir>
```

The sign recognition tests replay recorded dictionary landmarks (made by
`data_pipeline/bsldict/process_videos.py`), so no camera is needed.

## Documentation

- [Client guide](docs/client-guide.md): what the app does, accuracy, privacy and known limits
- [Deployment](docs/deployment.md): Render + Supabase, or any server with HTTPS
- [Sign data pipeline](docs/sign-data-pipeline.md): how recognition works and how to rebuild or extend the data

## Credits

Sign videos from BSLDict, University of Oxford VGG (CC BY 4.0; video copyright remains with the original
owners). Word forms and synonyms from Princeton WordNet. Hand tracking and gesture models from Google
MediaPipe (Apache 2.0).
