BSL Translator — Full Stack (Django + Frontend, Sign → Speech & Speech→Sign) — updated 2026-12-08

## Features
- Sign → Speech: MediaPipe hand + body landmarks and Google's gesture recogniser (tasks-vision 1.1.1). Signs are
  matched against real BSL dictionary clips (BSLDict) by comparing hand movement, helped by a small neural
  network (sign embedding) that runs in the browser; no video leaves the device. Recognises 44 BSL words
  (scripts/vocabulary.txt, listed on the page under "Signs I can recognise") + 8 demo gestures. Every
  recognised sign is spoken in a British English voice; sign sequences can form full sentences
  (unified_patterns.js). Confidence is measured, not fixed. Optional "Calibrate my signs": sign each word
  3 times; the recordings stay in the user's browser.
- Speech→Sign: British English speech recognition (or typed text) -> BSL video clips: 4,195 signs including
  630 whole phrases, word forms, synonyms, numbers, optional BSL word order. Names and words without a clip
  are fingerspelled (a–z). No emoji.
- Auth: login, signup (password rules), logout (Django).
- Subscription + Contact (DB-backed). Migrations included.

## Setup (your own computer)
Easiest on Windows: double-click RUN_WINDOWS.bat. It installs everything, creates a local .env (debug on,
random secret key) and opens http://127.0.0.1:8000/. By hand:

1) python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt          (Django + WhiteNoise)
2) Copy env.example to .env and set DJANGO_DEBUG=1 and a DJANGO_SECRET_KEY for local use.
3) python manage.py migrate
   python manage.py createsuperuser          (admin account; there is no default password)
4) python manage.py runserver  ->  http://127.0.0.1:8000/

   Pages: Sign → Speech "/", Speech→Sign "/speech-to-sign/", /login, /signup, /subscription (login), /contact, /admin

## Deploying on Render + Supabase (used for this project)
1) Supabase: new project, London region; copy Connect > "Session pooler" connection string and put your
   database password into it (the "Direct" string needs IPv6, which Render does not have).
2) Render: New > Blueprint > this GitHub repository. render.yaml sets everything (free plan, Frankfurt, build,
   migrate, gunicorn, health check, random secret key). When asked, fill in DATABASE_URL (step 1) and
   AUTO_ADMIN_USERNAME / AUTO_ADMIN_PASSWORD (the admin account is created on the first start).
3) Open https://<name>.onrender.com and test the camera and microphone pages.
4) Keep it awake (free plan sleeps after 15 minutes): an UptimeRobot HTTP monitor every 5 minutes on
   https://<name>.onrender.com/health/ — that page also touches the database, so Supabase's free project
   is not paused for being unused.
5) Own domain (optional): add it in Render > Settings > Custom domains, then set DJANGO_ALLOWED_HOSTS and
   DJANGO_CSRF_TRUSTED_ORIGINS=https://<domain> in Render's environment.
Free plan: slow (0.1 CPU, 512 MB); every push to GitHub redeploys.

## Deploying on another server
Browsers only allow the camera and microphone on HTTPS (or localhost), so the site must be served over HTTPS.
1) Set the variables in env.example on the server (or in its .env): DJANGO_SECRET_KEY (long random),
   DJANGO_DEBUG=0, DJANGO_ALLOWED_HOSTS=<your domain>, DJANGO_CSRF_TRUSTED_ORIGINS=https://<your domain>,
   DJANGO_HTTPS=1. The site refuses to start without a secret key when debug is off.
2) pip install -r requirements.txt, then python manage.py migrate, python manage.py createsuperuser,
   python manage.py collectstatic.
3) Run with a production server, e.g. gunicorn bsl_full_v1.wsgi (Linux) or waitress-serve bsl_full_v1.wsgi:application
   (Windows), behind HTTPS (nginx / Caddy / the host's HTTPS). WhiteNoise serves /static/ and the sign clips in
   /media/ (about 414 MB), so no separate file server is needed. Restart after adding clips.
4) Check: python manage.py check --deploy (the HSTS subdomain/preload warnings depend on your domain).
The SQLite database is fine for a demo; use PostgreSQL for many users.

## Notes
- Sign → Speech: demo/static/demo/script.js (page), sign_session.js (splits signs), sign_matcher.js (matching),
  gesture_rules.js (demo gestures Three/Four), calibration.js (personal calibration)
- Speech→Sign: demo/static/demo/speech_app.js (page/player), speech_lookup.js (word lookup)
- Sign data (clips, templates, speech index) and how to rebuild/extend it: README_DATA.md
- Speech recognition needs Google Chrome or Microsoft Edge (it uses the browser's online speech service, which
  sends the audio to Google / Microsoft). Typing works in every browser and sends nothing.
- Tests (no camera needed): node scripts/test_speech_lookup.mjs; the Sign → Speech tests are in README_DATA.md.
