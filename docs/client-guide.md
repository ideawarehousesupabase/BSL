# Client guide

## What it does

- **Sign → Speech**: sign in front of the camera; recognised signs are shown and spoken in a British English
  voice, and can be built into sentences. It knows 44 BSL words (listed on the page under "Signs I can
  recognise", each with an example video) plus 8 demo gestures: Hello (wave), Three, Four, Peace, Help,
  Good job, No and Love.
- **Speech → Sign**: speak or type English and it is shown as British Sign Language videos. 4,191 signs,
  including 630 whole phrases such as "Where does it hurt?" and "Do you need an interpreter?". Names and
  words without a video are fingerspelled. "BSL word order" (on by default) follows BSL grammar: time words
  first, question words and "not" last. Switch it off for word-by-word signed English.
- Login and signup, a subscription page with history, a contact form, and the Django admin (contact
  messages and subscriptions can be read there).

## Running it on a Windows computer

1. Double-click `run_windows.bat` and let the installation finish.
2. The browser opens http://127.0.0.1:8000/. Use Google Chrome or Microsoft Edge.
3. Allow the camera (Sign → Speech) and the microphone (Speech → Sign).
4. Create an admin account: in the same folder run `venv\Scripts\python manage.py createsuperuser`.
5. Stop the server with Ctrl+C in its window.

To put it on a website, see [deployment.md](deployment.md). The site must use HTTPS, because browsers only
allow the camera and microphone on secure pages.

## Accuracy

Measured on dictionary videos the system had not seen:

- **Sign → Speech**: about 72% of signs right first time, and the right word is among its top 3 guesses 92%
  of the time. "Calibrate my signs" (record each sign 3 times) makes it much more reliable for that person:
  100% in our simulated tests, still to be confirmed with real users.
- **Speech → Sign**: 98.8% of the content words in 100 everyday test sentences are shown as a real sign, and
  82% of the 3,000 most common English words have one.

These figures come from dictionary videos, not yet from live use or from Deaf users. Signing clearly, facing
the camera, and pausing or lowering the hands after each sign gives the best results.

## Privacy

- **Sign → Speech**: the camera video is processed in the browser and never leaves the device. Calibration
  recordings stay in that browser.
- **Speech → Sign**: in Chrome, Edge and Safari, speech is turned into text by the browser's own service
  (Google, Microsoft or Apple), so the audio is sent to them. In other browsers (Firefox, Brave, Opera ...)
  it is recognised on the device with Whisper and never leaves it. Typing sends nothing. Mention this in GDPR
  statements.

## Known limits

- Sign → Speech knows 44 words; other signs are reported as "not sure" or may be read as a similar word.
- Speech → Sign follows the main BSL word-order rules but is not a full grammar translator. Facial expression
  and use of space, which are part of BSL grammar, cannot be shown with dictionary videos. It plays one video
  per sign, and some regional variants differ.
- Speaking works in every modern browser. Where the browser has no working speech service, on-device
  recognition downloads a speech model the first time (about 200 MB, or 80 MB without WebGPU) and takes about
  a second per sentence on a laptop with a graphics chip, longer on older computers.
- The best way to improve both: record each sign 5 to 10 times with your own signers
  (see [sign-data-pipeline.md](sign-data-pipeline.md#adding-your-own-recordings)).

Sign videos: BSLDict, University of Oxford VGG (CC BY 4.0; video copyright remains with the original owners).
Get the owners' permission or replace them with your own recordings before charging customers.
