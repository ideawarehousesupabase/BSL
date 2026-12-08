GESTUREFLOW BSL TRANSLATOR — CLIENT GUIDE

WHAT IT DOES
- Sign -> Speech: sign in front of the camera; recognised signs are shown and spoken in a British English voice,
  and can be built into sentences. 44 BSL words (listed on the page under "Signs I can recognise", each with an
  example video) plus 8 demo gestures: Hello (wave), Three, Four, Peace, Help, Good job, No, Love.
- Speech -> Sign: speak (or type) English; it is shown as British Sign Language video clips. 4,195 signs,
  including 630 whole phrases such as "Where does it hurt?" and "Do you need an interpreter?". Names and words
  without a clip are fingerspelled. "BSL word order" (on by default) follows BSL grammar: time words first,
  question words and "not" last; switch it off for word-by-word signed English.
- Login, Signup, Logout; Subscription page and history; Contact Us form; Django admin.

RUN ON A WINDOWS COMPUTER
1. Double-click RUN_WINDOWS.bat and let installation and setup finish.
2. The browser opens http://127.0.0.1:8000/ — use Google Chrome or Microsoft Edge.
3. Allow the camera (Sign -> Speech) and microphone (Speech -> Sign).
4. Admin account: in the same folder run   venv\Scripts\python manage.py createsuperuser
5. Stop the server: press Ctrl+C in its window.
To put it on a website, see "Deploying on a server" in README.txt (HTTPS is required for camera and microphone).

ACCURACY (measured on dictionary videos the system had not seen)
- Sign -> Speech: about 72% of signs right first time; the right word is in its top 3 guesses 92% of the time.
  "Calibrate my signs" (record each sign 3 times) makes it much more reliable for that person: 100% in our
  simulated tests, still to be confirmed with real users.
- Speech -> Sign: 98.8% of everyday words in our 100 test sentences are shown as a real sign; 82% of the 3,000
  most common English words have one.
- These numbers come from dictionary videos, not yet from live camera and microphone use or Deaf users.
  Signing clearly, facing the camera, and pausing or lowering the hands after each sign helps.

PRIVACY
- Sign -> Speech: the camera video is processed in the browser and never leaves the device. Calibration
  recordings stay in that browser.
- Speech -> Sign: speech is turned into text by the browser's own speech service (Google for Chrome, Microsoft
  for Edge), so the audio is sent to them. Typing instead sends nothing. Mention this in GDPR statements.

KNOWN LIMITS
- Sign -> Speech knows 44 words; other signs are reported as "not sure" or may be read as a similar word.
- Speech -> Sign follows the main BSL word-order rules but is not a full grammar translator, and plays one
  dictionary clip per sign (some regional variants differ).
- Speech recognition works only in Chrome and Edge, and needs the internet (a VPN or firewall can block it).
- The best way to improve both: record each sign 5-10 times with your own signers (README_DATA.md, section 4).

Sign videos: BSLDict, University of Oxford VGG (CC BY 4.0; video copyright remains with the original owners).
