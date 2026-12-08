@echo off
title GestureFlow BSL Translator
if not exist venv py -m venv venv
call venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
rem Local settings for this computer (debug on, random secret key); a server uses its own, see env.example
if not exist .env python -c "import secrets; open('.env','w').write('DJANGO_DEBUG=1\nDJANGO_SECRET_KEY=' + secrets.token_urlsafe(50) + '\n')"
python manage.py migrate
start http://127.0.0.1:8000/
python manage.py runserver
pause
