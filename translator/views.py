from django.shortcuts import render


def sign_to_speech(request):
    return render(request, 'translator/sign_to_speech.html')


def speech_to_sign(request):
    return render(request, 'translator/speech_to_sign.html')
