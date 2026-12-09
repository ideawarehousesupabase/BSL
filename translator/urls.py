from django.urls import path

from . import views

urlpatterns = [
    path('', views.sign_to_speech, name='sign_to_speech'),
    path('speech-to-sign/', views.speech_to_sign, name='speech_to_sign'),
]
