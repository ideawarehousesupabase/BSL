from django.test import TestCase
from django.urls import reverse


class PageTests(TestCase):
    def test_translator_pages_load(self):
        for name in ('sign_to_speech', 'speech_to_sign'):
            with self.subTest(page=name):
                self.assertEqual(self.client.get(reverse(name)).status_code, 200)

    def test_health_check(self):
        response = self.client.get(reverse('health'))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b'ok')
