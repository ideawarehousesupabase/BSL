from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from .models import ContactMessage


class ContactTests(TestCase):
    def test_message_is_saved(self):
        response = self.client.post(reverse('contact'), {'email': 'sam@example.com', 'message': 'Hello'})
        self.assertRedirects(response, reverse('contact'))
        self.assertEqual(ContactMessage.objects.get().email, 'sam@example.com')

    def test_message_from_logged_in_user(self):
        user = get_user_model().objects.create_user('sam', password='blue-kettle-42')
        self.client.force_login(user)
        self.client.post(reverse('contact'), {'message': 'Hello'})
        self.assertEqual(ContactMessage.objects.get().user, user)

    def test_empty_message_is_rejected(self):
        self.client.post(reverse('contact'), {'email': 'sam@example.com', 'message': ''})
        self.assertFalse(ContactMessage.objects.exists())
