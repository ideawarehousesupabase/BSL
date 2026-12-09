from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from .models import Subscription

User = get_user_model()


class SignupTests(TestCase):
    def test_weak_password_is_rejected(self):
        response = self.client.post(reverse('signup'), {'username': 'sam', 'password1': '123', 'password2': '123'})
        self.assertEqual(response.status_code, 200)
        self.assertFalse(User.objects.filter(username='sam').exists())

    def test_signup_creates_account(self):
        data = {'username': 'sam', 'password1': 'blue-kettle-42', 'password2': 'blue-kettle-42'}
        response = self.client.post(reverse('signup'), data)
        self.assertRedirects(response, reverse('login'))
        self.assertTrue(User.objects.filter(username='sam').exists())


class LoginTests(TestCase):
    def setUp(self):
        User.objects.create_user('sam', password='blue-kettle-42')

    def test_login_and_logout(self):
        response = self.client.post(reverse('login'), {'username': 'sam', 'password': 'blue-kettle-42'})
        self.assertRedirects(response, reverse('sign_to_speech'))
        self.assertEqual(self.client.post(reverse('logout')).status_code, 302)
        self.assertNotIn('_auth_user_id', self.client.session)

    def test_logout_needs_post(self):
        self.client.login(username='sam', password='blue-kettle-42')
        self.assertEqual(self.client.get(reverse('logout')).status_code, 405)


class SubscriptionTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user('sam', password='blue-kettle-42')

    def test_requires_login(self):
        response = self.client.get(reverse('subscription'))
        self.assertRedirects(response, f"{reverse('login')}?next={reverse('subscription')}")

    def test_choose_plan(self):
        self.client.force_login(self.user)
        self.client.post(reverse('subscription'), {'plan': 'Pro'})
        self.client.post(reverse('subscription'), {'plan': 'Gold'})
        self.assertEqual(list(self.user.subscriptions.values_list('plan', flat=True)), ['Pro'])
        self.assertEqual(Subscription.objects.count(), 1)
