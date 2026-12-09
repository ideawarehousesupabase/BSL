from django.conf import settings
from django.db import models


class Subscription(models.Model):
    class Plan(models.TextChoices):
        FREE = 'Free', 'Free'
        PRO = 'Pro', 'Pro (£5)'
        ENTERPRISE = 'Enterprise', 'Enterprise (£10)'

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name='subscriptions')
    plan = models.CharField(max_length=32, choices=Plan.choices, default=Plan.FREE)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f'{self.user} - {self.plan} ({self.created_at:%Y-%m-%d %H:%M})'
