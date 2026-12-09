from django.conf import settings
from django.db import models


class ContactMessage(models.Model):
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True)
    email = models.EmailField(blank=True)
    message = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        sender = self.user or self.email or 'anonymous'
        return f'Message from {sender} ({self.created_at:%Y-%m-%d %H:%M})'
