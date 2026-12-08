from django.conf import settings
from django.contrib.auth.models import User
from django.db.models.signals import post_migrate
from django.dispatch import receiver

@receiver(post_migrate)
def create_default_admin(sender, **kwargs):
    """Create the admin account on migrate, only when AUTO_ADMIN_PASSWORD is set (there is no default password).
    Otherwise create one with: python manage.py createsuperuser"""
    if sender.name != 'demo':
        return
    username = getattr(settings, "AUTO_ADMIN_USERNAME", "admin")
    email = getattr(settings, "AUTO_ADMIN_EMAIL", "admin@example.com")
    password = getattr(settings, "AUTO_ADMIN_PASSWORD", "")
    if not password:
        return
    if not User.objects.filter(username=username).exists():
        try:
            User.objects.create_superuser(username=username, email=email, password=password)
            print(f"[demo] Created admin account: {username}")
        except Exception as e:
            print("[demo] Admin create error:", e)
