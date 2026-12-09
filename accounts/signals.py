from django.conf import settings
from django.contrib.auth import get_user_model
from django.db.models.signals import post_migrate
from django.dispatch import receiver


@receiver(post_migrate)
def create_admin_account(sender, **kwargs):
    """Create the admin account after migrate when AUTO_ADMIN_PASSWORD is set (useful on hosts
    without a shell). Otherwise use: python manage.py createsuperuser"""
    if sender.name != 'accounts' or not settings.AUTO_ADMIN_PASSWORD:
        return
    User = get_user_model()
    if not User.objects.filter(username=settings.AUTO_ADMIN_USERNAME).exists():
        User.objects.create_superuser(settings.AUTO_ADMIN_USERNAME, settings.AUTO_ADMIN_EMAIL,
                                      settings.AUTO_ADMIN_PASSWORD)
