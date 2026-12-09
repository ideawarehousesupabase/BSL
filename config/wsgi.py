import os

from django.conf import settings
from django.core.wsgi import get_wsgi_application
from whitenoise import WhiteNoise

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')

application = get_wsgi_application()
# Serve the sign videos too, so no separate file server is needed. New videos need a restart.
application = WhiteNoise(application, root=settings.MEDIA_ROOT, prefix=settings.MEDIA_URL, max_age=86400)
