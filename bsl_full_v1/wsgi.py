import os
from django.conf import settings
from django.core.wsgi import get_wsgi_application
from whitenoise import WhiteNoise

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'bsl_full_v1.settings')
application = get_wsgi_application()

# The BSL sign clips (media/) are served by WhiteNoise as well, so they still play with DEBUG off and no
# separate web server. Clips added while the server runs need a restart.
application = WhiteNoise(application, root=settings.MEDIA_ROOT, prefix=settings.MEDIA_URL, max_age=86400)
