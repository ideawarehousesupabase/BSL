from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import include, path

from .views import health

urlpatterns = [
    path('admin/', admin.site.urls),
    path('health/', health, name='health'),
    path('contact/', include('contact.urls')),
    path('', include('accounts.urls')),
    path('', include('translator.urls')),
]

# In development, also serve sign videos added after the server started.
urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
