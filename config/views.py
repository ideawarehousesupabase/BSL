from django.db import connection
from django.http import HttpResponse


def health(request):
    """Uptime check. Runs a query so an idle hosted database is not paused."""
    with connection.cursor() as cursor:
        cursor.execute('SELECT 1')
    return HttpResponse('ok', content_type='text/plain')
