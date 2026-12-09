# Deployment

Browsers only allow the camera and microphone on HTTPS pages (or localhost), so the site must be served over
HTTPS. All settings come from environment variables; see [.env.example](../.env.example).

| Variable | Value |
|---|---|
| `DJANGO_SECRET_KEY` | long random string; the site refuses to start without it when debug is off |
| `DJANGO_DEBUG` | `0` on a server |
| `DJANGO_ALLOWED_HOSTS` | your domain(s), comma separated |
| `DJANGO_CSRF_TRUSTED_ORIGINS` | `https://<your domain>` |
| `DJANGO_HTTPS` | `1`: HTTPS redirect, secure cookies, HSTS |
| `DATABASE_URL` | PostgreSQL connection string; without it SQLite is used |
| `AUTO_ADMIN_USERNAME`, `AUTO_ADMIN_PASSWORD` | optional: admin account created on migrate |

## Render + Supabase

1. **Supabase**: create a project in the London region. Under Connect, copy the **Session pooler**
   connection string and put your database password into it. (The "Direct" string needs IPv6, which Render
   does not support.)
2. **Render**: New > Blueprint > choose this repository. `render.yaml` sets up the service (free plan,
   Frankfurt, build, migrations, gunicorn, health check and a random secret key). When asked, enter
   `DATABASE_URL` and the admin login (`AUTO_ADMIN_USERNAME`, `AUTO_ADMIN_PASSWORD`).
3. Open `https://<name>.onrender.com` and test both translation pages. Render's own address is allowed
   automatically.
4. **Keeping it awake**: the free plan sleeps after 15 minutes without visits. Add an UptimeRobot HTTP
   monitor every 5 minutes on `https://<name>.onrender.com/health/`. That page also runs a database query,
   so Supabase's free project is not paused for being unused.
5. **Own domain** (optional): add it under Settings > Custom domains, then set `DJANGO_ALLOWED_HOSTS` and
   `DJANGO_CSRF_TRUSTED_ORIGINS` for it.

The free plan is slow (0.1 CPU, 512 MB memory). Every push to the GitHub repository redeploys the site.

## Any other server

1. Set the variables above (in the server's environment or a `.env` file next to `manage.py`).
2. Install and prepare:
   ```bash
   pip install -r requirements.txt
   python manage.py migrate
   python manage.py createsuperuser
   python manage.py collectstatic
   ```
3. Run a production server behind HTTPS (nginx, Caddy or the host's own HTTPS), for example
   `gunicorn config.wsgi:application` on Linux or `waitress-serve config.wsgi:application` on Windows.
   WhiteNoise serves the static files and the sign videos in `media/` (about 290 MB), so no separate file
   server is needed. Restart after adding videos.
4. Check the configuration: `python manage.py check --deploy`. The HSTS subdomain and preload warnings
   depend on your domain.

SQLite is fine for a demo; use PostgreSQL for real use with many accounts. Back up the database regularly;
everything else is in the repository.
