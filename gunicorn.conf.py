# Settings for the gunicorn web server (used on Render: start command "gunicorn app:app").
import os

bind = f"0.0.0.0:{os.environ.get('PORT', '10000')}"
# One process with several threads fits the 512 MB of Render's free plan.
workers = int(os.environ.get("WEB_WORKERS", "1"))
threads = int(os.environ.get("WEB_THREADS", "4"))
# AI summaries of long documents can take a few minutes.
timeout = int(os.environ.get("WEB_TIMEOUT", "300"))
accesslog = "-"
