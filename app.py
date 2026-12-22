"""
Digital History Research Archive (DHRA)

Flask application for submitting, reviewing, publishing and browsing
historical records, with an optional LLM summary that an expert must
check before it is shown to the public.

All passwords, keys and database settings are read from a .env file
(see .env.example). Nothing secret is stored in this file.
"""

import csv
import functools
import hashlib
import io
import json
import logging
import os
import re
import secrets
from contextlib import contextmanager
from datetime import datetime
from urllib.parse import urlparse, parse_qs

import mysql.connector
import requests
from dotenv import load_dotenv
from flask import (Flask, Response, abort, flash, jsonify, redirect,
                   render_template, request, session, url_for)
from pdfminer.high_level import extract_text
from werkzeug.security import check_password_hash, generate_password_hash

load_dotenv()

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
log = logging.getLogger("dhra")

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "0") == "1",
)
if os.environ.get("TRUST_PROXY", "0") == "1":
    # Behind a hosting proxy such as Render's, which handles https.
    from werkzeug.middleware.proxy_fix import ProxyFix
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
if not os.environ.get("SECRET_KEY"):
    log.warning("SECRET_KEY is not set in .env: logins will reset whenever the app restarts.")

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

DB_CONFIG = {
    "host": os.environ.get("DB_HOST", "localhost").strip(),
    "port": int(os.environ.get("DB_PORT", "3306")),
    "user": os.environ.get("DB_USER", "root").strip(),
    "password": os.environ.get("DB_PASSWORD", "").strip(),
    "database": os.environ.get("DB_NAME", "dhra"),
    "charset": "utf8mb4",
    "use_unicode": True,
}
if os.environ.get("DB_SSL", "0") == "1":
    # Encrypted connection, required by hosted databases such as TiDB Cloud.
    _ca = os.environ.get("DB_SSL_CA") or next(
        (p for p in ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt",
                     "/etc/ssl/cert.pem") if os.path.exists(p)), None)
    if _ca:
        DB_CONFIG.update(ssl_ca=_ca, ssl_verify_cert=True, ssl_verify_identity=True)
    else:
        DB_CONFIG.update(ssl_disabled=False)

# Spaces or line breaks pasted around these values in a hosting dashboard are ignored.
ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "").strip()
ADMIN_PASSWORD_HASH = os.environ.get("ADMIN_PASSWORD_HASH", "").strip()
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "").strip()

CEREBRAS_API_KEY = os.environ.get("CEREBRAS_API_KEY", "")
CEREBRAS_BASE_URL = os.environ.get("CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1/")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-oss-120b")   # empty = pick from the service's list
LLM_REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT", "low")  # used only by reasoning models (gpt-oss)
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "4000"))
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.2"))
SUMMARY_LANGUAGES = [x.strip() for x in os.environ.get("SUMMARY_LANGUAGES", "en,bn").split(",") if x.strip()]
SUMMARY_WORDS = int(os.environ.get("SUMMARY_WORDS", "150"))
CHUNK_CHARS = int(os.environ.get("CHUNK_CHARS", "6000"))
MAX_CHUNKS = int(os.environ.get("MAX_CHUNKS", "12"))
PROMPT_VERSION = "dhra-summary-v2"

STORAGE_DIR = os.environ.get("STORAGE_DIR", "researchers")
# "disk" keeps archived PDFs in STORAGE_DIR; "database" keeps them inside the database, for hosts
# whose disk is wiped on restart (such as Render's free plan).
STORAGE_BACKEND = os.environ.get("STORAGE_BACKEND", "disk").strip().lower()
if STORAGE_BACKEND not in ("disk", "database"):
    STORAGE_BACKEND = "disk"
DOC_CHUNK_BYTES = 1024 * 1024          # stored in 1 MB pieces, below every host's row-size limit
MAX_DOCUMENT_MB = int(os.environ.get("MAX_DOCUMENT_MB", "50"))

# Post status codes. 0-2 keep their old meaning so existing records still work.
PENDING, ACCEPTED, RETURNED, REJECTED, PUBLISHED = 0, 1, 2, 3, 4
STATUS_LABELS = {
    PENDING: "Waiting for expert review",
    ACCEPTED: "Accepted by expert, waiting for publication",
    RETURNED: "Returned to researcher for revision",
    REJECTED: "Rejected",
    PUBLISHED: "Published",
}

# Stored value -> label shown on screen. Stored values are kept as they were.
EVENTS = {
    "Language Movement": "Language Movement (1952)",
    "Liberation Movement": "Liberation War (1971)",
    "Monsoon Revolution": "July Revolution (2024)",
}
CATEGORIES = [
    "Manuscripts", "Photographs and Videos", "Newspaper Archives", "Oral Histories",
    "Historical Essays and Analyses", "Maps and Cartography", "Government Documents",
    "Artifacts Documentation", "Art and Music", "Folklore and Oral Traditions",
    "Database Records", "Geospatial Data", "Personal Accounts", "Social Media Archives",
    "Thematic Collections", "Timeline Data", "Bibliographies",
]
LANG_NAMES = {"en": "English", "bn": "Bangla"}
DOC_LANGUAGES = ["Bangla", "English", "Urdu", "Other"]
RIGHTS = [
    "Public domain",
    "Contributor's own work",
    "Published with the rights holder's permission",
    "Rights status unknown; shown for research and education",
]
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

@contextmanager
def db(dictionary=True):
    conn = mysql.connector.connect(**DB_CONFIG)
    cur = conn.cursor(dictionary=dictionary)
    try:
        yield conn, cur
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


def _columns(cur, table):
    cur.execute("""SELECT COLUMN_NAME, CHARACTER_MAXIMUM_LENGTH FROM information_schema.COLUMNS
                   WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = %s""", (table,))
    return {r["COLUMN_NAME"].lower(): r["CHARACTER_MAXIMUM_LENGTH"] for r in cur.fetchall()}


def ensure_schema():
    """Create missing tables and add missing columns. Never drops or renames anything."""
    with db() as (conn, cur):
        cur.execute("""CREATE TABLE IF NOT EXISTS Client (
            id INT AUTO_INCREMENT PRIMARY KEY,
            name VARCHAR(255), affiliation VARCHAR(255),
            email VARCHAR(255) NOT NULL, password VARCHAR(255) NOT NULL,
            role VARCHAR(20) NOT NULL, confirmation TINYINT NOT NULL DEFAULT 0
        ) DEFAULT CHARSET=utf8mb4""")
        cur.execute("""CREATE TABLE IF NOT EXISTS Post (
            id INT AUTO_INCREMENT PRIMARY KEY,
            email VARCHAR(255), category VARCHAR(255), type VARCHAR(255), title VARCHAR(500),
            startDate VARCHAR(50), endDate VARCHAR(50), location VARCHAR(500),
            mLink TEXT, dLink TEXT, abstract TEXT, coAuthors TEXT, reference TEXT,
            confirmation TINYINT NOT NULL DEFAULT 0, r_comments TEXT
        ) DEFAULT CHARSET=utf8mb4""")
        cur.execute("""CREATE TABLE IF NOT EXISTS AuditLog (
            id INT AUTO_INCREMENT PRIMARY KEY,
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            actor_email VARCHAR(255), actor_role VARCHAR(20),
            action VARCHAR(50) NOT NULL, target_type VARCHAR(20), target_id VARCHAR(50),
            detail TEXT,
            INDEX (target_type, target_id), INDEX (created_at)
        ) DEFAULT CHARSET=utf8mb4""")
        cur.execute("""CREATE TABLE IF NOT EXISTS Summary (
            id INT AUTO_INCREMENT PRIMARY KEY,
            post_id INT NOT NULL, language VARCHAR(5) NOT NULL,
            summary_text TEXT NOT NULL,
            status VARCHAR(10) NOT NULL DEFAULT 'draft',
            model VARCHAR(100), prompt_version VARCHAR(50),
            source_chars INT, chunks_used INT, chunks_total INT,
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            reviewed_by VARCHAR(255), reviewed_at DATETIME, edited_by_reviewer TINYINT NOT NULL DEFAULT 0,
            INDEX (post_id)
        ) DEFAULT CHARSET=utf8mb4""")

        if STORAGE_BACKEND == "database":
            # Only needed when PDFs are kept in the database (hosting option).
            cur.execute("""CREATE TABLE IF NOT EXISTS DocumentChunk (
                post_id INT NOT NULL, seq INT NOT NULL,
                data MEDIUMBLOB NOT NULL,
                PRIMARY KEY (post_id, seq)
            )""")

        client = _columns(cur, "Client")
        if "expertise" not in client:
            cur.execute("ALTER TABLE Client ADD COLUMN expertise VARCHAR(500) NULL")
        if "created_at" not in client:
            cur.execute("ALTER TABLE Client ADD COLUMN created_at DATETIME NULL")
        if (client.get("password") or 255) < 255:
            # Password hashes are longer than plain passwords.
            cur.execute("ALTER TABLE Client MODIFY password VARCHAR(255) NOT NULL")

        post = _columns(cur, "Post")
        extra = {
            "r_comments": "TEXT NULL",
            "created_at": "DATETIME NULL",
            "updated_at": "DATETIME NULL",
            "reviewed_by": "VARCHAR(255) NULL",
            "reviewed_at": "DATETIME NULL",
            "published_by": "VARCHAR(255) NULL",
            "published_at": "DATETIME NULL",
            "file_path": "VARCHAR(500) NULL",
            "file_sha256": "CHAR(64) NULL",
            "file_size": "BIGINT NULL",
            "file_saved_at": "DATETIME NULL",
            "provenance": "TEXT NULL",
            "rights": "VARCHAR(255) NULL",
            "doc_language": "VARCHAR(50) NULL",
        }
        for col, ddl in extra.items():
            if col.lower() not in post:
                cur.execute(f"ALTER TABLE Post ADD COLUMN {col} {ddl}")
    log.info("Database schema checked.")


def audit(action, target_type=None, target_id=None, detail=None, actor=None):
    actor = actor or current_user() or {}
    try:
        with db() as (conn, cur):
            cur.execute("""INSERT INTO AuditLog (actor_email, actor_role, action, target_type, target_id, detail)
                           VALUES (%s, %s, %s, %s, %s, %s)""",
                        (actor.get("email"), actor.get("role"), action, target_type,
                         None if target_id is None else str(target_id),
                         None if detail is None else (detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False))))
    except Exception as e:  # the action itself has already happened; never fail it because of the log
        log.error(f"Audit log write failed: {e}")


def get_post(post_id):
    with db() as (conn, cur):
        cur.execute("SELECT * FROM Post WHERE id = %s", (post_id,))
        return cur.fetchone()


# ---------------------------------------------------------------------------
# Login, roles and form protection
# ---------------------------------------------------------------------------

def current_user():
    return session.get("user")


def login_required(*roles):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            user = current_user()
            if not user:
                if request.path.startswith(("/api/", "/summary/", "/get_")):
                    return jsonify({"error": "Please log in."}), 401
                return redirect(url_for("admin_dashboard_login" if "admin" in roles else "login"))
            if roles and user.get("role") not in roles:
                if request.path.startswith(("/api/", "/summary/", "/get_")):
                    return jsonify({"error": "Not allowed for your role."}), 403
                abort(403)
            return fn(*a, **kw)
        return wrapper
    return deco


def csrf_token():
    if "csrf" not in session:
        session["csrf"] = secrets.token_urlsafe(32)
    return session["csrf"]


@app.before_request
def check_csrf():
    if request.method == "POST":
        sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
        if not sent or not secrets.compare_digest(sent, session.get("csrf", "")):
            if request.is_json or request.headers.get("X-CSRF-Token") is not None:
                return jsonify({"error": "Your session expired. Please reload the page."}), 400
            flash("Your session expired. Please try again.", "warning")
            return redirect(request.path if request.path in ("/login", "/register", "/adminDashboard") else url_for("index"))


@app.context_processor
def template_helpers():
    return {
        "csrf_token": csrf_token,
        "user": current_user(),
        "STATUS_LABELS": STATUS_LABELS,
        "EVENTS": EVENTS,
        "CATEGORIES": CATEGORIES,
        "LANG_NAMES": LANG_NAMES,
        "DOC_LANGUAGES": DOC_LANGUAGES,
        "RIGHTS": RIGHTS,
        "record_id": lambda pid: f"DHRA-{int(pid):06d}",
    }


def password_ok(stored, given):
    """Checks hashed passwords; also accepts old plain-text ones so they can be upgraded."""
    if not stored:
        return False, False
    if stored.startswith(("pbkdf2:", "scrypt:")):
        return check_password_hash(stored, given), False
    return secrets.compare_digest(stored.encode(), given.encode()), True


# ---------------------------------------------------------------------------
# Document storage (local copy + SHA-256 fixity value)
# ---------------------------------------------------------------------------

def drive_file_id(link):
    if not link:
        return None
    parsed = urlparse(link)
    if "drive.google.com" not in (parsed.netloc or "") and "docs.google.com" not in (parsed.netloc or ""):
        return None
    fid = parse_qs(parsed.query).get("id", [None])[0]
    if not fid:
        m = re.search(r"/d/([A-Za-z0-9_-]+)", parsed.path)
        fid = m.group(1) if m else None
    return fid if fid and re.fullmatch(r"[A-Za-z0-9_-]+", fid) else None


def drive_preview_link(link):
    fid = drive_file_id(link)
    return f"https://drive.google.com/file/d/{fid}/preview" if fid else None


def user_folder(email):
    if not EMAIL_RE.match(email or "") or ".." in email:
        raise ValueError("Unsafe email for a folder name")
    return os.path.join(STORAGE_DIR, email)


DB_PREFIX = "db:"


def _save_to_database(post_id, data):
    """Replaces the stored copy of a record's PDF with new bytes, in 1 MB pieces."""
    with db() as (conn, cur):
        cur.execute("DELETE FROM DocumentChunk WHERE post_id=%s", (post_id,))
    for seq, start in enumerate(range(0, len(data), DOC_CHUNK_BYTES)):
        with db() as (conn, cur):   # one piece per transaction keeps each write small
            cur.execute("INSERT INTO DocumentChunk (post_id, seq, data) VALUES (%s, %s, %s)",
                        (post_id, seq, data[start:start + DOC_CHUNK_BYTES]))


def _load_from_database(post_id):
    with db(dictionary=False) as (conn, cur):
        cur.execute("SELECT data FROM DocumentChunk WHERE post_id=%s ORDER BY seq", (post_id,))
        parts = [bytes(r[0]) for r in cur.fetchall()]
    return b"".join(parts) if parts else None


def store_document(post_id, email, drive_link):
    """Downloads the PDF from Google Drive, keeps a copy and records its SHA-256."""
    fid = drive_file_id(drive_link)
    if not fid:
        return False, "The document link is not a Google Drive file link."
    url = f"https://drive.google.com/uc?export=download&id={fid}"
    try:
        r = requests.get(url, timeout=60)
        data = r.content
        if not data.startswith(b"%PDF"):
            # Large files show a "can't scan for viruses" page first.
            r = requests.get(url + "&confirm=t", timeout=120)
            data = r.content
        if r.status_code != 200 or not data.startswith(b"%PDF"):
            return False, "Could not download a PDF from that link. Check that it is a PDF shared with 'Anyone with the link'."
        if len(data) > MAX_DOCUMENT_MB * 1024 * 1024:
            return False, f"The PDF is larger than {MAX_DOCUMENT_MB} MB, the limit for this archive."
        if STORAGE_BACKEND == "database":
            _save_to_database(post_id, data)
            location = f"{DB_PREFIX}{int(post_id)}"
        else:
            folder = user_folder(email)
            os.makedirs(folder, exist_ok=True)
            location = os.path.join(folder, f"{int(post_id)}.pdf")
            with open(location, "wb") as f:
                f.write(data)
        digest = hashlib.sha256(data).hexdigest()
        with db() as (conn, cur):
            cur.execute("""UPDATE Post SET file_path=%s, file_sha256=%s, file_size=%s, file_saved_at=%s
                           WHERE id=%s""", (location, digest, len(data), datetime.now(), post_id))
        audit("document_stored", "post", post_id, {"sha256": digest, "bytes": len(data),
                                                     "storage": STORAGE_BACKEND})
        return True, None
    except Exception as e:
        log.error(f"Document download failed for post {post_id}: {e}")
        return False, "Could not download the document."


def _legacy_path(post):
    # Files saved by the earlier version were named after the title.
    try:
        old = os.path.join(user_folder(post["email"]), f"{post['title']}.pdf")
        if os.path.abspath(old).startswith(os.path.abspath(STORAGE_DIR)) and os.path.exists(old):
            return old
    except (ValueError, TypeError):
        pass
    return None


def load_document(post):
    """Returns the archived PDF's bytes, wherever it is kept, or None if there is no copy."""
    loc = post.get("file_path") or ""
    if loc.startswith(DB_PREFIX):
        return _load_from_database(int(loc[len(DB_PREFIX):]))
    path = loc if loc and os.path.exists(loc) else _legacy_path(post)
    if path:
        with open(path, "rb") as f:
            return f.read()
    return None


def has_document(post):
    loc = post.get("file_path") or ""
    if loc.startswith(DB_PREFIX):
        with db() as (conn, cur):
            cur.execute("SELECT 1 FROM DocumentChunk WHERE post_id=%s LIMIT 1", (int(loc[len(DB_PREFIX):]),))
            return cur.fetchone() is not None
    return bool((loc and os.path.exists(loc)) or _legacy_path(post))


# ---------------------------------------------------------------------------
# LLM summaries
# ---------------------------------------------------------------------------

def extract_pdf_text(data):
    try:
        text = extract_text(io.BytesIO(data)).replace("\x00", "")
    except Exception as e:
        log.error(f"PDF text extraction failed: {e}")
        return None, "The PDF could not be read (damaged or password-protected)."
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) < 200:
        return None, ("The PDF has no readable text layer. It is probably a scanned image; "
                      "this version does not run OCR, so no summary can be made.")
    return text, None


def split_chunks(text, size):
    parts, cur = [], ""
    for para in text.split("\n\n"):
        while len(para) > size:
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(para[:size])
            para = para[size:]
        if len(cur) + len(para) + 2 > size and cur:
            parts.append(cur)
            cur = para
        else:
            cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        parts.append(cur)
    return parts


GROUNDING_RULES = (
    "Rules: Use only information stated in the document. Do not add facts, names, dates, numbers, "
    "places or interpretations that are not in the text. Keep names, dates and places as they are "
    "written in the document. Do not judge whether the document's claims are true; report what the "
    "document says. If part of the text is garbled or unclear, say so instead of guessing."
)
SYSTEM_PROMPT = ("You help historians and archivists by summarising historical documents faithfully. "
                 + GROUNDING_RULES)


def notes_prompt(chunk, n, total):
    return (f"This is part {n} of {total} of a historical document. List the main points of this part "
            "in English as short bullet notes: what the document says, who is named, which dates, "
            f"places and events are mentioned.\n{GROUNDING_RULES}\n\nTEXT:\n{chunk}")


def summary_prompt(material, lang, is_notes):
    language = "Bangla (Bengali script)" if lang == "bn" else "English"
    source = "the notes below, which were taken from the document" if is_notes else "the document below"
    return (f"Write a summary of about {SUMMARY_WORDS} words in {language}, based only on {source}. "
            "Say what kind of document it is if that is clear, what it reports, and the main people, "
            f"places and dates it mentions. Plain prose, no headings.\n{GROUNDING_RULES}\n\n"
            f"{'NOTES' if is_notes else 'DOCUMENT'}:\n{material}")


def call_llm(prompt):
    if not CEREBRAS_API_KEY:
        raise RuntimeError("The AI service is not configured (CEREBRAS_API_KEY is missing in .env).")
    headers = {"Authorization": f"Bearer {CEREBRAS_API_KEY}", "Content-Type": "application/json"}
    model = LLM_MODEL
    if not model:
        r = requests.get(f"{CEREBRAS_BASE_URL}models", headers=headers, timeout=15)
        available = [m["id"] for m in r.json().get("data", [])]
        for pref in ("gpt-oss-120b", "llama-3.3-70b"):
            if pref in available:
                model = pref
                break
        model = model or (available[0] if available else None)
        if not model:
            raise RuntimeError("The AI service returned no models.")
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": prompt}],
        "temperature": LLM_TEMPERATURE,
        "max_tokens": LLM_MAX_TOKENS,  # reasoning models need room to think before answering
        "stream": False,
    }
    if model.startswith("gpt-oss") and LLM_REASONING_EFFORT:
        payload["reasoning_effort"] = LLM_REASONING_EFFORT
    r = requests.post(f"{CEREBRAS_BASE_URL}chat/completions", headers=headers, timeout=180, json=payload)
    if r.status_code != 200:
        raise RuntimeError(f"The AI service returned an error ({r.status_code}).")
    body = r.json()
    text = body.get("choices", [{}])[0].get("message", {}).get("content", "") or ""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    text = text.strip()
    if not text:
        raise RuntimeError("The AI service returned an empty answer (try a larger LLM_MAX_TOKENS).")
    return text, body.get("model", model)


def trim_words(text, limit):
    """Shortens an over-long answer at a sentence end instead of mid-sentence."""
    words = text.split()
    if len(words) <= limit:
        return text
    cut = " ".join(words[:limit])
    m = re.search(r"^(.*[.!?\u0964])", cut, flags=re.S)
    return m.group(1) if m else cut


def summarise_document(text, languages):
    chunks = split_chunks(text, CHUNK_CHARS)
    used = chunks[:MAX_CHUNKS]
    model = None
    if len(used) == 1:
        material, is_notes = used[0], False
    else:
        notes = []
        for i, chunk in enumerate(used, 1):
            note, model = call_llm(notes_prompt(chunk, i, len(used)))
            notes.append(note)
        material, is_notes = "\n\n".join(notes), True
    results = {}
    for lang in languages:
        out, model = call_llm(summary_prompt(material, lang, is_notes))
        results[lang] = trim_words(out, int(SUMMARY_WORDS * 1.3))
    meta = {"model": model, "chunks_used": len(used), "chunks_total": len(chunks),
            "source_chars": sum(len(c) for c in used)}
    return results, meta


# ---------------------------------------------------------------------------
# Public pages
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    counts = {}
    try:
        with db() as (conn, cur):
            cur.execute("SELECT type, COUNT(*) AS n FROM Post WHERE confirmation=%s GROUP BY type", (PUBLISHED,))
            counts = {r["type"]: r["n"] for r in cur.fetchall()}
    except Exception as e:
        log.error(f"Count query failed: {e}")
    return render_template("home.html", counts=counts)


def _archive_query(args):
    where, vals = ["confirmation = %s"], [PUBLISHED]
    q = (args.get("q") or "").strip()
    if q:
        like = f"%{q}%"
        where.append("(title LIKE %s OR abstract LIKE %s OR location LIKE %s OR coAuthors LIKE %s OR reference LIKE %s)")
        vals += [like] * 5
    if args.get("event") in EVENTS:
        where.append("type = %s")
        vals.append(args["event"])
    if args.get("category") in CATEGORIES:
        where.append("category = %s")
        vals.append(args["category"])
    return " AND ".join(where), vals


@app.route("/archive")
def archive():
    page = max(1, request.args.get("page", 1, type=int))
    per = 20
    where, vals = _archive_query(request.args)
    with db() as (conn, cur):
        cur.execute(f"SELECT COUNT(*) AS n FROM Post WHERE {where}", vals)
        total = cur.fetchone()["n"]
        cur.execute(f"""SELECT id, title, type, category, startDate, endDate, location, abstract
                        FROM Post WHERE {where} ORDER BY startDate, id LIMIT %s OFFSET %s""",
                    vals + [per, (page - 1) * per])
        rows = cur.fetchall()
    return render_template("archive.html", rows=rows, total=total, page=page,
                           pages=max(1, -(-total // per)), args=request.args)


@app.route("/record/<int:post_id>")
def record(post_id):
    post = get_post(post_id)
    u = current_user()
    if not post or (post["confirmation"] != PUBLISHED and not u):
        abort(404)
    if post["confirmation"] != PUBLISHED and u["role"] == "researcher" and u["email"] != post["email"]:
        abort(404)
    with db() as (conn, cur):
        cur.execute("""SELECT * FROM Summary WHERE post_id=%s AND status='approved' ORDER BY language""", (post_id,))
        summaries = cur.fetchall()
    return render_template("record.html", post=post, summaries=summaries,
                           preview=drive_preview_link(post.get("dLink")),
                           now=datetime.now())


DC_FIELDS = ["identifier", "title", "contributor", "subject", "type", "description", "language",
             "coverage_temporal", "coverage_spatial", "source", "provenance", "rights", "relation",
             "date_published", "publisher"]


def _dublin_core(row):
    return {
        "identifier": url_for("record", post_id=row["id"], _external=True),
        "title": row["title"],
        "contributor": row.get("coAuthors") or "",
        "subject": EVENTS.get(row["type"], row["type"]),
        "type": row.get("category") or "",
        "description": row.get("abstract") or "",
        "coverage_temporal": "/".join(x for x in [row.get("startDate"), row.get("endDate")] if x),
        "coverage_spatial": row.get("location") or "",
        "language": row.get("doc_language") or "",
        "source": row.get("dLink") or "",
        "provenance": row.get("provenance") or "",
        "rights": row.get("rights") or "",
        "relation": row.get("reference") or "",
        "date_published": row["published_at"].isoformat() if row.get("published_at") else "",
        "publisher": "Digital History Research Archive",
    }


@app.route("/export/dublin-core.<fmt>")
def export_dc(fmt):
    with db() as (conn, cur):
        cur.execute("SELECT * FROM Post WHERE confirmation=%s ORDER BY id", (PUBLISHED,))
        rows = [_dublin_core(r) for r in cur.fetchall()]
    if fmt == "json":
        return Response(json.dumps(rows, ensure_ascii=False, indent=2), mimetype="application/json")
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=DC_FIELDS)
        w.writeheader()
        w.writerows(rows)
        return Response("\ufeff" + buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=dhra-dublin-core.csv"})
    abort(404)


# ---------------------------------------------------------------------------
# Accounts
# ---------------------------------------------------------------------------

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""
        role = request.form.get("role")
        if role not in ("researcher", "expert"):
            return render_template("login.html", message="Please choose a role.")
        with db() as (conn, cur):
            cur.execute("SELECT * FROM Client WHERE email=%s AND role=%s", (email, role))
            account = cur.fetchone()
        ok, legacy = password_ok(account["password"], password) if account else (False, False)
        if not ok:
            audit("login_failed", "user", email, {"role": role}, actor={"email": email, "role": role})
            return render_template("login.html", message="Invalid email, password or role.")
        if int(account.get("confirmation") or 0) != 1:
            return render_template("login.html", message="Your account is waiting for approval by the administrator.")
        if legacy:
            with db() as (conn, cur):
                cur.execute("UPDATE Client SET password=%s WHERE email=%s AND role=%s",
                            (generate_password_hash(password), email, role))
        session.clear()
        session["user"] = {"email": account["email"], "role": role, "name": account.get("name")}
        csrf_token()
        audit("login", "user", email)
        return redirect(url_for("researcher_home" if role == "researcher" else "expert_home"))
    return render_template("login.html")


@app.route("/logout")
def logout():
    u = current_user()
    if u:
        audit("logout", "user", u["email"])
    session.clear()
    return redirect(url_for("index"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        affiliation = (request.form.get("affiliation") or "").strip()
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""
        if password != request.form.get("confirm_password"):
            flash("Passwords do not match.", "danger")
            return redirect(url_for("register"))
        if not EMAIL_RE.match(email):
            flash("Please enter a valid email address.", "danger")
            return redirect(url_for("register"))
        if len(password) < 8:
            flash("Please use a password of at least 8 characters.", "danger")
            return redirect(url_for("register"))
        with db() as (conn, cur):
            cur.execute("SELECT 1 FROM Client WHERE email=%s AND role='researcher'", (email,))
            if cur.fetchone():
                flash("An account with this email already exists.", "danger")
                return redirect(url_for("register"))
            cur.execute("""INSERT INTO Client (name, affiliation, email, password, role, confirmation, created_at)
                           VALUES (%s, %s, %s, %s, 'researcher', 0, %s)""",
                        (name, affiliation, email, generate_password_hash(password), datetime.now()))
        os.makedirs(user_folder(email), exist_ok=True)
        audit("register", "user", email, actor={"email": email, "role": "researcher"})
        return render_template("login.html",
                               message="Registered. You can log in after the administrator approves your account.")
    return render_template("register.html")


# ---------------------------------------------------------------------------
# Researcher
# ---------------------------------------------------------------------------

def _my_profile():
    u = current_user()
    with db() as (conn, cur):
        cur.execute("SELECT name, affiliation, email, role, expertise FROM Client WHERE email=%s AND role=%s",
                    (u["email"], u["role"]))
        return cur.fetchone()


@app.route("/researcher")
@login_required("researcher")
def researcher_home():
    with db() as (conn, cur):
        cur.execute("SELECT * FROM Post WHERE email=%s ORDER BY id DESC", (current_user()["email"],))
        posts = cur.fetchall()
    return render_template("researcher.html", profile=_my_profile(), posts=posts)


def _post_fields(form, prefix=""):
    g = lambda k: (form.get(prefix + k) or "").strip()
    return {
        "type": g("field"), "category": g("category"), "title": g("title"),
        "startDate": g("start_date"), "endDate": g("end_date"), "location": g("location"),
        "mLink": g("multimedia_drive_link"), "dLink": g("document_drive_link"),
        "abstract": g("abstract"), "coAuthors": g("co_authors"), "reference": g("references"),
        "provenance": g("provenance"), "rights": g("rights"), "doc_language": g("doc_language"),
    }


def _validate(f):
    if f["type"] not in EVENTS:
        return "Please choose a historical event."
    if f["category"] not in CATEGORIES:
        return "Please choose a category."
    if not f["title"] or not f["abstract"]:
        return "Title and abstract are required."
    if not f["provenance"]:
        return "Please say where the original is held or how it was obtained."
    if f["rights"] not in RIGHTS:
        return "Please choose a rights statement."
    if f["doc_language"] not in DOC_LANGUAGES:
        return "Please choose the document's language."
    if not drive_file_id(f["dLink"]):
        return "Please give a Google Drive link to the PDF document."
    return None


@app.route("/createPost", methods=["POST"])
@login_required("researcher")
def createPost():
    f = _post_fields(request.form)
    err = _validate(f)
    if err:
        flash(err, "danger")
        return redirect(url_for("researcher_home"))
    email = current_user()["email"]
    now = datetime.now()
    with db() as (conn, cur):
        cur.execute("""INSERT INTO Post (email, category, type, title, startDate, endDate, location, mLink, dLink,
                                         abstract, coAuthors, reference, provenance, rights, doc_language,
                                         confirmation, created_at, updated_at)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    (email, f["category"], f["type"], f["title"], f["startDate"], f["endDate"], f["location"],
                     f["mLink"], f["dLink"], f["abstract"], f["coAuthors"], f["reference"], f["provenance"],
                     f["rights"], f["doc_language"], PENDING, now, now))
        post_id = cur.lastrowid
    audit("submit", "post", post_id, {"title": f["title"]})
    ok, msg = store_document(post_id, email, f["dLink"])
    flash("Submitted for expert review." if ok else f"Submitted, but the document copy failed: {msg}",
          "success" if ok else "warning")
    return redirect(url_for("researcher_home"))


@app.route("/resubmit_article", methods=["POST"])
@login_required("researcher")
def resubmit_article():
    post_id = request.form.get("mid", type=int)
    post = get_post(post_id)
    if not post or post["email"] != current_user()["email"]:
        abort(404)
    if post["confirmation"] != RETURNED:
        flash("Only articles returned for revision can be resubmitted.", "warning")
        return redirect(url_for("researcher_home"))
    f = _post_fields(request.form)
    f["type"], f["category"] = f["type"] or post["type"], f["category"] or post["category"]
    err = _validate(f)
    if err:
        flash(err, "danger")
        return redirect(url_for("researcher_home"))
    with db() as (conn, cur):
        cur.execute("""UPDATE Post SET category=%s, title=%s, startDate=%s, endDate=%s, location=%s, mLink=%s,
                       dLink=%s, abstract=%s, coAuthors=%s, reference=%s, provenance=%s, rights=%s,
                       doc_language=%s, confirmation=%s, updated_at=%s WHERE id=%s""",
                    (f["category"], f["title"], f["startDate"], f["endDate"], f["location"], f["mLink"],
                     f["dLink"], f["abstract"], f["coAuthors"], f["reference"], f["provenance"], f["rights"],
                     f["doc_language"], PENDING, datetime.now(), post_id))
        # The document may have changed, so earlier AI summaries no longer apply.
        cur.execute("DELETE FROM Summary WHERE post_id=%s AND status <> 'approved'", (post_id,))
        cur.execute("UPDATE Summary SET status='outdated' WHERE post_id=%s AND status='approved'", (post_id,))
    audit("resubmit", "post", post_id)
    store_document(post_id, post["email"], f["dLink"])
    flash("Resubmitted for expert review.", "success")
    return redirect(url_for("researcher_home"))


@app.route("/get_post_details/<int:post_id>")
@login_required("researcher", "expert", "admin")
def get_post_details(post_id):
    post = get_post(post_id)
    u = current_user()
    if not post or (u["role"] == "researcher" and post["email"] != u["email"]):
        return jsonify({"error": "Post not found."}), 404
    data = {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in post.items() if k != "file_path"}
    data["status_label"] = STATUS_LABELS.get(post["confirmation"], "?")
    data["event_label"] = EVENTS.get(post["type"], post["type"])
    data["preview"] = drive_preview_link(post.get("dLink"))
    data["has_local_copy"] = has_document(post)
    return jsonify(data)


# ---------------------------------------------------------------------------
# Expert
# ---------------------------------------------------------------------------

@app.route("/expert")
@login_required("expert")
def expert_home():
    with db() as (conn, cur):
        cur.execute("""SELECT id, title, type, category, email, confirmation, updated_at FROM Post
                       WHERE confirmation=%s ORDER BY id""", (PENDING,))
        queue = cur.fetchall()
        cur.execute("""SELECT id, title, type, confirmation, reviewed_by, reviewed_at FROM Post
                       WHERE confirmation IN (%s,%s,%s,%s) ORDER BY reviewed_at DESC, id DESC LIMIT 300""",
                    (ACCEPTED, RETURNED, REJECTED, PUBLISHED))
        reviewed = cur.fetchall()
    return render_template("expert.html", profile=_my_profile(), queue=queue, reviewed=reviewed)


def _decide(post_id, status, comment, action):
    post = get_post(post_id)
    if not post:
        abort(404)
    if post["confirmation"] != PENDING:
        flash("This article is no longer waiting for review.", "warning")
        return redirect(url_for("expert_home"))
    with db() as (conn, cur):
        cur.execute("""UPDATE Post SET confirmation=%s, r_comments=%s, reviewed_by=%s, reviewed_at=%s, updated_at=%s
                       WHERE id=%s""",
                    (status, comment or post.get("r_comments"), current_user()["email"], datetime.now(),
                     datetime.now(), post_id))
    audit(action, "post", post_id, {"comment": comment} if comment else None)
    flash(f"Article {post_id}: {STATUS_LABELS[status].lower()}.", "success")
    return redirect(url_for("expert_home"))


@app.route("/accept_article", methods=["POST"])
@login_required("expert")
def accept_article():
    return _decide(request.form.get("mid", type=int), ACCEPTED, (request.form.get("comments") or "").strip(), "accept")


@app.route("/return_article", methods=["POST"])
@login_required("expert")
def return_article():
    comment = (request.form.get("comments") or "").strip()
    if not comment:
        flash("Please write comments for the researcher when returning an article.", "danger")
        return redirect(url_for("expert_home"))
    return _decide(request.form.get("rid", type=int), RETURNED, comment, "return")


@app.route("/reject_article", methods=["POST"])
@login_required("expert")
def reject_article():
    comment = (request.form.get("comments") or "").strip()
    if not comment:
        flash("Please give the reason for rejection.", "danger")
        return redirect(url_for("expert_home"))
    return _decide(request.form.get("rid", type=int), REJECTED, comment, "reject")


@app.route("/summary/<int:post_id>")
@login_required("expert", "admin")
def list_summaries(post_id):
    with db() as (conn, cur):
        cur.execute("SELECT * FROM Summary WHERE post_id=%s ORDER BY created_at DESC, id DESC", (post_id,))
        rows = cur.fetchall()
    for r in rows:
        for k in ("created_at", "reviewed_at"):
            if r.get(k):
                r[k] = r[k].isoformat(sep=" ", timespec="minutes")
    return jsonify(rows)


@app.route("/summary/<int:post_id>/generate", methods=["POST"])
@login_required("expert")
def generate_summary(post_id):
    post = get_post(post_id)
    if not post:
        return jsonify({"error": "Post not found."}), 404
    data = load_document(post)
    if data is None:
        ok, msg = store_document(post_id, post["email"], post.get("dLink"))
        post = get_post(post_id)
        data = load_document(post) if ok else None
        if data is None:
            return jsonify({"error": msg or "No stored copy of the document."}), 404
    text, err = extract_pdf_text(data)
    if not text:
        return jsonify({"error": err}), 422
    try:
        results, meta = summarise_document(text, SUMMARY_LANGUAGES)
    except Exception as e:
        log.error(f"Summary failed for post {post_id}: {e}")
        return jsonify({"error": str(e) if isinstance(e, RuntimeError) else "The AI service did not respond."}), 502
    with db() as (conn, cur):
        cur.execute("DELETE FROM Summary WHERE post_id=%s AND status='draft'", (post_id,))
        for lang, txt in results.items():
            cur.execute("""INSERT INTO Summary (post_id, language, summary_text, status, model, prompt_version,
                                                source_chars, chunks_used, chunks_total)
                           VALUES (%s,%s,%s,'draft',%s,%s,%s,%s,%s)""",
                        (post_id, lang, txt, meta["model"], PROMPT_VERSION, meta["source_chars"],
                         meta["chunks_used"], meta["chunks_total"]))
    audit("summary_generated", "post", post_id, meta)
    return jsonify({"success": True, "meta": meta})


@app.route("/summary/review/<int:summary_id>", methods=["POST"])
@login_required("expert")
def review_summary(summary_id):
    data = request.get_json(silent=True) or request.form
    action = data.get("action")
    with db() as (conn, cur):
        cur.execute("SELECT * FROM Summary WHERE id=%s", (summary_id,))
        s = cur.fetchone()
        if not s:
            return jsonify({"error": "Summary not found."}), 404
        if action == "approve":
            new_text = (data.get("text") or "").strip() or s["summary_text"]
            edited = 1 if new_text != s["summary_text"] else 0
            # Only one approved summary per language and record.
            cur.execute("""UPDATE Summary SET status='replaced' WHERE post_id=%s AND language=%s
                           AND status='approved'""", (s["post_id"], s["language"]))
            cur.execute("""UPDATE Summary SET summary_text=%s, status='approved', reviewed_by=%s, reviewed_at=%s,
                           edited_by_reviewer=%s WHERE id=%s""",
                        (new_text, current_user()["email"], datetime.now(), edited, summary_id))
        elif action == "reject":
            cur.execute("""UPDATE Summary SET status='rejected', reviewed_by=%s, reviewed_at=%s WHERE id=%s""",
                        (current_user()["email"], datetime.now(), summary_id))
        else:
            return jsonify({"error": "Unknown action."}), 400
    audit(f"summary_{action}d", "summary", summary_id, {"post_id": s["post_id"], "language": s["language"]})
    return jsonify({"success": True})


# ---------------------------------------------------------------------------
# Administrator
# ---------------------------------------------------------------------------

def admin_password_ok(username, password):
    if not ADMIN_USERNAME or not (ADMIN_PASSWORD_HASH or ADMIN_PASSWORD):
        return False
    # The Admin ID is not case-sensitive; the password is.
    if not secrets.compare_digest((username or "").strip().lower().encode(), ADMIN_USERNAME.lower().encode()):
        return False
    password = (password or "").strip()
    if ADMIN_PASSWORD_HASH:
        return check_password_hash(ADMIN_PASSWORD_HASH, password)
    return secrets.compare_digest(password.encode(), ADMIN_PASSWORD.encode())


@app.route("/adminDashboard", methods=["GET", "POST"])
def admin_dashboard_login():
    if request.method == "POST":
        admin_id = request.form.get("admin_id")
        if admin_password_ok(admin_id, request.form.get("password")):
            session.clear()
            session["user"] = {"email": admin_id, "role": "admin", "name": "Administrator"}
            csrf_token()
            audit("login", "admin", admin_id)
            return redirect(url_for("admin_dashboard"))
        audit("login_failed", "admin", admin_id, actor={"email": admin_id, "role": "admin"})
        message = "Invalid credentials." if ADMIN_USERNAME else "Admin login is not set up (see .env)."
        return render_template("admin_login.html", message=message)
    return render_template("admin_login.html")


@app.route("/adminDashboard/home")
@login_required("admin")
def admin_dashboard():
    with db() as (conn, cur):
        cur.execute("SELECT name, affiliation, email, role FROM Client WHERE confirmation = 0 ORDER BY email")
        users = cur.fetchall()
        cur.execute("""SELECT name, affiliation, email, expertise FROM Client
                       WHERE role='expert' ORDER BY name""")
        experts = cur.fetchall()
        cur.execute("""SELECT id, email, type, category, title, reviewed_by, reviewed_at FROM Post
                       WHERE confirmation = %s ORDER BY id""", (ACCEPTED,))
        posts = cur.fetchall()
        cur.execute("SELECT confirmation, COUNT(*) AS n FROM Post GROUP BY confirmation")
        counts = {STATUS_LABELS.get(r["confirmation"], str(r["confirmation"])): r["n"] for r in cur.fetchall()}
        cur.execute("SELECT * FROM AuditLog ORDER BY id DESC LIMIT 100")
        logs = cur.fetchall()
    return render_template("dashboard.html", users=users, experts=experts, posts=posts, counts=counts, logs=logs)


@app.route("/adminDashboard/approve_user", methods=["POST"])
@login_required("admin")
def approve_user():
    email, role = request.form.get("user_email"), request.form.get("user_role")
    with db() as (conn, cur):
        cur.execute("UPDATE Client SET confirmation = 1 WHERE email = %s AND role = %s", (email, role))
    audit("approve_user", "user", email, {"role": role})
    flash(f"Approved {email} ({role}).", "success")
    return redirect(url_for("admin_dashboard"))


@app.route("/adminDashboard/add_expert", methods=["POST"])
@login_required("admin")
def add_expert():
    f = {k: (request.form.get(k) or "").strip() for k in ("name", "affiliation", "email", "expertise", "password")}
    if not EMAIL_RE.match(f["email"]) or len(f["password"]) < 8 or not f["name"]:
        flash("Name, a valid email and a password of at least 8 characters are required.", "danger")
        return redirect(url_for("admin_dashboard"))
    with db() as (conn, cur):
        cur.execute("SELECT 1 FROM Client WHERE email=%s AND role='expert'", (f["email"],))
        if cur.fetchone():
            flash("An expert account with this email already exists.", "danger")
            return redirect(url_for("admin_dashboard"))
        cur.execute("""INSERT INTO Client (name, affiliation, email, password, role, confirmation, expertise, created_at)
                       VALUES (%s,%s,%s,%s,'expert',1,%s,%s)""",
                    (f["name"], f["affiliation"], f["email"], generate_password_hash(f["password"]),
                     f["expertise"], datetime.now()))
    audit("add_expert", "user", f["email"], {"expertise": f["expertise"]})
    flash(f"Expert account created for {f['email']}.", "success")
    return redirect(url_for("admin_dashboard"))


def _publish(ids):
    now, who = datetime.now(), current_user()["email"]
    done = 0
    with db() as (conn, cur):
        for pid in ids:
            cur.execute("""UPDATE Post SET confirmation=%s, published_by=%s, published_at=%s, updated_at=%s
                           WHERE id=%s AND confirmation=%s""", (PUBLISHED, who, now, now, pid, ACCEPTED))
            done += cur.rowcount
    for pid in ids:
        audit("publish", "post", pid)
    return done


@app.route("/adminDashboard/publish", methods=["POST"])
@login_required("admin")
def publish_post():
    n = _publish([request.form.get("post_id", type=int)])
    flash("Published." if n else "Nothing to publish.", "success" if n else "warning")
    return redirect(url_for("admin_dashboard"))


@app.route("/adminDashboard/publish_all", methods=["POST"])
@login_required("admin")
def publish_all():
    with db() as (conn, cur):
        cur.execute("SELECT id FROM Post WHERE confirmation=%s", (ACCEPTED,))
        ids = [r["id"] for r in cur.fetchall()]
    n = _publish(ids)
    flash(f"Published {n} accepted article(s).", "success")
    return redirect(url_for("admin_dashboard"))


@app.route("/adminDashboard/fixity")
@login_required("admin")
def fixity_check():
    """Recomputes SHA-256 of every stored document and compares it with the recorded value."""
    with db() as (conn, cur):
        cur.execute("""SELECT id, title, email, file_path, file_sha256 FROM Post
                       WHERE file_sha256 IS NOT NULL ORDER BY id""")
        rows = cur.fetchall()
    report = []
    for r in rows:
        data = load_document(r)
        if data is None:
            state = "missing"
        else:
            state = "ok" if hashlib.sha256(data).hexdigest() == r["file_sha256"] else "changed"
        report.append({"id": r["id"], "title": r["title"], "state": state})
    bad = [x for x in report if x["state"] != "ok"]
    audit("fixity_check", "archive", None, {"checked": len(report), "problems": len(bad)})
    return render_template("fixity.html", report=report, bad=bad)


@app.route("/healthz")
def healthz():
    """For the hosting platform's health check; does not touch the database."""
    return "ok", 200


@app.errorhandler(403)
def forbidden(e):
    return render_template("message.html", title="Not allowed",
                           text="Your account does not have access to this page."), 403


@app.errorhandler(404)
def not_found(e):
    return render_template("message.html", title="Not found", text="This page or record does not exist."), 404


try:
    ensure_schema()
except Exception as e:
    log.error(f"Could not check the database schema at start-up: {e}")


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5001")),
            debug=os.environ.get("FLASK_DEBUG", "0") == "1")
