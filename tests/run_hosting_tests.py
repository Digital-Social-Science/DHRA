"""Checks for running DHRA on a hosting platform such as Render with a database such as TiDB Cloud.

Covers storing PDFs inside the database (STORAGE_BACKEND=database), the size limit, the health
check, the proxy setting and the encrypted database connection settings. Uses the same test
database as run_tests.py (tests/.env.test). WARNING: it empties the DocumentChunk table.

Optional: set TEST_DB_SSL_CA to the CA certificate of a test server that accepts encrypted
connections, to check that DB_SSL=1 really connects with certificate checking.
"""
import importlib, os, sys, tempfile
from dotenv import load_dotenv
HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(HERE)
load_dotenv(os.path.join(HERE, ".env.test"), override=True)
os.environ["STORAGE_DIR"] = tempfile.mkdtemp(prefix="dhra_store_")
os.environ["STORAGE_BACKEND"] = "database"
os.environ["TRUST_PROXY"] = "1"
os.environ["MAX_DOCUMENT_MB"] = "2"
os.environ.setdefault("SECRET_KEY", "test-secret")
sys.path.insert(0, APP_DIR)
os.chdir(APP_DIR)

import app as A

ok = 0
def check(cond, msg):
    global ok
    if not cond:
        print("FAIL:", msg); sys.exit(1)
    ok += 1

c = A.app.test_client()
check(c.get("/healthz").data == b"ok", "health check answers without the database")
check(type(A.app.wsgi_app).__name__ == "ProxyFix", "proxy headers trusted when TRUST_PROXY=1")
r = c.get("/healthz", headers={"X-Forwarded-Proto": "https"})
check(r.status_code == 200, "https forwarded by the proxy is accepted")

# Pieces: a 2.5 MB document is kept in three 1 MB pieces and read back unchanged.
big = b"%PDF-1.4\n" + os.urandom(int(2.5 * 1024 * 1024))
A._save_to_database(999001, big)
with A.db() as (conn, cur):
    cur.execute("SELECT COUNT(*) AS n FROM DocumentChunk WHERE post_id=999001")
    check(cur.fetchone()["n"] == 3, "large document split into 1 MB pieces")
check(A.load_document({"file_path": "db:999001"}) == big, "document read back byte for byte")
check(A.has_document({"file_path": "db:999001"}), "stored document is found")
# Replacing with a smaller file leaves no stale pieces behind.
A._save_to_database(999001, b"%PDF-1.4 small")
check(A.load_document({"file_path": "db:999001"}) == b"%PDF-1.4 small", "replacement removes old pieces")
with A.db() as (conn, cur):
    cur.execute("DELETE FROM DocumentChunk WHERE post_id=999001")
check(A.load_document({"file_path": "db:999001"}) is None, "missing document reported as missing")
check(not A.has_document({"file_path": "db:999001"}), "missing document not reported as present")

# Size limit (set to 2 MB above).
class R:
    def __init__(self, content): self.status_code, self.content = 200, content
A.requests.get = lambda url, **kw: R(big)
done, msg = A.store_document(999002, "x@y.org", "https://drive.google.com/file/d/BIG/view")
check(not done and "larger than 2 MB" in msg, "documents over the size limit are refused")

# Encrypted connection settings.
os.environ["DB_SSL"] = "1"
os.environ["DB_SSL_CA"] = os.environ.get("TEST_DB_SSL_CA", "/etc/ssl/certs/ca-certificates.crt")
B = importlib.reload(A)
check(B.DB_CONFIG.get("ssl_verify_identity") is True and B.DB_CONFIG.get("ssl_ca"), "DB_SSL=1 turns on certificate checking")
if os.environ.get("TEST_DB_SSL_CA"):
    with B.db() as (conn, cur):
        cur.execute("SHOW SESSION STATUS LIKE 'Ssl_cipher'")
        check(bool(cur.fetchone()["Value"]), "database connection is encrypted")

# The server settings file used by Render is valid.
import runpy
cfg = runpy.run_path(os.path.join(APP_DIR, "gunicorn.conf.py"))
check(cfg["timeout"] >= 300, "web server waits long enough for AI summaries")

print(f"ALL {ok} HOSTING CHECKS PASSED")
