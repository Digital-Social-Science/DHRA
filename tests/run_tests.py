"""End-to-end test of the DHRA app against a real MySQL/MariaDB database.

Google Drive and the language model are replaced by stand-ins, so no network access or API key
is needed. See tests/README.md for how to run it. WARNING: it empties the test database.
"""
import io, os, re, sys, shutil, json, tempfile
from dotenv import load_dotenv
HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(HERE)
load_dotenv(os.path.join(HERE, ".env.test"), override=True)
os.environ["STORAGE_DIR"] = tempfile.mkdtemp(prefix="dhra_store_")
# Set STORAGE_BACKEND=database before running to test storage inside the database.
os.environ.setdefault("ADMIN_USERNAME", "Admin"); os.environ.setdefault("ADMIN_PASSWORD", "adminpass99")
os.environ.setdefault("CEREBRAS_API_KEY", "fake"); os.environ.setdefault("LLM_MODEL", "gpt-oss-120b")
os.environ.setdefault("SECRET_KEY", "test-secret")
sys.path.insert(0, APP_DIR)
os.chdir(APP_DIR)

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

def make_pdf(paragraphs=40):
    buf = io.BytesIO(); c = canvas.Canvas(buf, pagesize=A4); y = 800
    for i in range(paragraphs):
        for line in [f"Paragraph {i}: On 26 March 1971 the declaration was read at Kalurghat in Chittagong.",
                     "Witnesses named Abdul Karim and Rahima Begum describe the events in the town.", ""]:
            c.drawString(40, y, line); y -= 16
            if y < 60: c.showPage(); y = 800
    c.save(); return buf.getvalue()

PDF = make_pdf()
SCANNED = io.BytesIO(); _c = canvas.Canvas(SCANNED); _c.rect(10, 10, 100, 100); _c.save(); SCANNED = SCANNED.getvalue()

import requests
class R:
    def __init__(self, status=200, content=b"", js=None): self.status_code, self.content, self._js = status, content, js
    def json(self): return self._js
calls = []
def fake_get(url, **kw):
    if "drive.google.com" in url:
        return R(200, SCANNED if "SCANNED" in url else PDF)
    raise AssertionError("unexpected GET " + url)
def fake_post(url, **kw):
    calls.append(kw["json"])
    prompt = kw["json"]["messages"][-1]["content"]
    if "Bangla" in prompt: txt = "এটি ১৯৭১ সালের ঘটনার একটি দলিল। " * 5
    elif "bullet notes" in prompt: txt = "- declaration read 26 March 1971 at Kalurghat"
    else: txt = ("This document reports that a declaration was read on 26 March 1971 at Kalurghat. " * 30)
    return R(200, js={"model": kw["json"]["model"], "choices": [{"message": {"content": "<think>x</think>" + txt}}]})
requests.get, requests.post = fake_get, fake_post

import app as A
A.requests.get, A.requests.post = fake_get, fake_post
app = A.app; app.testing = True

ok = 0
def check(cond, msg):
    global ok
    if not cond: print("FAIL:", msg); sys.exit(1)
    ok += 1

def token(c):
    html = c.get("/login").get_data(as_text=True)
    return re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)

# --- schema upgrade on legacy DB
with A.db() as (conn, cur):
    cur.execute("SELECT CHARACTER_MAXIMUM_LENGTH AS n FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='Client' AND COLUMN_NAME='password'")
    check(cur.fetchone()["n"] == 255, "password column widened")
    cur.execute("SHOW TABLES"); tables = {list(r.values())[0].lower() for r in cur.fetchall()}
    check({"auditlog", "summary"} <= tables, "new tables created")
A.ensure_schema()  # running twice must be harmless
check(True, "schema check idempotent")

c = app.test_client()
# --- public pages
check(c.get("/").status_code == 200, "home")
check("0 published" in c.get("/archive").get_data(as_text=True), "archive empty before publication")
check(c.get("/record/1").status_code == 404, "unpublished record hidden from public")
check(c.get("/adminDashboard/home").status_code == 302, "admin dashboard needs login")
check(c.get("/expert").status_code == 302, "expert page needs login")
check(c.post("/accept_article", data={"mid": 3}).status_code == 302, "POST without CSRF rejected")
with A.db() as (conn, cur):
    cur.execute("SELECT confirmation FROM Post WHERE id=3"); check(cur.fetchone()["confirmation"] == 0, "no change without CSRF")

# --- legacy plain password login upgrades to hash; unapproved blocked
t = token(c)
r = c.post("/login", data={"csrf_token": t, "email": "wait@x.org", "password": "waitpass1", "role": "researcher"})
check("waiting for approval" in r.get_data(as_text=True), "unapproved account blocked")
r = c.post("/login", data={"csrf_token": t, "email": "old@x.org", "password": "wrong", "role": "researcher"})
check("Invalid" in r.get_data(as_text=True), "wrong password refused")
r = c.post("/login", data={"csrf_token": t, "email": "old@x.org", "password": "oldpass12", "role": "researcher"})
check(r.status_code == 302 and r.location.endswith("/researcher"), "legacy login works")
with A.db() as (conn, cur):
    cur.execute("SELECT password FROM Client WHERE email='old@x.org'")
    check(cur.fetchone()["password"].startswith(("scrypt:", "pbkdf2:")), "password upgraded to hash")
t = token(c)
check(c.get("/researcher").status_code == 200, "researcher page")
check(c.get("/expert").status_code == 403, "researcher cannot open expert page")

# --- submission with validation
bad = c.post("/createPost", data={"csrf_token": t, "field": "Liberation Movement", "category": "Manuscripts", "title": "x",
                                  "abstract": "y", "document_drive_link": "https://evil.example/file.pdf"}, follow_redirects=True)
check("Google Drive link" in bad.get_data(as_text=True) or "Provenance" in bad.get_data(as_text=True) or "original is held" in bad.get_data(as_text=True), "incomplete submission refused")
r = c.post("/createPost", data={"csrf_token": t, "field": "Liberation Movement", "category": "Newspaper Archives",
                                "title": "../../etc/passwd", "start_date": "1971-03-26", "location": "Chittagong",
                                "document_drive_link": "https://drive.google.com/file/d/NEW1/view?usp=sharing",
                                "abstract": "Declaration at Kalurghat.", "co_authors": "A. Karim", "references": "Archive box 4",
                                "provenance": "District archive, box 4", "rights": "Public domain", "doc_language": "English"},
           follow_redirects=True)
check("Submitted for expert review" in r.get_data(as_text=True), "submission stored")
with A.db() as (conn, cur):
    cur.execute("SELECT * FROM Post ORDER BY id DESC LIMIT 1"); p = cur.fetchone()
new_id = p["id"]
if A.STORAGE_BACKEND == "database":
    check(p["file_path"] == f"db:{new_id}" and A.load_document(p) == PDF, "PDF saved in the database by id, not title")
else:
    check(p["file_path"].endswith(f"/{new_id}.pdf") and os.path.exists(p["file_path"]), "PDF saved by id, not title")
check(p["category"] == "Newspaper Archives", "category saved correctly")
check(len(p["file_sha256"]) == 64, "SHA-256 recorded")
check(c.get(f"/get_post_details/{new_id}").status_code == 200, "owner sees details")
c.get("/logout")

# --- expert
t = token(c)
c.post("/login", data={"csrf_token": t, "email": "exp@x.org", "password": "exppass12", "role": "expert"})
t = token(c)
check(f"DHRA-{new_id:06d}" in c.get("/expert").get_data(as_text=True), "expert queue shows new record")
r = c.post(f"/summary/{new_id}/generate", headers={"X-CSRF-Token": t})
d = r.get_json(); check(d.get("success"), f"summary generated {d}")
check(d["meta"]["chunks_total"] > 1, "long document split into parts")
check(any("bullet notes" in x["messages"][-1]["content"] for x in calls), "parts summarised first")
check(all(x["model"] == "gpt-oss-120b" and x.get("reasoning_effort") == "low" for x in calls), "fixed model used")
rows = c.get(f"/summary/{new_id}").get_json()
check({r["language"] for r in rows} == {"en", "bn"} and all(r["status"] == "draft" for r in rows), "draft summaries in en+bn")
en = [r for r in rows if r["language"] == "en"][0]
check(len(en["summary_text"].split()) <= 195 and en["summary_text"].endswith("."), "long output trimmed at sentence end")
check("<think>" not in en["summary_text"], "thinking text removed")
check(c.post(f"/summary/review/{en['id']}", json={"action": "approve", "text": "Edited summary."},
             headers={"X-CSRF-Token": t}).get_json()["success"], "approve with edit")
# scanned pdf refused clearly
with A.db() as (conn, cur):
    cur.execute("INSERT INTO Post (email,type,category,title,dLink,abstract,confirmation) VALUES ('old@x.org','Language Movement','Manuscripts','Scan','https://drive.google.com/file/d/SCANNED/view','a',0)")
    scan_id = cur.lastrowid
r = c.post(f"/summary/{scan_id}/generate", headers={"X-CSRF-Token": t})
check(r.status_code == 422 and "OCR" in r.get_json()["error"], "scanned PDF reported, not summarised")
# decisions
r = c.post("/return_article", data={"csrf_token": t, "rid": 3, "comments": ""}, follow_redirects=True)
check("Please write comments" in r.get_data(as_text=True), "return needs comment")
c.post("/return_article", data={"csrf_token": t, "rid": 3, "comments": "Please add the source archive."})
c.post("/reject_article", data={"csrf_token": t, "rid": scan_id, "comments": "Not legible."})
c.post("/accept_article", data={"csrf_token": t, "mid": new_id})
with A.db() as (conn, cur):
    cur.execute("SELECT id, confirmation, reviewed_by FROM Post WHERE id IN (3,%s,%s)", (new_id, scan_id))
    st = {r["id"]: r for r in cur.fetchall()}
check(st[3]["confirmation"] == 2 and st[scan_id]["confirmation"] == 3 and st[new_id]["confirmation"] == 1, "decisions saved")
check(st[new_id]["reviewed_by"] == "exp@x.org", "reviewer recorded")
c.get("/logout")

# --- researcher resubmits returned record
t = token(c)
c.post("/login", data={"csrf_token": t, "email": "old@x.org", "password": "oldpass12", "role": "researcher"}); t = token(c)
r = c.post("/resubmit_article", data={"csrf_token": t, "mid": 3, "field": "Monsoon Revolution", "category": "Personal Accounts",
         "title": "Pending one (revised)", "start_date": "2024-07-16", "location": "Rangpur", "abstract": "revised",
         "provenance": "Own photograph", "rights": "Contributor's own work", "doc_language": "Bangla",
         "document_drive_link": "https://drive.google.com/file/d/GHI789/view"}, follow_redirects=True)
check("Resubmitted" in r.get_data(as_text=True), "resubmission")
check(c.post("/resubmit_article", data={"csrf_token": t, "mid": new_id}, follow_redirects=True).status_code == 200, "cannot resubmit accepted (handled)")
c.get("/logout")

# --- admin
t = token(c)
r = c.post("/adminDashboard", data={"csrf_token": t, "admin_id": "Admin", "password": "incorrect"})
check("Invalid" in r.get_data(as_text=True), "old hard-coded admin password no longer works")
c.post("/adminDashboard", data={"csrf_token": t, "admin_id": "Admin", "password": "adminpass99"}); t = token(c)
html = c.get("/adminDashboard/home").get_data(as_text=True)
check("wait@x.org" in html and "Old accepted record" in html, "dashboard lists pending users and accepted posts")
c.post("/adminDashboard/approve_user", data={"csrf_token": t, "user_email": "wait@x.org", "user_role": "researcher"})
c.post("/adminDashboard/add_expert", data={"csrf_token": t, "name": "Dr Historian", "affiliation": "DU", "email": "h@du.ac.bd",
                                           "expertise": "Liberation War history", "password": "longpassword"})
c.post("/adminDashboard/publish", data={"csrf_token": t, "post_id": new_id})
c.post("/adminDashboard/publish_all", data={"csrf_token": t})
html = c.get("/adminDashboard/fixity").get_data(as_text=True)
check("All files match" in html, "fixity check passes")
if A.STORAGE_BACKEND == "database":
    with A.db() as (conn, cur):
        cur.execute("UPDATE DocumentChunk SET data=CONCAT(data, 'tamper') WHERE post_id=%s AND seq=0", (new_id,))
else:
    with open(p["file_path"], "ab") as f: f.write(b"tamper")
check("problem" in c.get("/adminDashboard/fixity").get_data(as_text=True), "fixity check detects a changed file")
html = c.get("/adminDashboard/home").get_data(as_text=True)
for action in ["login", "submit", "summary_generated", "summary_approved", "accept", "return", "reject", "publish", "approve_user", "add_expert", "fixity_check", "document_stored"]:
    check(f">{action}<" in html, f"audit log has {action}")
c.get("/logout")

# --- public archive after publication
pub = c.get("/archive").get_data(as_text=True)
check("3 published records" in pub, "three records published")
check("ভাষা আন্দোলনের দলিল" in pub, "Bangla title shown")
check("Kalurghat" in c.get("/archive?q=Kalurghat").get_data(as_text=True), "search works")
check("1 published record" in c.get("/archive?event=Language+Movement").get_data(as_text=True), "event filter")
check("1 published record" in c.get("/archive?category=Newspaper+Archives").get_data(as_text=True), "category filter")
rec = c.get(f"/record/{new_id}").get_data(as_text=True)
check("District archive, box 4" in rec and "Public domain" in rec, "provenance and rights shown")
check("Edited summary." in rec and "Machine-generated" in rec and "gpt-oss-120b" in rec, "record shows approved, labelled summary")
check("এটি ১৯৭১" not in rec, "unapproved Bangla draft not public")
check("&lt;" not in rec.split("<title>")[0], "page renders")
check("../../etc/passwd" in rec and not os.path.exists("/etc/passwd.pdf"), "odd titles are just text")
dc = c.get("/export/dublin-core.json").get_json()
check(len(dc) == 3 and dc[0]["identifier"].startswith("http"), "Dublin Core export")
check(any(d["rights"] == "Public domain" and d["language"] == "English" for d in dc), "rights and language exported")
check(c.get("/export/dublin-core.csv").status_code == 200, "CSV export")
check("old@x.org" not in json.dumps(dc), "export has no submitter emails")
print(f"ALL {ok} CHECKS PASSED")
