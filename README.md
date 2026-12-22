# Digital History Research Archive (DHRA)

A web archive for historical records on Bangladesh (Language Movement 1952, Liberation War 1971,
July Revolution 2024). Researchers submit records, expert historians review them, an administrator
publishes them, and the public can browse and search what has been published. A language model can
draft summaries of a record's document; an expert must check and approve a summary before the
public sees it.

## How it works

| Who | What they can do |
|---|---|
| Public (no login) | Browse and search published records (`/archive`), open a record page (`/record/<id>`), download metadata as Dublin Core JSON/CSV |
| Researcher | Register (admin approves the account), submit records, see status and expert comments, revise and resubmit returned records |
| Expert | Review the queue: accept, return with comments, or reject (comments required); generate, edit and approve or reject AI summaries |
| Administrator | Approve accounts, create expert accounts (with field of expertise), publish accepted records, view the activity log, run a file integrity check |

Record status: `0` waiting for review · `1` accepted by expert · `2` returned for revision · `3` rejected · `4` published.

### Documents and integrity
Each submission links to a PDF on Google Drive. The archive downloads its own copy and records its
SHA-256 checksum, size and date. With `STORAGE_BACKEND=disk` (the default) the copy is kept at
`STORAGE_DIR/<email>/<record id>.pdf`; with `STORAGE_BACKEND=database` it is kept inside the database,
in 1 MB pieces (table `DocumentChunk`), for hosts whose disk is wiped on restart. PDFs larger than
`MAX_DOCUMENT_MB` (default 50) are refused.
`/adminDashboard/fixity` recomputes every checksum and reports missing or changed files.

### AI summaries
* Service: Cerebras API, model set by `LLM_MODEL` in `.env` (default `gpt-oss-120b`; Cerebras retired `llama-3.3-70b` in February 2026). The model
  that actually answered is saved with each summary.
* Text comes from the PDF's text layer (pdfminer.six). **There is no OCR**: scanned PDFs are reported
  as unreadable instead of being summarised. Bangla PDFs made with legacy (non-Unicode, e.g. Bijoy)
  fonts also extract as unreadable text.
* Long texts are split into parts of `CHUNK_CHARS` characters (default 6,000). Each part is turned
  into short notes, then the notes are summarised. At most `MAX_CHUNKS` parts (default 12, about
  72,000 characters) are read; the record page says when a summary covers only part of a document.
* One summary per language in `SUMMARY_LANGUAGES` (default English and Bangla), about
  `SUMMARY_WORDS` words (default 150), temperature `LLM_TEMPERATURE` (default 0.2).
* The prompts (`SYSTEM_PROMPT`, `notes_prompt`, `summary_prompt` in `app.py`, version
  `dhra-summary-v2`) tell the model to use only what the document says, keep names and dates as
  written, and not judge whether the document's claims are true.
* Summaries are saved as **drafts**. Only an expert-approved summary appears on the public record
  page, labelled as machine-generated, with the model name and whether the reviewer edited it.
* Document text is sent to Cerebras, a third-party service. Do not use the summary feature for
  documents whose rights holders have not agreed to this.

### Activity log
Logins, failed logins, submissions, resubmissions, review decisions (with comments), summary
generation and review, publication, account approval and integrity checks are written to the
`AuditLog` table with who, when and what. The latest 100 entries show on the admin dashboard.

## Setting up

1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and fill in every value (database, admin login, Cerebras key,
   a random `SECRET_KEY`). **Never commit `.env`.**
3. Start the app (`python app.py` locally, or your host's Python app runner). On start-up it creates
   missing tables and adds missing columns. It never deletes or renames anything, so it is safe on
   the existing database.

### Upgrading from the earlier version
* Existing passwords were stored as plain text. Each user's password is converted to a secure hash
  automatically the next time they log in successfully.
* The submission form now asks for provenance (where the original is held), a rights statement and
  the document's language; existing records have these fields empty until edited.
* Users must now be approved (`confirmation = 1`) to log in. Check that expert accounts are approved.
* Records the experts had accepted earlier (status 1) are **not public until published**: use
  *Publish all* on the admin dashboard.
* The old submission form saved wrong category values (every option was saved as an event name).
  Existing records keep whatever category they have; correct them in the database if needed.
* Existing PDF copies named after the title are still found; new copies are named by record id.

## Putting it online for free
See `DEPLOY_RENDER.md`: step-by-step instructions for Render (website) and TiDB Cloud (database),
with no programming. `render.yaml` sets up the Render service; set `DB_SSL=1` for databases that
need an encrypted connection.

## Backups
`./backup.sh /path/to/backup/folder` saves the database and all stored documents in one dated
archive and keeps the last 30. Run it daily (for example with cron) and copy the archives to separate storage.
With `STORAGE_BACKEND=database`, the documents are part of the database dump.

## Tests
See `tests/README.md`: an end-to-end suite of 67 checks run against a real MySQL/MariaDB test database,
plus `tests/run_hosting_tests.py` for the hosting settings.

## Database
See `schema.sql`. Tables: `Client` (accounts), `Post` (records), `Summary` (AI summaries and their
review), `AuditLog` (activity). With `STORAGE_BACKEND=database` the application also creates
`DocumentChunk`, which holds the PDF copies.
