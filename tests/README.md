# Automated tests

`run_tests.py` runs the whole application against a real MySQL or MariaDB database and checks
67 behaviours: upgrading a version 1 database (including plain-text passwords), access control and
form protection, submission checks, document storage and SHA-256 values, all review decisions,
AI summary generation and review (with the language model replaced by a stand-in), publication,
search and filters, the file integrity check, the activity log and the Dublin Core export.

**Use an empty test database, never the live one: the seed file drops the DHRA tables.**

```bash
pip install -r requirements.txt reportlab
cp tests/.env.test.example tests/.env.test      # then fill in the test database details
mysql -h HOST -u USER -p TEST_DB < tests/seed.sql
python tests/run_tests.py
```

It prints `ALL 67 CHECKS PASSED` when everything works. To check storage inside the database, run it
again with `STORAGE_BACKEND=database python tests/run_tests.py` (reload `seed.sql` first).

`run_hosting_tests.py` checks the settings for hosting on Render with TiDB Cloud: PDFs stored in the
database in 1 MB pieces, the size limit, the health check, the proxy setting and the encrypted database
connection (set `TEST_DB_SSL_CA` to a test server's CA certificate to check a real encrypted connection).
It prints `ALL 13 HOSTING CHECKS PASSED`.
