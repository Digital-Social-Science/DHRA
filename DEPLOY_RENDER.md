# Putting DHRA online for free: Render + TiDB Cloud

This guide needs no programming. It uses two free services:

- **TiDB Cloud** keeps the database (a free MySQL-compatible database; no credit card).
- **Render** runs the website (free plan; no credit card).

Uploaded PDFs are kept inside the database, because Render's free plan wipes its own disk
whenever the site restarts.

Allow about 30 minutes. Keep a text file open to paste the values you collect.

---

## Part 1: Create the database (TiDB Cloud)

1. Go to <https://tidbcloud.com> and sign up (Google or GitHub sign-in works).
2. Click **Create Resource** (or **Create Cluster**), choose **Starter**, and choose the region
   **Singapore** (closest to Bangladesh). Give it a name such as `dhra` and create it.
3. When it is ready, open it and click **Connect**.
   - Choose **Public** connection.
   - Click **Generate Password** and copy the password now: TiDB shows it only once.
   - Copy the **HOST** (it looks like `gateway01.ap-southeast-1.prod.aws.tidbcloud.com`),
     the **PORT** (`4000`) and the **USERNAME** (it looks like `2aBcDeF.root`).
   - If it asks which IP addresses may connect, allow all, because Render's addresses change.
4. Open **SQL Editor** (in the left menu), type the line below and run it:

   ```sql
   CREATE DATABASE dhra;
   ```

   That is all: DHRA creates its own tables the first time it starts.

You now have four values: HOST, PORT (4000), USERNAME and PASSWORD.

## Part 2: Get a Cerebras API key (for AI summaries)

1. Go to <https://cloud.cerebras.ai> and sign in with the project's account.
2. Open **API Keys** and create a new key. Copy it.
3. Delete the old key that was once visible on GitHub, if it is still there.

The site works without this key; only the AI summary button needs it.

## Part 3: Create the website (Render)

1. Go to <https://render.com> and sign in with **GitHub**.
2. When asked, allow Render to see the **Digital-Social-Science/DHRA** repository.
3. Click **New +** → **Blueprint**, and choose the **DHRA** repository.
   Render reads the file `render.yaml` and fills in almost everything by itself.
4. Render then asks for the values it cannot know. Enter:

   | Setting | What to type |
   |---|---|
   | `DB_HOST` | the HOST from Part 1 |
   | `DB_USER` | the USERNAME from Part 1 (with the part before `.root`) |
   | `DB_PASSWORD` | the PASSWORD from Part 1 |
   | `ADMIN_USERNAME` | a name for the administrator login, e.g. `dhra-admin` |
   | `ADMIN_PASSWORD` | a strong password for the administrator (at least 12 characters) |
   | `CEREBRAS_API_KEY` | the key from Part 2 (or leave it empty for now) |

5. Click **Apply** (or **Deploy Blueprint**). The first build takes about 5 minutes.
6. When it says **Live**, Render shows the address, such as `https://dhra.onrender.com`.

## Part 4: Check that it works

1. Open the address. The home page should appear (the first visit after a quiet period takes
   about a minute, because the free plan sleeps after 15 minutes without visitors).
2. Go to `/adminDashboard` (for example `https://dhra.onrender.com/adminDashboard`) and log in
   with `ADMIN_USERNAME` and `ADMIN_PASSWORD`.
3. Add an expert from the dashboard, register a researcher account, approve it, and submit a
   test record with a Google Drive PDF link shared as "Anyone with the link".
4. In the dashboard, run **Check file integrity**. It should say that all files match.

## Changing a setting later

In Render, open the **dhra** service → **Environment**, change the value and click **Save**.
Render restarts the site by itself.

## Updating the code

When a change is merged into the `main` branch on GitHub, Render builds and publishes it
automatically.

## Good to know

- **Sleeping:** the free site sleeps after 15 minutes without visitors and wakes on the next visit.
- **Free hours:** Render gives 750 free hours a month per account, shared by all free sites in
  that account. If another free site (for example a quiz app) is in the same account, put DHRA in
  a different Render account so they do not run out together.
- **Storage:** TiDB Cloud Starter's free allowance is 5 GB per database, enough for thousands of
  PDFs. DHRA refuses PDFs over 50 MB (setting `MAX_DOCUMENT_MB`).
- **Own domain:** in Render, **Settings** → **Custom Domains** lets you use your own address.
