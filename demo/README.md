# TelcoGuard public demo

A single web app that shows **how** the project was built and lets people
**try** the result:

| URL | What it is | Why it's served this way |
|---|---|---|
| `/` | Landing page: the project story, results, sample files, things to try | Static ([site/index.html](site/index.html)) |
| `/live/explore/` | Notebook 01, data exploration, with code | Live: it only reads data, so it's safe to share |
| `/notebooks/02…04.html` | Preprocessing, training, evaluation, with code and outputs | **Read-only snapshots.** These notebooks write the split and the models every time they run. Served live, any visitor would retrain the models and could overwrite them while others use the app |
| `/live/insights/` | Notebook 05, the churn tool (score, explain, upload a CSV) | Live |
| `/samples/*.csv` | Four sample files to upload, all held-out test customers | Static |
| `/feedback` | Redirects to your feedback form | Set the `FEEDBACK_URL` environment variable |

Files:

- [build.py](build.py) exports notebooks 02–04 to HTML (which also trains the
  models) and writes the sample CSVs. Output goes to `site/notebooks/`
  (not committed) and `site/samples/` (committed).
- [server.py](server.py) is the Starlette app that serves everything.
- [../Dockerfile](../Dockerfile) builds and runs it in one container, and
  [../render.yaml](../render.yaml) tells Render how to host it.

## Run it on your computer

```bash
.venv/Scripts/python.exe demo/build.py                 # ~2 min
.venv/Scripts/python.exe -m uvicorn demo.server:app --port 7860
```

Open <http://localhost:7860>. Or with Docker:

```bash
docker build -t telcoguard-demo .
docker run --rm -p 7860:7860 telcoguard-demo
```

## Publish it on Render (free)

Render builds the [Dockerfile](../Dockerfile) straight from your GitHub
repository, using the settings in [render.yaml](../render.yaml).

1. **Put the demo on GitHub.** Render deploys a branch of your GitHub
   repository, so the branch it uses must contain `demo/`, `Dockerfile` and
   `render.yaml`. Either merge this work into `main` and push it, or push this
   branch and pick it in step 3.
2. **Sign up** at <https://render.com> with your GitHub account and allow
   Render to see the `telcoguard` repository (a private repository is fine).
3. **Create the service:** in the Render dashboard choose
   **New → Blueprint**, select the `telcoguard` repository and the branch from
   step 1. Render reads `render.yaml` and proposes one free web service named
   `telcoguard-demo`.
4. **Feedback link:** Render asks for `FEEDBACK_URL`. Paste your form link
   (for example `https://forms.gle/...`), or leave it empty and add it later
   under the service's **Environment** tab.
5. **Apply.** The first build takes about 5–10 minutes (installing packages,
   then training the models). When the service shows **Live**, open its
   address, which looks like `https://telcoguard-demo.onrender.com` (Render
   may add a few characters if the name is taken).

Every push to that branch redeploys the demo automatically.

**Free-tier behaviour:**

- The service **sleeps after 15 minutes without visitors**. The next visit
  wakes it, which takes about a minute, so open the link yourself shortly
  before a testing session.
- It has **512 MB of memory**. The demo uses about 200 MB with one visitor,
  and each visitor of a live page gets their own Python session, so it suits
  a few testers at a time, not a crowd. If testers report the page restarting
  or failing to load, upgrade the service to a paid instance in its
  **Settings**.
- Nothing is stored between restarts, which is fine: the demo saves no data.

## Other hosts

The same `Dockerfile` runs on Hugging Face Spaces (Docker Spaces now need a
paid plan), Railway, Fly.io or Google Cloud Run. The app listens on the port
in the `PORT` environment variable (7860 by default) and uses `/healthz` as
its health check. Give the container at least 512 MB of memory, more for
many testers at once. On Cloud Run, keep it to **one instance**, because live
sessions are stored in that instance's memory.

## Privacy

Uploaded files are processed in the visitor's session on the server and are
not saved to disk, but the demo is public. The landing page asks testers to
use the sample files or made-up data, never real customer records.
