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
- [../Dockerfile](../Dockerfile) builds and runs it in one container.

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

## Publish it on Hugging Face Spaces (free)

1. Create a Space at <https://huggingface.co/new-space>: choose **Docker** →
   **Blank**, and the free **CPU basic** hardware. Pick *Public*, or *Private*
   if only invited testers should see it.
2. Copy the project into the Space repository and use the Space README:

   ```bash
   git clone https://huggingface.co/spaces/<your-username>/<space-name> ../telcoguard-space
   git archive HEAD | tar -x -C ../telcoguard-space
   cp demo/SPACE_README.md ../telcoguard-space/README.md
   cd ../telcoguard-space
   git add -A && git commit -m "Deploy TelcoGuard demo" && git push
   ```

   Hugging Face needs a `README.md` with its settings block at the top of the
   Space repository. [SPACE_README.md](SPACE_README.md) is that file, so the
   project's own README stays unchanged.
3. The Space builds the image (about 5 minutes: installing packages, then
   training) and then shows the landing page.
4. Optional: in the Space's **Settings → Variables**, add `FEEDBACK_URL`
   (for example a Google Form or Microsoft Forms link). The "Give feedback"
   button then leads there.

To update the demo later, repeat step 2 and push again.

**Free-tier behaviour:** the Space sleeps after a period with no visitors and
takes a minute or so to wake on the next visit. Each visitor to a live page
gets their own Python session, so several testers can use it at once.

## Other hosts

The same `Dockerfile` runs on Render, Railway, Fly.io or Google Cloud Run.
Give the container **at least 1 GB of memory** (each live visitor's session
holds pandas, scikit-learn and the model), expose port **7860**, and use
`/healthz` as the health check. On Cloud Run, keep it to **one instance**,
because live sessions are stored in that instance's memory.

## Privacy

Uploaded files are processed in the visitor's session on the server and are
not saved to disk, but the demo is public. The landing page asks testers to
use the sample files or made-up data, never real customer records.
