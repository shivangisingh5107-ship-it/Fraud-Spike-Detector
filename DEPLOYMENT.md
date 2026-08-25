# Deployment Guide

You don't strictly need a live deployment for the buildathon submission —
a working local demo recorded in your pitch video is enough. But a live
link is a nice extra if you have time. Two free/cheap options below.

## Option A: Streamlit Community Cloud (easiest, for the dashboard)

1. Push your repo to GitHub (public).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click "New app", select your repo, branch `main`, and set the main
   file path to `src/dashboard.py`.
4. Streamlit Cloud installs from `requirements.txt` automatically.
5. **Important:** the dashboard currently loads models/data with relative
   paths (`../models/...`, `../data/...`) assuming it's run from `src/`.
   Streamlit Cloud runs from the repo root, so either:
   - Set the app's "Main file path" to `src/dashboard.py` (Streamlit
     Cloud then runs it with `src/` as the working directory automatically), or
   - If you hit path errors, change the paths in `dashboard.py` to be
     relative to the repo root instead (`models/...`, `data/...`) and
     adjust the other scripts to match.
6. Commit your trained `.pkl` files in `models/` and the generated CSVs
   in `data/` so the cloud app doesn't need to retrain on startup
   (retraining on every cold start is slow and unnecessary for a demo).

## Option B: Render.com (for the FastAPI service)

1. Push your repo to GitHub (public).
2. Go to https://render.com, sign in with GitHub, click "New Web Service".
3. Connect your repo.
4. Settings:
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `cd src && uvicorn api:app --host 0.0.0.0 --port $PORT`
   - **Instance type:** Free tier is fine for a demo
5. Once deployed, your API docs will be live at
   `https://<your-app-name>.onrender.com/docs`
6. Same note as above: make sure `models/` and `data/` artifacts are
   committed to the repo so the API doesn't need retraining on startup.

## Option C: Hugging Face Spaces (good for a Streamlit or Gradio demo)

1. Create a free account at https://huggingface.co
2. Create a new Space, choose "Streamlit" as the SDK.
3. Push your repo content to the Space's git remote (HF Spaces are just
   git repos).
4. Set the app file to `src/dashboard.py` in the Space settings.

## What to actually commit for any of these to work

Since a fresh clone won't have generated data/models, either:

- **Commit `data/*.csv` and `models/*.pkl`** directly (simplest — a few
  MB of CSVs and a couple hundred KB of pickled sklearn models is fine
  for a repo), or
- **Add a build step** that runs the full pipeline
  (`generate_data.py && features.py && baseline_model.py && mlp_model.py
  && explainability.py`) before starting the app.

Committing the artifacts directly is simpler and more reliable for a
hackathon deadline — recommended.

## Local demo fallback (no deployment needed)

If deployment eats into time you'd rather spend polishing the model or
video, that's a reasonable trade-off. A local `streamlit run dashboard.py`
screen-recorded for your pitch video is a completely valid submission —
the buildathon asks for a public repo + video + architecture, not
necessarily a live URL.
