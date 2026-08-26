# Deployment Guide

You do **not** need a live deployment to submit — a local demo recorded
in your pitch video is a completely valid submission. This guide is for
if you want a live link too.

There are two pieces to deploy separately:
1. **Backend** (`src/api.py`, FastAPI) → deploy on Render
2. **Frontend** (`src/dashboard.py`, Streamlit) → deploy on Streamlit
   Community Cloud

They talk to each other over the internet, so deploy the backend first,
get its URL, then tell the frontend where to find it.

---

## Before deploying anything: commit your trained models and data

A fresh deployment won't have your trained `.pkl` files or generated CSVs
unless you commit them to your GitHub repo. **Do this first:**

```bash
# from your project root (not inside src/)
git add data/ models/ outputs/
git commit -m "Add trained models and generated data for deployment"
git push
```

Check your `.gitignore` doesn't have `data/*.csv` or `models/*.pkl`
active — open `.gitignore` and make sure those lines are either absent
or commented out with `#`.

---

## Step 1 — Deploy the backend (API) on Render

1. Go to https://render.com and sign up / log in with GitHub.
2. Click **New +** -> **Web Service**.
3. Connect your `fraud-spike-detector` GitHub repo.
4. Fill in these settings:
   - **Name:** `fraud-spike-detector-api` (or anything)
   - **Root Directory:** leave blank (repo root)
   - **Build Command:**
     ```
     pip install -r requirements.txt
     ```
   - **Start Command:**
     ```
     cd src && uvicorn api:app --host 0.0.0.0 --port $PORT
     ```
   - **Instance Type:** Free
5. Click **Create Web Service**. Wait for the build to finish (a few
   minutes).
6. Once live, you'll get a URL like:
   ```
   https://fraud-spike-detector-api.onrender.com
   ```
7. **Test it**: visit `https://fraud-spike-detector-api.onrender.com/docs`
   in your browser -- you should see the same Swagger UI you saw locally.

**Copy this URL** -- you need it for Step 2.

*Note: Render's free tier spins down after inactivity, so the first
request after idling can take ~30-60 seconds to wake up. This is normal
for a free demo deployment.*

---

## Step 2 — Deploy the frontend (Dashboard) on Streamlit Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **New app**.
3. Select your repo, branch `main`.
4. Set **Main file path** to:
   ```
   src/dashboard.py
   ```
5. Before deploying, click **Advanced settings** and add this under
   **Secrets** (this is how the dashboard finds your live backend):
   ```
   API_URL = "https://fraud-spike-detector-api.onrender.com"
   ```
   Replace with your actual Render URL from Step 1.
6. Click **Deploy**. Wait for it to build.
7. You'll get a live URL like:
   ```
   https://your-app-name.streamlit.app
   ```

---

## Step 3 — Verify the live deployment

1. Open your Streamlit Cloud URL.
2. Go to **"Try Your Own Transaction"** tab.
3. You should see **"Connected to backend API"** -- if Render was
   sleeping, this might take 30-60 seconds on first load.
4. Click **Score transaction** and confirm you get a real result back.

If you see a connection error, double check:
- The Render URL in Streamlit secrets has no trailing slash
- The Render service is actually running (check its dashboard/logs)
- You redeployed the Streamlit app after adding the secret

---

## Alternative: skip live deployment entirely

If deployment eats into time better spent polishing your model or video,
that's a completely reasonable call. Record your local
`streamlit run dashboard.py` + `uvicorn api:app` demo for the pitch video --
the buildathon asks for a public repo + video + architecture, not
necessarily a live URL. A working local demo is just as strong evidence.
