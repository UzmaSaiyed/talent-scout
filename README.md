# Talent Market Scout

An agent that turns a hiring request, such as "Data Analyst, Bangalore", into a short market
brief based on Adzuna job postings. It asks for missing details and lets you approve the search
plan before it searches.

## Run the API

Needs Python 3.11+. From the project's root folder, on Windows:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

On macOS and Linux, use `source .venv/bin/activate` and `cp` instead. Fill in the keys in `.env`,
and set `DEMO_ACCESS_CODE` to any code you like: the API refuses every run without one, and the
frontend asks for it. Then start the API:

```
uvicorn src.api:app --reload
```

It runs at http://localhost:8000. Runs are kept in memory, so a restart ends every paused run.

## Run the frontend

Needs Node.js 22.13+ or 24+. Start the API first, and then in a second terminal:

```
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The port is fixed, because the API only accepts calls from there.

| Command | What it does |
| --- | --- |
| `npm test` | Run the tests. They never call a real API. |
| `npm run build` | Check the types and build the site into `frontend/dist`. |
| `npm run preview` | Serve the built site at the same address. Stop `npm run dev` first. |

If the API runs elsewhere, copy `frontend/.env.example` to `frontend/.env` and set `VITE_API_URL`.
The value is built into the site, so restart `npm run dev` or build again after changing it.

## Deployment

Both parts run on [Render](https://render.com) for free: the API as a web service, described in
`render.yaml`, and the frontend as a static site. Push the repo to GitHub first.

1. **API.** In Render, choose **New > Blueprint** and select the repo. Render asks for the values
   marked "asked" below. Leave `FRONTEND_URL` empty for now.
2. **Check it.** Open `https://<your-api>.onrender.com/health`. It shows `{"status":"ok"}`.
3. **Frontend.** Choose **New > Static Site**, select the same repo, and set:

   | Setting | Value |
   | --- | --- |
   | Root Directory | leave empty, because the build also reads `samples/` |
   | Build Command | `cd frontend && npm ci && npm run build` |
   | Publish Directory | `frontend/dist` |
   | `VITE_API_URL` (environment) | the API's address, such as `https://<your-api>.onrender.com` |
   | `NODE_VERSION` (environment) | `24` |

4. **Connect them.** In the API's environment, set `FRONTEND_URL` to the site's address. Otherwise
   the browser blocks the site's calls.
5. **Try it.** Open the site, enter the access code and start a run.

### Environment variables of the API

| Name | In `render.yaml` | What it does |
| --- | --- | --- |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | asked | Access to the Adzuna API. |
| `GOOGLE_API_KEY` | asked | Access to Gemini. |
| `DEMO_ACCESS_CODE` | asked | The code users must enter. Without it, every run is refused. |
| `FRONTEND_URL` | asked | Sites that may call the API, separated by commas. |
| `DEMO_MAX_RUNS_PER_DAY` | `15` | New runs per day (UTC) for all users together. `0` allows none. |
| `LLM_MODEL`, `LLM_FALLBACK_MODEL` | set | The Gemini models. |
| `PYTHON_VERSION` | `3.12.4` | The Python version that Render installs. |

`VITE_API_URL` is built into the site, so deploy the site again after changing it. Everything in
the site is public, so never put the access code or a key there.

### Limits

- **Paused runs are lost when the server restarts**, because the checkpointer keeps them in memory.
  This also happens when the server goes to sleep or is deployed again. Start a new run then.
- **The first request can take about a minute.** Render's free tier puts the server to sleep after
  about 15 minutes without requests, and has to start it again.
- **The daily limit is not exact.** The count is also in memory, so it starts at zero after every
  restart. Set quotas in the Google and Adzuna accounts if you need a strict limit.
- **Wrong access codes are not limited**, so use a long random code that cannot be guessed.
- **Use one worker.** A second process would not know the runs of the first.
