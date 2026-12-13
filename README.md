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
and start the API:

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

## Saved preferences

The agent remembers three preferences per user, and uses them when a later request leaves them out:

| Preference | Saved when the request or an answer says, for example |
| --- | --- |
| Currency | "in USD" |
| Maximum age of postings | "last 60 days" (1 to 90) |
| Default country | "always search the US". A place to hire in does not count. |

So after "Data Analyst, Bangalore, in USD", the request "Data Analyst, Bangalore" also asks for USD.
What the request says always wins. Under "Saved preferences", the brief lists what this run saved (only new or changed
values) and what it used from earlier runs. Salaries
are not converted: the brief says so if they are in another currency than the one asked for.

The user is named by `user_id` in the body of `POST /runs`, or by `--user` on the command line.
Without one, nothing is saved. The website always uses `demo-user`, kept in the browser's
localStorage.

The preferences are kept in `cache/store.sqlite`, which the command line and the API share, so they
outlive each command and each restart. Delete the file to forget them all. `src/store.py` is a small
store with LangGraph's `put` and `get` interface. Production would pass a Postgres-backed store to
`build_graph(store=...)` instead, such as LangGraph's `PostgresStore`.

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
5. **Try it.** Open the site and start a run.

### Environment variables of the API

| Name | In `render.yaml` | What it does |
| --- | --- | --- |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | asked | Access to the Adzuna API. |
| `GOOGLE_API_KEY` | asked | Access to Gemini. |
| `FRONTEND_URL` | asked | Sites that may call the API, separated by commas. |
| `DEMO_MAX_RUNS_PER_DAY` | `15` | New runs per day (UTC) for all users together. `0` allows none. |
| `LLM_MODEL`, `LLM_FALLBACK_MODEL` | set | The Gemini models. |
| `PYTHON_VERSION` | `3.12.4` | The Python version that Render installs. |

`VITE_API_URL` is built into the site, so deploy the site again after changing it. Everything in
the site is public, so never put a key there.

### Limits

- **Paused runs are lost when the server restarts**, because the checkpointer keeps them in memory.
  This also happens when the server goes to sleep or is deployed again. Start a new run then.
- **The first request can take about a minute.** Render's free tier puts the server to sleep after
  about 15 minutes without requests, and has to start it again.
- **The daily limit is not exact.** The count is also in memory, so it starts at zero after every
  restart. Set quotas in the Google and Adzuna accounts if you need a strict limit.
- **Anyone with the link can start runs**, so a single visitor can use up the day's runs.
- **Saved preferences are shared and not protected.** All visitors of the website are `demo-user`,
  so one visitor's "in USD" also applies to the next. The API does not check who sends a `user_id`.
  Render's free plan has no permanent disk, so there every restart and deployment clears them.
- **Use one worker.** A second process would not know the runs of the first.
