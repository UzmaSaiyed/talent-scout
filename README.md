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
and then start the API:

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

When the site is deployed, also set `FRONTEND_URL` in the API's `.env` to the site's address.
Otherwise the browser blocks its calls to the API.
