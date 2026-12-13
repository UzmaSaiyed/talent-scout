# Talent Market Scout

Type a hiring request such as "Data Analyst, Bangalore" and get a one-page market brief to take into
a client conversation: how many jobs are competing, what they pay, which skills they ask for, and how
hard the role looks to fill. If the request is vague, the agent asks first. It shows you the search
plan before it searches, and tags each finding with the number of postings behind it and how far to
trust it.

**Live demo: https://uzma-talent-market-scout.vercel.app/**

- The first request can take about a minute, because the API sleeps on Render's free tier.
- All visitors share 5 runs a day (UTC).

**Contents:** [Architecture](#architecture) · [Design decisions](#key-design-decisions) ·
[Setup](#setup) · [How to run](#how-to-run) · [Samples](#samples) · [Edge cases](#edge-cases) ·
[Limitations](#known-limitations) · [Deployment](#deployment) · [Structure](#project-structure)

## Architecture

A LangGraph `StateGraph` with typed state. This diagram is the output of `python -m src.graph`, which
draws the compiled graph. Dotted arrows are conditional.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	assess_clarity(assess_clarity)
	clarify(clarify)
	plan_search(plan_search)
	approve_plan(approve_plan)
	fetch_postings(fetch_postings)
	broaden(broaden)
	analyse(analyse)
	analyse_batch(analyse_batch)
	merge_skills(merge_skills)
	compute_stats(compute_stats)
	write_brief(write_brief)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	analyse -.-> analyse_batch;
	analyse -.-> merge_skills;
	analyse_batch --> merge_skills;
	approve_plan -.-> fetch_postings;
	assess_clarity -.-> clarify;
	assess_clarity -.-> plan_search;
	broaden --> fetch_postings;
	clarify --> assess_clarity;
	compute_stats --> write_brief;
	fetch_postings -.-> analyse;
	fetch_postings -.-> broaden;
	intake --> assess_clarity;
	merge_skills --> compute_stats;
	plan_search --> approve_plan;
	write_brief --> __end__;
	approve_plan -.-> approve_plan;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

### Nodes

| Node | LLM | What it does |
| --- | --- | --- |
| `intake` | | Resets the per-request fields and loads the user's saved preferences. |
| `assess_clarity` | yes | Judges whether the request can be searched, and extracts its details. |
| `clarify` | | **Pauses** with 1 to 3 questions and stores the answers. |
| `plan_search` | yes | Drafts job titles, place and country. Saved preferences fill any gaps. |
| `approve_plan` | for edits | **Pauses** for approval, or applies the changes you describe. |
| `fetch_postings` | yes | Lets the LLM call the Adzuna tool, then cleans, filters and dedupes the results. |
| `broaden` | yes | Adds similar titles, widens the area and looks back at least 60 days. |
| `analyse` | | Splits the postings into batches of 50. |
| `analyse_batch` | yes | Extracts the skills that each posting names. Runs once per batch. |
| `merge_skills` | | Merges spellings ("Postgres" = "PostgreSQL") and counts the skills. |
| `compute_stats` | | Computes demand, salary, recency and employer numbers. |
| `write_brief` | yes | Words the brief around those numbers, checks the text and saves the files. |

### Routing decisions

1. **Is the request clear?** (`route_after_clarity`) If not, go to `clarify`, at most 2 rounds. After
   that, the run continues with what is known and records an assumption.
2. **Are there enough postings?** (`route_after_fetch`) With fewer than the target (40 by default), go
   to `broaden` and fetch again, at most 3 fetches in total. After that, analyse what was found.

The diagram also shows two simpler branches. `approve_plan` repeats after an edit, so that you see the
new plan (at most 2 edits). `analyse` starts one `analyse_batch` per batch with `Send`, 2 at a time.

### Pausing and resuming

| Pause | `interrupt()` sends | The reply |
| --- | --- | --- |
| `clarify` | a list of questions | a list of answers, in the same order |
| `approve_plan` | `{"plan": ..., "message": ...}` | "approve", "yes" or empty to approve; any other text is an edit |

`interrupt()` stops the graph, and the `MemorySaver` checkpointer keeps its state under the run's
`thread_id`. Calling the graph again with `Command(resume=...)` and the same `thread_id` continues from
there:

```python
config = {"configurable": {"thread_id": "run-1"}}
graph.invoke({"raw_request": "Engineer, Texas"}, config)          # pauses in clarify
graph.get_state(config).interrupts[0].value                       # the questions
graph.invoke(Command(resume=["Software", "Austin"]), config)      # continues the same run
```

A paused node runs again from its first line when it resumes, so nothing before `interrupt()` has side
effects.

### Saved preferences (Store)

The checkpointer remembers one run. The LangGraph **Store** remembers a user across runs:

| Preference | Saved when the user says, for example |
| --- | --- |
| Currency | "in USD" |
| Maximum age of postings | "last 60 days" (1 to 90) |
| Default country | "always search the US" (a place to hire in does not count) |

They fill gaps in later requests, and what the request says always wins. The brief lists what was saved
and used. They are kept per `user_id` in `cache/store.sqlite`, through a small `BaseStore` in
[src/store.py](src/store.py). Without a `user_id`, nothing is saved.

### State

`AgentState` in [src/state.py](src/state.py) is a `TypedDict`. `HiringRequest`, `SearchPlan` and
`Posting` are Pydantic models. A node returns only the fields it changes. A new value replaces the old
one, except in fields marked **appends**.

| Field | Type | Purpose |
| --- | --- | --- |
| `raw_request` | `str` | The user's own words. Never changed. |
| `request` | `HiringRequest` | Role, location, country, seniority, remote, currency, maximum age. |
| `saved_preferences` | `dict[str, Any]` | The user's preferences from the Store. |
| `preferences_used` | `list[str]` | Those that filled a gap in this request. |
| `needs_clarification` | `bool` | Decides the first routing decision. |
| `clarification_questions` | `list[str]` | Questions of the current round. |
| `clarification_answers` | `list[str]` | Their answers, in the same order. |
| `clarification_rounds` | `int` | Rounds completed. Limits the questions. |
| `questions_asked` | `list[str]` | Questions from all rounds, for the brief. |
| `answers_given` | `list[str]` | Answers from all rounds, for the brief. |
| `search_plan` | `SearchPlan` | Titles, country, place, maximum age, target count. |
| `plan_approved` | `bool` | True once approved, or if approval is switched off. |
| `plan_edit_rounds` | `int` | Edits made. Limits the approval loop. |
| `plan_review` | `list[str]` | The decision and each edit's outcome, for the brief. |
| `postings` | `list[Posting]` | Clean, unique postings found so far. |
| `raw_posting_count` | `int` | Results received before any were removed. |
| `dropped` | `dict[str, str]` | Why each posting that was not kept was dropped, by ID. |
| `market_total_count` | `int \| None` | Most matches Adzuna reported for one search. |
| `tool_calls` | `list[dict[str, Any]]` | Each search: arguments, source, counts, and whether it used the API. |
| `fetch_attempts` | `int` | Fetches completed. Limits the broadening. |
| `batch_results` | `list[dict[str, Any]]` | Skills per posting from each batch. **Appends**, because batches run in parallel. |
| `analysis` | `dict[str, Any]` | Skill counts and shares. |
| `stats` | `dict[str, Any]` | Demand, salary, recency and employer numbers. |
| `brief` | `dict[str, Any]` | The finished `MarketBrief`. |
| `brief_path` | `str \| None` | Folder of the saved files. |
| `run_notes` | `list[str]` | What each node did. **Appends.** |
| `errors` | `list[str]` | Problems that did not stop the run. **Appends.** |

## Key design decisions

- **The LLM decides the searches, Python enforces the limits.** The model plans the titles and makes
  the tool calls. Python keeps it to the approved titles, in order, and to 2 API calls per fetch. With
  3 fetches, that is at most 6 per run, not counting retries.
- **Python computes every number.** The LLM writes placeholders such as `{sample_size}`, which Python
  fills in. Text with a number that is not in the stats, or with a required one missing, is replaced by
  a standard sentence, and the brief says so.
- **Confidence follows fixed rules**, in [src/stats.py](src/stats.py):

  | Rating | Rule |
  | --- | --- |
  | Low | fewer than 10 postings |
  | Medium | 10 to 29, or 30 and more that are not consistent |
  | High | 30 or more, and consistent |

  Consistent means IQR/median of at most 0.5 for pay, and a 95% Wilson interval with a half-width of at
  most 15 points for shares. Unlike the usual margin of error, Wilson also works near 0% and 100%.
  With fewer than 3 salaries there is no median. Demand and skill shares are never rated High.
- **Predicted salaries are excluded.** They are Adzuna's estimates, not what employers offer.
- **Built for a budget of 25 Adzuna calls.** Each response is cached on disk, and offline mode
  (`ADZUNA_OFFLINE=1`) never calls the API. A normal run needs one search.
- **Built for Gemini's free tier.** Calls wait and retry at the per-minute limit. If the main model
  fails or its daily quota runs out, the fallback model takes over. `LLM_CACHE=1` reuses answers to
  identical prompts. One batch holds a full page of 50 postings, so a normal run extracts skills in one
  call.

## Setup

You need **Python 3.11+**, and **Node.js 22.13+ or 24+** for the frontend. The command line works
without Node. From the project's root folder, on Windows:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

On macOS and Linux, use `source .venv/bin/activate` and `cp` instead. Then fill in `.env`, which git
ignores:

| Variable | Needed | What it does |
| --- | --- | --- |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | yes, unless offline | Free keys from [developer.adzuna.com](https://developer.adzuna.com/). |
| `ADZUNA_OFFLINE` | no | `1` never calls Adzuna. Only cached searches and the saved test search work. |
| `GOOGLE_API_KEY` | yes | Free Gemini key from [aistudio.google.com](https://aistudio.google.com/apikey). |
| `LLM_MODEL` | yes | Main Gemini model. Already filled in. |
| `LLM_FALLBACK_MODEL` | yes | Model used when the main one fails. Already filled in. |
| `LLM_CACHE` | no | `1` reuses saved answers. Delete `cache/llm.sqlite` to get fresh ones. |
| `DEMO_MAX_RUNS_PER_DAY` | no | New runs per day (UTC) through the API, for all users together. Default 15; `0` allows none. |
| `FRONTEND_URL` | no | Deployed sites that may call the API, separated by commas. `http://localhost:5173` always may. |

To check the keys, run `python scripts/check_keys.py`. It makes small calls to the real Gemini models,
and skips Adzuna as long as the saved test search exists.

## How to run

### Command line

```
python -m src.cli "Data Analyst, Bangalore"
```

It asks its questions in the terminal, prints the brief, and saves `brief.json` and `brief.md` in
`output/`.

| Flag | What it does |
| --- | --- |
| `--verbose` | Also print what each node did, and show errors in full. |
| `--auto-approve` | Search without asking to approve the plan. Clarifying questions are still asked. |
| `--user ID` | Use and save the preferences of this user. |
| `--save-sample NAME` | Save the brief in `samples/NAME/` instead of `output/`. |

### API

```
uvicorn src.api:app --reload
```

It runs at http://localhost:8000, with interactive documentation at `/docs`.

| Endpoint | What it does |
| --- | --- |
| `POST /runs` | Start a run: `{"request": "...", "auto_approve": false, "user_id": "..."}`. Only `request` is required. |
| `POST /runs/{thread_id}/resume` | Answer a pause: `{"answer": "..."}`, or a list for several questions. |
| `GET /health` | Show that the server is up. |

### Frontend

Start the API first, and then in a second terminal:

```
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The port is fixed, because the API only accepts calls from there. If the API
runs elsewhere, copy `frontend/.env.example` to `frontend/.env` and set `VITE_API_URL`.

### Tests

```
pytest -q
cd frontend
npm test
```

No test calls a real API: the LLM is mocked, and Adzuna responses come from `tests/fixtures/`.

## Samples

Each folder holds the same brief as `brief.md` and `brief.json`.

| Sample | What it shows |
| --- | --- |
| [clear_data_analyst_bangalore](samples/clear_data_analyst_bangalore/brief.md) | **Clear request.** No questions; 49 postings; pay rated Low because only 6 disclose it. |
| [ambiguous_engineer_texas](samples/ambiguous_engineer_texas/brief.md) | **Ambiguous request, with the clarifying pause.** Two answers turn "Engineer, Texas" into Software Engineer in Austin. Warns that one employer has 25% of the postings. |
| [edge_niche_role](samples/edge_niche_role/brief.md) | **Niche edge case.** Marine Biologist in Shimla: widened to all of India, still 0 usable postings. The brief says why those found were dropped instead of inventing findings. |

## Edge cases

| Case | How it is handled |
| --- | --- |
| Vague request or vague answer | Asks a sharper follow-up. After 2 rounds, continues and records the assumption. |
| Too few postings | Widens the titles, area and period up to twice, and the brief says so. |
| No postings, or none usable | Says so, gives the reasons if any were dropped, and suggests what to try. The outlook is marked as a default, not a finding. |
| More than 50 postings | Read in parallel batches of 50, at most 2 at a time. |
| Malformed, old or irrelevant results | Dropped, and counted by reason in the brief's run notes. |
| Duplicate postings | Removed by ID, and then by title, company and location. |
| Salary with a zero or missing end | Left out of the median, but still counted as disclosing pay. |
| Hourly, daily or monthly pay | Converted to a year, using the posting's wording first and then the size of the amount. |
| One employer has 20% or more of the postings | Warns that skills and pay may reflect that employer. |
| Truncated descriptions | Each skill share is shown as a lower bound. |
| Plan edit that is invalid, or changes the country without being asked | Rejected as a whole. The old plan is shown again with the reason. |
| Country without Adzuna data | The search fails with a clear message, and the run still ends with a brief. |
| Adzuna timeout, rate limit or server error | Up to 3 retries. After that, the next title is searched. |
| LLM stops early or makes bad search calls | Told what to do next. The fetch ends after 3 unusable replies. |
| Both models fail while writing the brief | Python's numbers are used with standard sentences. |
| Both models fail on a batch | That batch is skipped. Shares are based on the postings that were read. |
| Instructions hidden in a posting | The prompts treat postings as data, and no LLM text can change a number. |
| Damaged preference file | The run continues without preferences and lists the problem. |
| Double click, or an answer to a finished run | The API refuses it with a clear message (409). |

## Known limitations

- **Skill shares are lower bounds.** Adzuna cuts descriptions short, so skills named later are missed.
- **Adzuna is the only source.** Jobs advertised only elsewhere are missing, and nothing is known about
  the supply of candidates.
- **Pay is often rated Low.** Few postings disclose a salary: 6 of 49 in the Bangalore sample.
- **No currency conversion.** Salaries stay in the currency of the country searched. The brief says so
  if you asked for another one.
- **Paused runs are lost on restart**, because the checkpointer is in memory. This includes the server
  going to sleep. For the same reason, the API must run as a single worker, and the daily count starts
  again at zero.
- **Free-tier quotas.** Gemini and Adzuna limit calls per minute and per day, so a busy day can end in
  a "please try again later".
- **More than 200 postings are tested with fixtures only, not live.** The test runs 250 postings, copied
  from a saved one, through 5 batches with a mocked LLM.
- **The demo has no login.** Its visitors share one set of saved preferences, which Render's free tier
  clears on each restart.

## Deployment

- **API on [Render](https://render.com):** choose **New > Blueprint** and select the repo.
  [render.yaml](render.yaml) sets the models and the limit of 5 runs a day, and Render asks for the keys.
- **Frontend on [Vercel](https://vercel.com):** build `frontend/` with `npm run build`, which writes to
  `dist`. Keep the files outside `frontend/` available, because the build also reads `samples/`.
- **Connect them:** set `VITE_API_URL` on Vercel to the API's address, and `FRONTEND_URL` on Render to
  the site's address. Deploy the site again after changing `VITE_API_URL`, which is built into it and
  public.

## Project structure

```
src/
  graph.py          Nodes, routing and the compiled graph
  state.py          Typed state and its Pydantic models
  clarity.py        Prompt and output model for judging the request
  planning.py       Prompts and rules for planning, editing and widening a search
  tools.py          Adzuna search tool with cache, retries and offline mode
  fetch.py          Search loop and its limits; parsing, filters, dedupe
  extract.py        Skill extraction for one batch of postings
  skills.py         Merging of skill spellings, and counting
  stats.py          Salary, recency, employer and confidence calculations
  brief.py          Brief model, hiring outlook, and checks on the LLM's text
  render.py         Markdown output and saving
  llm.py            Gemini with retries, fallback model and cache
  memory.py         Which preferences are saved and how they are used
  store.py          LangGraph Store in a SQLite file
  access.py         Daily run limit and API settings
  api.py            FastAPI endpoints to start and resume runs
  cli.py            Command line
scripts/
  check_keys.py     Checks the API keys
tests/              One test file per module
  conftest.py       Mocked LLM and shared fixtures
  cli_process.py    Runs the command line in its own process, without a network
  fixtures/         Saved Adzuna response and its index
frontend/src/
  App.tsx           The page, and the state of a run
  api.ts            Calls to the API
  brief.ts          Splits the brief's Markdown, and downloads
  types.ts          Types of the API's responses
  components/       Clarifying form, plan review and finished brief
samples/            Example briefs (see Samples)
render.yaml         Render setup for the API
requirements.txt    Python packages
.env.example        Template for .env
```
