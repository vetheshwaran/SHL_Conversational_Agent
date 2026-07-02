# SHL Assessment Recommender — Starter Implementation

## What's here
- `scraper.py` — scrapes the live SHL catalog (Individual Test Solutions only).
  **Untested against the live site from this environment** (no network access
  to shl.com here) — run it locally, then inspect `data/catalog.json` and fix
  CSS selectors against the real markup if needed (open devtools on the
  catalog page, find the table/row selectors, update `SELECTORS` comments in
  the file).
- `data/catalog_sample.json` — a small hand-written sample catalog (10 items)
  so you can run/test the whole pipeline immediately, before the real scrape
  is ready. Swap in `data/catalog.json` once scraped (the app auto-prefers
  `data/catalog.json` if present, falls back to the sample).
- `app/retrieval.py` — hybrid retrieval: sentence-transformer semantic search
  + structured filters (test_type, duration, remote).
- `app/agent.py` — the core agent: explicit ROUTE step (CLARIFY / RECOMMEND /
  REFINE / COMPARE / REFUSE) then EXECUTE step per action. Recommendations
  always come from the catalog index, never invented by the LLM.
- `app/main.py` — FastAPI app, `/health` + `/chat` matching the spec schema
  exactly.
- `eval_harness.py` — replays conversation traces locally and computes
  Recall@10 + runs behavior probes (off-topic refusal, no-recommend-on-vague,
  prompt-injection refusal). **The trace JSON schema here is a guess** —
  once you download the real 10-trace zip, check its actual field names and
  adjust `run_trace()` to match (the brief only describes it loosely as
  "persona with a fact set and labeled expected shortlist").

## Status update — real traces processed ✅

Your `sample_conversations.zip` has been parsed and integrated:

- **`GenAI_SampleConversations/*.md`** — your original 10 gold conversation files.
- **`parse_gold_traces.py`** — converts them into `data/traces/*.json` matching
  the schema `eval_harness.py` expects (already run, output included).
- **`data/traces/*.json`** — the 10 real traces, ready to use.
- **`data/catalog_from_traces.json`** — 35 **real** SHL assessments (names +
  genuine URLs + test types) extracted directly from the gold conversations'
  recommendation tables. This is a partial-but-real catalog you can use to
  test retrieval quality immediately, before your full scrape is done.

**Verified locally in this sandbox** (no LLM call needed, pure retrieval logic):
ran a TF-IDF stand-in (since the real embedding model on HuggingFace isn't
reachable from this sandbox) against all 10 traces and got **mean recall@10 =
0.68** on the 35-item partial catalog. This is a *lower bound* — your actual
`sentence-transformers` semantic model (in `app/retrieval.py`) should beat
this since TF-IDF needs literal word overlap (e.g. it can't connect
"safety-critical plant operator" to "Dependability and Safety Instrument"
without shared vocabulary, but the real embedding model can).

**What the real traces revealed that's worth knowing before you tune the agent:**
1. The gold agent often asks **2-4 clarifying questions**, not just one, before
   recommending (C1, C3, C7, C9). Don't over-tune `MIN_TURNS_BEFORE_RECOMMEND`
   toward recommending fast.
2. **"Refine" can mean removal**, not just addition (C10: "Drop the OPQ. Final
   list: Verify G+ and Graduate Scenarios" → shortlist shrinks from 3 to 2).
   The current `handle_recommend()` re-runs retrieval from a constraints
   summary each time — this risks re-adding an item the user explicitly
   removed, since semantic search doesn't "remember" exclusions. **You should
   harden this**: e.g. have the router also extract an `excluded_items` list
   and filter them out of the retrieval result post-hoc.
3. **Refusal-style turns aren't always outright refusal** — C2 and C7 show the
   agent explaining a *catalog limitation* (no Rust-specific test; English-only
   knowledge tests) and offering a workaround, rather than a flat refuse. Your
   REFUSE branch should stay reserved for true out-of-scope/injection cases;
   "no exact match" is a CLARIFY/RECOMMEND-adjacent case, not a refusal.
4. Comparison answers (C5) cite specific catalog relationships (e.g. "OPQ MQ
   Sales Report is a reporting product, not a different questionnaire") —
   worth enriching `description` fields with this kind of relationship info
   when you do the full scrape, since generic descriptions won't support
   answers this precise.

### Next step to run for real
```bash
pip install -r requirements.txt
export LLM_API_KEY="sk-or-..."   # needs real internet + key, not available in this sandbox
uvicorn app.main:app --reload --port 8000 &
python eval_harness.py --traces data/traces --api http://localhost:8000
```
This will give you real recall numbers + real behavior probe results using
your actual agent (router + retrieval), not the TF-IDF approximation above.

---



```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Set environment variables (e.g. in a `.env` you load, or export directly):

```bash
export LLM_BASE_URL="https://openrouter.ai/api/v1"
export LLM_API_KEY="sk-or-..."          # your OpenRouter key (free tier ok)
export LLM_MODEL="meta-llama/llama-3.1-8b-instruct:free"
export CATALOG_PATH="data/catalog.json"  # or leave unset to use the sample
```

## Run locally

```bash
uvicorn app.main:app --reload --port 8000
```

Test it:
```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hiring a Java developer who works with stakeholders"}]}'
```

## Scrape the real catalog

```bash
python scraper.py --out data/catalog.json
```
Then re-run the app — it picks up `data/catalog.json` automatically via
`CATALOG_PATH` env var or the default fallback logic in `app/retrieval.py`.

**Before trusting the scrape**: open the live catalog page in a browser,
inspect the actual table/row HTML and the pagination mechanism (query params
vs. infinite scroll vs. a hidden API call returning JSON — check the Network
tab, SHL's catalog has historically been served from a JSON endpoint under
the hood, which would be far more reliable to hit directly than scraping
rendered HTML). Update `scraper.py`'s selectors/pagination logic accordingly.

## Run the eval harness

```bash
# once you've downloaded and placed the real traces in data/traces/*.json
python eval_harness.py --traces data/traces --api http://localhost:8000
```

## Deploy

Any of Render / Fly / Railway / HF Spaces works. Containerize with a simple
Dockerfile (see below) — you already have Docker + Hostinger VPS experience,
so self-hosting behind a reverse proxy is also an option if you'd rather not
depend on a free-tier platform's cold starts (the brief gives you 2 minutes
grace on the first `/health` call, so cold start is tolerated either way).

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PORT=8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

## What's deliberately NOT done yet (your next steps)
1. Fix the scraper against the real markup and confirm catalog completeness.
2. Drop the real 10 trace files into `data/traces/` and adapt `eval_harness.py`
   to their actual schema.
3. Tune the `MIN_TURNS_BEFORE_RECOMMEND` / clarify threshold logic in
   `app/agent.py` against real trace behavior — right now "enough context" is
   judged entirely by the router LLM prompt; you may want to harden this with
   an explicit constraint checklist (role + 1 more fact) rather than trusting
   the LLM's judgment alone, since that's a likely source of premature/late
   recommendations the eval will catch.
4. Add caching (e.g. lru_cache or Redis) around the embedding model load and
   repeated routing calls if you hit the 30s timeout during testing — biggest
   risk is two sequential LLM calls (route + recommend-intro) per turn.
5. Write the 2-page approach doc — this README + your testing notes give you
   most of the content already (design choices, retrieval setup, what to fix).
