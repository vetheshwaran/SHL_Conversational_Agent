"""
Converts the provided gold conversation transcripts (GenAI_SampleConversations/C*.md)
into the trace JSON schema eval_harness.py expects.

The .md files are full multi-turn GOLD conversations (exact agent replies + exact
recommendation tables at each turn), not just "persona + facts". We derive:

  - opening_message      <- Turn 1 user message
  - persona_facts        <- every user message in the gold conversation, concatenated,
                             so the simulated user in eval_harness.py has the full
                             fact set available regardless of what order our agent
                             asks for things in
  - expected_shortlist   <- names from the FINAL turn's recommendation table
                             (the agreed-upon shortlist once end_of_conversation=true)
  - gold_turns           <- full per-turn breakdown (user msg, agent reply, recs,
                             end_of_conversation) kept for richer diagnostics /
                             optional turn-by-turn comparison later

Usage:
    python parse_gold_traces.py --src GenAI_SampleConversations --out data/traces
"""

import argparse
import json
import os
import re

TURN_SPLIT_RE = re.compile(r"### Turn \d+")
USER_RE = re.compile(r"\*\*User\*\*\s*\n+\s*>\s*(.+?)(?=\n\*\*Agent\*\*)", re.DOTALL)
AGENT_RE = re.compile(r"\*\*Agent\*\*\s*\n+(.+?)(?=\n_No recommendations|\n\|\s*#\s*\|)", re.DOTALL)
EOC_RE = re.compile(r"`end_of_conversation`:\s*\*\*(true|false)\*\*")
URL_RE = re.compile(r"<(https?://[^\s>]+)>")


def parse_table_rows(block: str) -> list:
    """Pipe-split each '| # | Name | Test Type | Keys | Duration | Languages | URL |'
    row rather than relying on a single fragile regex — far more robust to
    cell content (commas, parens, em-dashes) varying across rows."""
    recs = []
    for line in block.splitlines():
        line = line.strip()
        if not line.startswith("|") or not line.endswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 7:
            continue
        idx_cell = cells[0]
        if not idx_cell.isdigit():
            continue  # skip header row ("#") and separator row ("---")
        name, test_type, url_cell = cells[1], cells[2], cells[6]
        url_match = URL_RE.search(url_cell)
        if not url_match:
            continue
        recs.append(
            {
                "name": name.strip(),
                "url": url_match.group(1).strip(),
                "test_type": re.sub(r"\s+", "", test_type.strip()),
            }
        )
    return recs


def clean_user_text(raw: str) -> str:
    # User quotes can span multiple "> " lines (blockquote continuation, e.g. C9's JD)
    lines = [ln.lstrip("> ").rstrip() for ln in raw.strip().splitlines()]
    return "\n".join(ln for ln in lines if ln != ">").strip()


def parse_turn_block(block: str) -> dict:
    user_match = USER_RE.search(block)
    agent_match = AGENT_RE.search(block)
    eoc_match = EOC_RE.search(block)

    user_text = clean_user_text(user_match.group(1)) if user_match else ""
    agent_text = agent_match.group(1).strip() if agent_match else ""

    recs = parse_table_rows(block)

    return {
        "user": user_text,
        "agent_reply": agent_text,
        "recommendations": recs,
        "end_of_conversation": eoc_match.group(1) == "true" if eoc_match else False,
    }


def parse_trace_file(path: str, trace_id: str) -> dict:
    text = open(path).read()
    blocks = TURN_SPLIT_RE.split(text)[1:]  # drop preamble before first "### Turn"
    turns = [parse_turn_block(b) for b in blocks]
    turns = [t for t in turns if t["user"] or t["agent_reply"]]

    if not turns:
        raise ValueError(f"No turns parsed from {path} — check the regex against its formatting.")

    opening_message = turns[0]["user"]
    all_user_facts = "\n".join(f"- {t['user']}" for t in turns if t["user"])

    expected_shortlist = []
    for t in reversed(turns):
        if t["recommendations"]:
            expected_shortlist = [r["name"] for r in t["recommendations"]]
            break

    return {
        "trace_id": trace_id,
        "persona_facts": {"all_statements_in_order": all_user_facts},
        "opening_message": opening_message,
        "expected_shortlist": expected_shortlist,
        "gold_turns": turns,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="GenAI_SampleConversations")
    parser.add_argument("--out", default="data/traces")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    files = sorted(f for f in os.listdir(args.src) if f.endswith(".md"))
    for fname in files:
        trace_id = os.path.splitext(fname)[0]
        trace = parse_trace_file(os.path.join(args.src, fname), trace_id)
        out_path = os.path.join(args.out, f"{trace_id}.json")
        with open(out_path, "w") as f:
            json.dump(trace, f, indent=2)
        print(f"{fname} -> {out_path}  (expected_shortlist: {len(trace['expected_shortlist'])} items, "
              f"{len(trace['gold_turns'])} turns)")
