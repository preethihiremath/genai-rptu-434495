"""
run.py  --  Assignment 1: Detecting Scientific Conflicts with Prompting

Runs two prompting strategies on every paper pair and writes one JSON
output per (pair, strategy), plus a results CSV for manual scoring.
"""

import argparse
import csv
import glob
import json
import os
import re
import time

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

GOLD_DIR = "data/gold"
TEXT_DIR = "data/texts"
OUT_DIR = "outputs"
MODEL = "gemini-3.1-flash-lite"

CONFLICT_TYPES = [
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
]

TYPE_DEFINITIONS = """\
- contradictory_results: the studies report opposing findings for the same question.
- methodological_disagreement: differences in methods, data or experimental setups lead to different conclusions.
- replication_failure: a later study cannot reproduce a result reported by an earlier study.
- definition_scope_mismatch: the apparent conflict comes from different definitions, populations or conditions.
- effect_size_disagreement: both find an effect in the same direction but estimate very different magnitudes.
- outdated_information: a claim from an earlier paper is challenged by more recent evidence."""

OUTPUT_SPEC = f"""\
Return ONLY a JSON object, with no markdown fences and no extra text, with exactly these keys:
{{
  "conflicting_claim": "<the main claim on which the papers disagree>",
  "conflict_type": "<one of: {', '.join(CONFLICT_TYPES)}>",
  "explanation": "<two to four sentences explaining the disagreement>"
}}"""

# ---------------------------------------------------------------------------
# Prompts. Placeholders are filled with .replace() so braces in JSON are safe.
# ---------------------------------------------------------------------------

ZERO_SHOT = """\
You are given text from two scientific papers, Paper A and Paper B. They address \
the same research question but may reach different conclusions.

Identify the main conflict between them.

Conflict types:
{TYPES}

{SPEC}

=== PAPER A ===
{TEXT_A}

=== PAPER B ===
{TEXT_B}
"""

# Strategy 2 is two calls: (1) extract each paper's claim and evidence
# separately, (2) compare the extractions. Same paper texts as strategy 1.
EXTRACT = """\
Read the text of a scientific paper and extract its key content.

Return ONLY a JSON object with these keys:
{
  "research_question": "...",
  "main_claim": "...",
  "evidence": "<the specific results, datasets, baselines or conditions the claim rests on>",
  "scope": "<populations, datasets, models or conditions the claim is limited to>"
}

=== PAPER ===
{TEXT}
"""

COMPARE = """\
Below are structured summaries of Paper A and Paper B. Compare them step by step: \
(1) do they address the same question, (2) do their main claims differ and how, \
(3) is the difference explained by methods, scope or definitions, or is it a direct \
contradiction. Then decide on the single main conflict.

Conflict types:
{TYPES}

{SPEC}

=== SUMMARY OF PAPER A ===
{SUM_A}

=== SUMMARY OF PAPER B ===
{SUM_B}
"""


def get_llm():
    return ChatGoogleGenerativeAI(
        model=MODEL,
        temperature=0,  # deterministic as far as the API allows, for reproducibility
        google_api_key=os.environ["GOOGLE_API_KEY"],
    )


def call(llm, prompt, retries=3):
    for attempt in range(retries):
        try:
            content = llm.invoke(prompt).content
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            return content
        except Exception as e:  # rate limits, transient API errors
            if attempt == retries - 1:
                raise
            print(f"  API error ({e}); retrying...")
            time.sleep(5 * (attempt + 1))


def parse_json(raw):
    """Parse model output as JSON, tolerating markdown fences."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def fill(template, **kw):
    for key, value in kw.items():
        template = template.replace("{" + key + "}", value)
    return template


def strategy_zero_shot(llm, text_a, text_b):
    prompt = fill(ZERO_SHOT, TYPES=TYPE_DEFINITIONS, SPEC=OUTPUT_SPEC,
                  TEXT_A=text_a, TEXT_B=text_b)
    return parse_json(call(llm, prompt))


def strategy_structured_comparison(llm, text_a, text_b):
    sum_a = call(llm, fill(EXTRACT, TEXT=text_a))
    sum_b = call(llm, fill(EXTRACT, TEXT=text_b))
    prompt = fill(COMPARE, TYPES=TYPE_DEFINITIONS, SPEC=OUTPUT_SPEC,
                  SUM_A=sum_a, SUM_B=sum_b)
    return parse_json(call(llm, prompt))


STRATEGIES = {
    "zero_shot": strategy_zero_shot,
    "structured_comparison": strategy_structured_comparison,
}


def load_pairs():
    pairs = []
    for path in sorted(glob.glob(os.path.join(GOLD_DIR, "*.json"))):
        with open(path, encoding="utf-8") as f:
            gold = json.load(f)
        pid = gold["pair_id"]
        with open(os.path.join(TEXT_DIR, f"{pid}_a.txt"), encoding="utf-8") as f:
            text_a = f.read().strip()
        with open(os.path.join(TEXT_DIR, f"{pid}_b.txt"), encoding="utf-8") as f:
            text_b = f.read().strip()
        pairs.append((gold, text_a, text_b))
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", help="run only this pair_id")
    parser.add_argument("--strategy", choices=list(STRATEGIES), help="run only this strategy")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    llm = get_llm()
    rows = []

    for gold, text_a, text_b in load_pairs():
        pid = gold["pair_id"]
        if args.pair and args.pair != pid:
            continue
        for name, fn in STRATEGIES.items():
            if args.strategy and args.strategy != name:
                continue
            print(f"[{pid}] {name}")
            try:
                out = fn(llm, text_a, text_b)
            except Exception as e:
                print(f"  FAILED: {e}")
                out = {"error": str(e)}

            with open(os.path.join(OUT_DIR, f"{pid}_{name}.json"), "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)

            rows.append({
                "pair_id": pid,
                "strategy": name,
                "gold_type": gold["conflict_type"],
                "model_type": out.get("conflict_type", ""),
                "type_correct": out.get("conflict_type") == gold["conflict_type"],
                "claim_correct": "",        # fill manually: yes / no
                "explanation_score": "",    # fill manually: 1-5
            })

    csv_path = os.path.join(OUT_DIR, "results.csv")
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {csv_path}. Fill in claim_correct and explanation_score by hand.")


if __name__ == "__main__":
    main()