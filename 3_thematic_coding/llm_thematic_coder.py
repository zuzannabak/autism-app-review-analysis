"""
LLM-Assisted Thematic Coder for Autism App Reviews
====================================================
Uses Claude API to apply your thematic codebook to each review.

SETUP:
    pip install anthropic pandas openpyxl tqdm

USAGE:
    python llm_thematic_coder.py --input coding_corpus.csv --output coded_results.csv

    Optional flags:
    --text_col      Name of the column containing review text (default: "review_text")
    --id_col        Name of the UID column (default: "uid")
    --start_row     Row number to start from — useful for resuming (default: 0)
    --validate      Run in validation mode: only processes rows that have a
                    'manual_code' column filled in, for agreement checking
"""

import anthropic
import pandas as pd
import argparse
import json
import time
import os
from tqdm import tqdm

# ─────────────────────────────────────────────
# CODEBOOK  — edit this if you update themes
# ─────────────────────────────────────────────
CODEBOOK = """
You are a qualitative research assistant. Your job is to apply a thematic codebook to app store reviews.
The reviews come from caregivers and users of speech/learning apps designed for autistic children.

THEMES:
T1 — Model Pronunciation & Audio Quality
    The review mentions inaccurate, unclear, or robotic speech audio that could reinforce incorrect pronunciation in children.
    Examples: wrong word stress, mispronounced words, low audio quality.

T2 — Visual Representation & Contextual Demonstration
    The review mentions poor, missing, or decontextualized images/visuals for vocabulary items.
    Examples: vocabulary shown without real-world context, confusing or abstract imagery.

T3 — Repetitive Practice & Feedback Loops
    The review mentions lack of meaningful repetition, false praise, or unhelpful feedback.
    Examples: "says great job even when wrong", no option to repeat exercises.

T4 — Vocabulary Breadth & Functional Language
    The review mentions vocabulary being too narrow, missing languages, or lacking functional/daily-life phrases.
    Examples: missing AAC phrases, only teaches single words, no multilingual support.

T5 — AAC, Nonverbal & Multimodal Support
    The review mentions the app excluding nonverbal children, lacking AAC features, or missing alternative communication modes.
    Examples: no picture-based communication, app requires verbal speech, no sign language.

T6 — AR/Interactive Feature Accuracy
    The review mentions broken augmented reality features, camera misalignment, or buggy interactive elements.
    Examples: AR face filter doesn't track correctly, interactive game doesn't respond properly.

T7a — Session Continuity
    The review mentions crashes or bugs that interrupt an active session mid-use.
    Examples: "app crashes after 2 minutes", progress lost mid-session.

T7b — Navigation & UI Design
    The review mentions confusing navigation, missing buttons, or UI that is hard for a child to use independently.
    Examples: child can't find where to go next, too many menus, buttons too small.

T7c — Cross-Platform Parity
    The review mentions features being missing or different between Android/iOS, or tablet vs phone.
    Examples: "works on iPad but not Android", features missing on one platform.

T7d — Account & Data Persistence
    The review mentions login failures, lost progress, or data not saving correctly.
    Examples: "progress resets every time", can't log in, profile data disappears.

T8 — Content Accuracy & Autism Appropriateness
    The review mentions content that teaches neurotypical social norms inappropriately, or content that is clinically misleading for autistic children.
    Examples: teaches forced eye contact, unrealistic social scenarios.

T9 — Age & Ability Calibration
    The review mentions a mismatch between the app's claimed target audience and its actual usability for their child.
    Examples: "too easy for a 10-year-old", "too advanced for my nonverbal child".

T10 — Motor & Input Accessibility
    The review mentions input mechanics that are incompatible with the child's motor abilities.
    Examples: swiping too hard for child, fine motor gestures required, touch targets too small.

OTHER — Does not clearly fit any theme above.
    Use this sparingly. Only when the review is informative but genuinely doesn't match any theme.

INSTRUCTIONS:
- A review can have MORE THAN ONE theme. Assign all that apply.
- Be conservative — only assign a theme if the review clearly and specifically mentions it.
- For each theme assigned, write a short quote or phrase from the review that justifies it (max 15 words).
- If the review is too vague or just a star rating with no content, return OTHER.

Respond ONLY with valid JSON in this exact format (no markdown, no explanation):
{
  "themes": ["T1", "T5"],
  "justifications": {
    "T1": "short quote or phrase from review",
    "T5": "short quote or phrase from review"
  },
  "confidence": "high" | "medium" | "low",
  "notes": "optional short note if something is ambiguous"
}
"""

# ─────────────────────────────────────────────
# CORE CODING FUNCTION
# ─────────────────────────────────────────────
def code_review(client: anthropic.Anthropic, review_text: str, retries: int = 3) -> dict:
    """Send a single review to Claude and get back theme codes."""
    
    prompt = f"Please code this app review:\n\n\"{review_text}\""
    
    for attempt in range(retries):
        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1000,
                system=CODEBOOK,
                messages=[{"role": "user", "content": prompt}]
            )
            
            raw = response.content[0].text.strip()
            
            # Strip markdown fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            
            result = json.loads(raw)
            return result
            
        except json.JSONDecodeError:
            if attempt < retries - 1:
                time.sleep(2)
                continue
            return {
                "themes": ["PARSE_ERROR"],
                "justifications": {},
                "confidence": "low",
                "notes": f"JSON parse failed after {retries} attempts. Raw: {raw[:200]}"
            }
        except anthropic.RateLimitError:
            wait = 30 * (attempt + 1)
            print(f"\n  Rate limit hit — waiting {wait}s...")
            time.sleep(wait)
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(5)
                continue
            return {
                "themes": ["API_ERROR"],
                "justifications": {},
                "confidence": "low",
                "notes": str(e)
            }
    
    return {"themes": ["API_ERROR"], "justifications": {}, "confidence": "low", "notes": "Max retries exceeded"}


# ─────────────────────────────────────────────
# VALIDATION MODE — checks agreement with manual codes
# ─────────────────────────────────────────────
def compute_agreement(manual: str, llm_themes: list) -> dict:
    """
    Compute simple agreement between manual code and LLM codes.
    Manual code should be a comma-separated string like "T1, T5"
    """
    if not manual or pd.isna(manual):
        return {"agreement": "no_manual_code"}
    
    manual_set = set(t.strip() for t in str(manual).split(","))
    llm_set = set(llm_themes)
    
    overlap = manual_set & llm_set
    union = manual_set | llm_set
    
    jaccard = len(overlap) / len(union) if union else 0.0
    exact_match = manual_set == llm_set
    
    return {
        "agreement": "exact" if exact_match else ("partial" if overlap else "none"),
        "jaccard": round(jaccard, 3),
        "manual_themes": list(manual_set),
        "llm_themes": list(llm_set),
        "overlap": list(overlap),
        "missed_by_llm": list(manual_set - llm_set),
        "extra_by_llm": list(llm_set - manual_set)
    }


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="LLM-assisted thematic coding for autism app reviews")
    parser.add_argument("--input",      required=True,          help="Path to input CSV or XLSX")
    parser.add_argument("--output",     default="coded_results.csv", help="Path to save coded output")
    parser.add_argument("--text_col",   default="review_text",  help="Column name for review text")
    parser.add_argument("--id_col",     default="uid",          help="Column name for unique review ID")
    parser.add_argument("--start_row",  type=int, default=0,    help="Row index to start from (for resuming)")
    parser.add_argument("--validate",   action="store_true",    help="Validation mode: compare LLM vs manual codes")
    parser.add_argument("--manual_col", default="manual_code",  help="Column name for manual codes (validation mode)")
    args = parser.parse_args()

    # ── Load data ──
    print(f"\nLoading: {args.input}")
    if args.input.endswith(".xlsx"):
        df = pd.read_excel(args.input)
    else:
        df = pd.read_csv(args.input)
    
    print(f"  Total rows: {len(df)}")
    print(f"  Columns: {list(df.columns)}")
    
    # Validate columns
    if args.text_col not in df.columns:
        print(f"\nERROR: Column '{args.text_col}' not found.")
        print(f"Available columns: {list(df.columns)}")
        print(f"Re-run with: --text_col YOUR_COLUMN_NAME")
        return
    
    if args.validate and args.manual_col not in df.columns:
        print(f"\nERROR: Validation mode requires a '{args.manual_col}' column.")
        print(f"Available columns: {list(df.columns)}")
        return

    # ── Slice to start row ──
    df_to_code = df.iloc[args.start_row:].copy()
    print(f"  Coding rows {args.start_row} to {len(df)-1} ({len(df_to_code)} reviews)")

    # ── Resume: load existing output if it exists ──
    already_coded_ids = set()
    if os.path.exists(args.output):
        existing = pd.read_csv(args.output)
        if args.id_col in existing.columns:
            already_coded_ids = set(existing[args.id_col].astype(str))
            print(f"  Resuming — {len(already_coded_ids)} reviews already coded, skipping them")

    # ── Init Anthropic client ──
    # API key is read automatically from ANTHROPIC_API_KEY environment variable
    client = anthropic.Anthropic()

    # ── Code each review ──
    results = []
    skipped = 0

    for _, row in tqdm(df_to_code.iterrows(), total=len(df_to_code), desc="Coding reviews"):
        uid = str(row.get(args.id_col, row.name))
        
        # Skip already coded
        if uid in already_coded_ids:
            skipped += 1
            continue
        
        review_text = str(row[args.text_col]).strip()
        
        # Skip empty reviews
        if not review_text or review_text.lower() in ["nan", "none", ""]:
            results.append({
                args.id_col: uid,
                "themes": "EMPTY",
                "themes_list": "[]",
                "justifications": "{}",
                "confidence": "low",
                "notes": "Empty review text",
                "review_text_preview": ""
            })
            continue
        
        # Code it
        result = code_review(client, review_text)
        
        row_out = {
            args.id_col: uid,
            "themes": ", ".join(result.get("themes", [])),
            "themes_list": json.dumps(result.get("themes", [])),
            "justifications": json.dumps(result.get("justifications", {})),
            "confidence": result.get("confidence", ""),
            "notes": result.get("notes", ""),
            "review_text_preview": review_text[:200]
        }
        
        # Add agreement stats in validation mode
        if args.validate:
            manual = row.get(args.manual_col, "")
            agreement = compute_agreement(manual, result.get("themes", []))
            row_out.update({
                "manual_code": manual,
                "agreement": agreement.get("agreement"),
                "jaccard": agreement.get("jaccard"),
                "missed_by_llm": json.dumps(agreement.get("missed_by_llm", [])),
                "extra_by_llm": json.dumps(agreement.get("extra_by_llm", []))
            })
        
        results.append(row_out)
        
        # Save incrementally every 25 rows so you never lose progress
        if len(results) % 25 == 0:
            _save(results, args.output, already_coded_ids, args.id_col)
    
    # Final save
    _save(results, args.output, already_coded_ids, args.id_col)
    
    # ── Summary ──
    print(f"\n{'='*50}")
    print(f"Done! Coded {len(results)} reviews ({skipped} skipped as already done)")
    print(f"Output saved to: {args.output}")
    
    if results:
        out_df = pd.DataFrame(results)
        theme_counts = {}
        for t_str in out_df["themes"]:
            for t in str(t_str).split(", "):
                t = t.strip()
                if t:
                    theme_counts[t] = theme_counts.get(t, 0) + 1
        
        print(f"\nTheme distribution:")
        for theme, count in sorted(theme_counts.items(), key=lambda x: -x[1]):
            print(f"  {theme:6s}  {count:4d}  {'█' * (count // 3)}")
        
        if args.validate:
            exact = sum(1 for r in results if r.get("agreement") == "exact")
            partial = sum(1 for r in results if r.get("agreement") == "partial")
            none = sum(1 for r in results if r.get("agreement") == "none")
            total_validated = exact + partial + none
            if total_validated > 0:
                print(f"\nValidation agreement ({total_validated} reviews):")
                print(f"  Exact match:   {exact:4d}  ({100*exact/total_validated:.1f}%)")
                print(f"  Partial match: {partial:4d}  ({100*partial/total_validated:.1f}%)")
                print(f"  No match:      {none:4d}  ({100*none/total_validated:.1f}%)")
                avg_j = sum(r.get("jaccard", 0) for r in results if r.get("jaccard") is not None)
                print(f"  Avg Jaccard:   {avg_j/total_validated:.3f}")


def _save(new_results: list, output_path: str, already_coded_ids: set, id_col: str):
    """Append new results to output file, merging with any existing rows."""
    new_df = pd.DataFrame(new_results)
    
    if os.path.exists(output_path) and already_coded_ids:
        existing_df = pd.read_csv(output_path)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
        combined.drop_duplicates(subset=[id_col], keep="last", inplace=True)
        combined.to_csv(output_path, index=False)
    else:
        new_df.to_csv(output_path, index=False)


if __name__ == "__main__":
    main()
