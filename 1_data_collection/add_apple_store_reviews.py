import pandas as pd
from pathlib import Path

# --- paths ---
BASE_PATH = Path("data/labeled_reviews_merged.xlsx")
CSV_PATH  = Path(r"C:/Dev/scrape-apps-Manan/Dyslexia-Review-App-Store-Scraper/proloquo2go_aac_reviews.csv")
OUT_PATH  = Path("data/labeled_reviews_merged_with_apple.xlsx")  # change to BASE_PATH to overwrite

# --- load existing merged labeled dataset ---
base = pd.read_excel(BASE_PATH)
base = base.loc[:, ~base.columns.str.startswith("Unnamed:")]

print("Base columns:", base.columns.tolist())
print("Base rows   :", len(base))

expected_cols = [
    "source", "app_id", "review_id", "at", "score", "thumbs_up_count",
    "review_created_version", "reply_content", "replied_at",
    "content", "informative", "uid_original", "uid",
]
missing_in_base = set(expected_cols) - set(base.columns)
if missing_in_base:
    raise ValueError(f"Base file missing expected columns: {missing_in_base}")

# --- load new Apple Store reviews CSV ---
apple_raw = pd.read_csv(
    CSV_PATH,
    engine="python",           # handles multiline content safely
)

needed_cols = ["id", "rating", "content"]
missing = set(needed_cols) - set(apple_raw.columns)
if missing:
    raise ValueError(f"CSV missing expected columns: {missing}")

apple = apple_raw[needed_cols].copy()

# --- build new rows in the base schema ---
apple_new = pd.DataFrame(index=range(len(apple)), columns=base.columns)

# Fixed metadata
apple_new["source"]  = "apple_store"
apple_new["app_id"]  = "proloquo2go"

# Review ID from CSV id
apple_new["review_id"] = apple["id"].apply(lambda x: f"apple_proloquo2go_{x}")

# Time/version fields not available from CSV -> NA
apple_new["at"]                    = pd.NaT
apple_new["review_created_version"] = pd.NA
apple_new["reply_content"]         = pd.NA
apple_new["replied_at"]            = pd.NaT

# Score / rating
apple_new["score"] = pd.to_numeric(apple["rating"], errors="coerce")

# Thumbs up: unknown, set to 0 so UID logic can still work later
apple_new["thumbs_up_count"] = 0

# Content
apple_new["content"] = apple["content"]

# Informative label: unlabeled
apple_new["informative"] = pd.NA

# UIDs: leave empty; your retrain_with_active_learning recomputes them
apple_new["uid_original"] = pd.NA
apple_new["uid"]          = pd.NA

# --- basic deduplication (avoid adding duplicates) ---
# Prefer to dedupe by review_id if already present in base
existing_ids = set(base["review_id"].dropna().astype(str))
mask_new = ~apple_new["review_id"].astype(str).isin(existing_ids)
apple_new = apple_new[mask_new].reset_index(drop=True)

print("New Apple rows to append:", len(apple_new))

# --- append and save ---
merged = pd.concat([base, apple_new], ignore_index=True)

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
merged.to_excel(OUT_PATH, index=False)

print(f"Done. Wrote merged dataset to: {OUT_PATH}")
print("Total rows:", len(merged))