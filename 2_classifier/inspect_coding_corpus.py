import csv
from collections import Counter
from pathlib import Path


def main() -> None:
    path = Path("outputs/predictions/coding_corpus.csv")
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        required_check = ["content", "uid"]
        missing = [c for c in required_check if c not in headers]

        rows = list(reader)

    print("COLUMNS", ",".join(headers))
    print("ROWS", len(rows))
    print("MISSING_REQUIRED_COLUMNS", ",".join(missing) if missing else "None")

    app_id_col = "app_id"
    counts = Counter(r.get(app_id_col, "") for r in rows)
    print("UNIQUE_APPS", len([k for k in counts.keys() if k]))
    for app_id, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if not app_id:
            continue
        print(f"{app_id}\t{n}")


if __name__ == "__main__":
    main()

