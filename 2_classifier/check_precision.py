import pandas as pd

df = pd.read_csv('outputs/predictions/informative_t50.csv')
labeled = df[df['informative'].notna()].copy()

tp = (labeled['informative'] == 1.0).sum()
fp = (labeled['informative'] == 0.0).sum()
precision = tp / (tp + fp)

print(f"Labeled rows in t50 file : {len(labeled)}")
print(f"True positives  (label=1): {tp}")
print(f"False positives (label=0): {fp}")
print(f"Precision on labeled rows: {precision:.1%}")
print()

# 20 random unlabeled rows to eyeball
unlabeled = df[df['informative'].isna()][['score', 'content', 'p_informative']].sample(20, random_state=42)
pd.set_option('display.max_colwidth', 180)
print("=== 20 random UNLABELED rows ===")
print(unlabeled.to_string())
