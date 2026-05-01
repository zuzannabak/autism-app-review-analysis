import pandas as pd

# 1) Load your scored corpus
df = pd.read_csv("outputs/predictions/coding_corpus.csv")

# 2) Take top 20 most informative per app_id
pilot = (
    df.groupby("app_id", group_keys=False)
      .apply(lambda x: x.nlargest(20, "p_informative"))
      .reset_index(drop=True)
)

# 3) Save pilot sample
pilot.to_csv("data/pilot_coding_sample.csv", index=False)

# 4) Quick sanity check: how many per app?
print(pilot["app_id"].value_counts())
print("Total pilot size:", len(pilot))