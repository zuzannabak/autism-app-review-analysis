import pandas as pd

scored = pd.read_csv("outputs/predictions/scored_all.csv")

apps_of_interest = [
    "org.blubblub.app.speechblubs",
    "com.rvappstudios.abc_kids_toddler_tracing_phonics",
    "com.iz.autispark.kids.autism.games.special.needs.educational.learning.therapy.social.skills.speech",
    "proloquo2go",  # Apple Store app_id
]

subset = scored[
    scored["app_id"].isin(apps_of_interest)
    & scored["informative"].isna()          # only unlabeled
]

pilot = (
    subset.groupby("app_id", group_keys=False)
          .apply(lambda x: x.nlargest(20, "p_informative"))
          .reset_index(drop=True)
)

pilot.to_csv("data/pilot_coding_sample_4apps.csv", index=False)
print(pilot["app_id"].value_counts())
print("Total pilot size:", len(pilot))