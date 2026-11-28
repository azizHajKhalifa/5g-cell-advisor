import pandas as pd
c = pd.read_csv("outputs/choices.csv")
print(c.groupby(["advisor", "lam"]).action.value_counts().unstack(fill_value=0).to_string())
l = c[c.advisor == "llm"]
print(l[["pair_id", "lam", "action", "reason"]].head(15).to_string())
print()
print(l[l.lam == 10][["pair_id", "action", "reason"]].to_string())