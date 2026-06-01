import pandas as pd
df = pd.read_csv("global_ranked_evaluation_results.csv")
print(df["method"].unique())
