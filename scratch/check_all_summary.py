import pandas as pd
from pathlib import Path

for path in sorted(Path("/mnt/storage/BIDS_CHB-MIT").glob("results_article_sweep_*/features__*__article_dt_df__p3__sw1/combined_summary.csv")):
    try:
        df = pd.read_csv(path)
        methods = df["method"].unique()
        if "bootstrap_boxplot_upper" in methods:
            print(f"{path.parent.parent.name}: YES")
        else:
            print(f"{path.parent.parent.name}: NO - {list(methods)}")
    except Exception as e:
        print(f"Error {path}: {e}")
