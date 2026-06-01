import pandas as pd
from pathlib import Path

paths = list(Path("/mnt/storage/BIDS_CHB-MIT").glob("results_article_sweep_temporal_midline_2points_*/features__temporal_midline__article_dt_df__p3__sw1/combined_summary.csv"))
if paths:
    df = pd.read_csv(paths[0])
    print(df["method"].unique())
else:
    print("No summary file found")
