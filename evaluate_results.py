#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate and rank EEG model/threshold strategies.")
    parser.add_argument(
        "paths", 
        nargs="+",
        type=Path, 
        help="One or more paths to experiment output folders, or a parent directory containing multiple eeg_out_* folders."
    )
    return parser.parse_args()

def load_summary_data(paths: List[Path]) -> pd.DataFrame:
    dfs: List[pd.DataFrame] = []
    
    # Gather all target directories
    target_dirs = []
    for p in paths:
        if not p.exists():
            print(f"Warning: {p} does not exist, skipping.", file=sys.stderr)
            continue
        if p.is_file():
            target_dirs.append(p.parent)
        else:
            # If it's a directory, check if it contains combined_summary.csv directly
            if (p / "combined_summary.csv").exists() or list(p.glob("*_summary.csv")):
                target_dirs.append(p)
            else:
                # Recursively find output folders
                subdirs = [d.parent for d in p.rglob("combined_summary.csv")]
                if not subdirs:
                    subdirs = [d.parent for d in p.rglob("*_summary.csv")]
                target_dirs.extend(list(set(subdirs)))
                
    target_dirs = list(set(target_dirs))
    if not target_dirs:
        raise FileNotFoundError("No summary CSV files found in the provided paths.")
        
    for folder in target_dirs:
        combined_path = folder / "combined_summary.csv"
        folder_name = folder.name
        
        if combined_path.exists():
            df = pd.read_csv(combined_path)
            df["source_folder"] = folder_name
            dfs.append(df)
            continue
            
        # Fallback to individual
        summary_files = list(folder.glob("*_summary.csv"))
        for sf in summary_files:
            if sf.name == "combined_summary.csv":
                continue
            df = pd.read_csv(sf)
            if "run" not in df.columns:
                df.insert(0, "run", sf.name.replace("_summary.csv", ""))
            df["source_folder"] = folder_name
            dfs.append(df)
            
    if not dfs:
        raise ValueError("Could not read any data.")
        
    return pd.concat(dfs, ignore_index=True)

def evaluate_models(df: pd.DataFrame) -> pd.DataFrame:
    if not {"run", "method", "metric", "mean", "source_folder"}.issubset(df.columns):
        raise ValueError("DataFrame is missing required columns.")
        
    target_metrics = ["event_sensitivity", "event_fp_per_24h", "sample_sensitivity", "event_f1", "sample_f1"]
    df = df[df["metric"].isin(target_metrics)].copy()
    
    # Pivot
    pivoted = df.pivot_table(
        index=["source_folder", "run", "method"], 
        columns="metric", 
        values="mean", 
        aggfunc="mean"
    ).reset_index()
    
    for m in target_metrics:
        if m not in pivoted.columns:
            pivoted[m] = np.nan
            
    pivoted["event_sensitivity"] = pivoted["event_sensitivity"].fillna(0.0)
    pivoted["sample_sensitivity"] = pivoted["sample_sensitivity"].fillna(0.0)
    pivoted["event_fp_per_24h"] = pivoted["event_fp_per_24h"].fillna(50.0)
    
    # Calculate score
    sens_score = pivoted["event_sensitivity"]
    fp_score = np.exp(-pivoted["event_fp_per_24h"] / 5.0)
    samp_score = pivoted["sample_sensitivity"]
    
    pivoted["overall_score"] = 100 * (0.50 * sens_score + 0.30 * fp_score + 0.20 * samp_score)
    
    # Extract model and features from 'run'
    # Format is typically MODEL_FEATURES (e.g., PCA_article_vc, VAELSTM_raw)
    def parse_run(r):
        parts = str(r).split("_", 1)
        if len(parts) == 2:
            return parts[0], parts[1]
        return r, "unknown"
        
    parsed = pivoted["run"].apply(parse_run)
    pivoted["model"] = [p[0] for p in parsed]
    pivoted["features"] = [p[1] for p in parsed]
    
    # Sort
    ranked = pivoted.sort_values(by="overall_score", ascending=False).reset_index(drop=True)
    
    for col in target_metrics:
        ranked[col] = ranked[col].round(4)
    ranked["overall_score"] = ranked["overall_score"].round(2)
    
    cols = ["overall_score", "model", "features", "method", "source_folder", "event_sensitivity", "event_fp_per_24h", "sample_sensitivity", "event_f1"]
    cols = [c for c in cols if c in ranked.columns]
    return ranked[cols]

def main():
    args = parse_args()
    
    try:
        raw_df = load_summary_data(args.paths)
    except Exception as e:
        print(f"Error loading data: {e}", file=sys.stderr)
        sys.exit(1)
        
    try:
        ranked_df = evaluate_models(raw_df)
    except Exception as e:
        print(f"Error evaluating models: {e}", file=sys.stderr)
        sys.exit(1)
        
    print("\n" + "="*110)
    print(" TOP 15 MODEL STRATEGIES ACROSS ALL SWEEPS")
    print("="*110)
    
    try:
        from tabulate import tabulate
        print(tabulate(ranked_df.head(15), headers='keys', tablefmt='psql', showindex=False))
    except ImportError:
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)
        print(ranked_df.head(15).to_string(index=False))
        
    out_file = Path("global_ranked_evaluation_results.csv")
    ranked_df.to_csv(out_file, index=False)
    print("\n" + "="*110)
    print(f"Full ranking saved to: {out_file.absolute()}")
    print("="*110 + "\n")

if __name__ == "__main__":
    main()
