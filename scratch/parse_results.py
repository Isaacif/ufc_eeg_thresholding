import pandas as pd
import io

new_csv = """overall_score,model,features,method,source_folder,event_sensitivity,event_fp_per_24h,sample_sensitivity,event_f1
55.61,article,personalized_article_dt_df_vae_recon,article_p98,features__temporal_midline__article_dt_df__p3__sw1,0.8333,147.9782,0.6972,0.0305
55.3,article,personalized_article_dt_df_vae_recon,train_active_time_upper,features__temporal_midline__article_dt_df__p3__sw1,0.8333,134.55,0.6817,0.0346
53.62,article,personalized_article_dt_df_pca99_spe,article_p98,features__temporal_midline__article_dt_df__p3__sw1,0.8102,122.7083,0.6555,0.039
53.13,article,personalized_article_dt_df_pca99_spe,train_active_time_upper,features__temporal_midline__article_dt_df__p3__sw1,0.8102,115.4782,0.6313,0.0475
52.09,article,personalized_article_dt_df_nlae3,article_p98,features__temporal_midline__article_dt_df__p3__sw1,0.7778,120.4789,0.6603,0.0344
51.48,article,personalized_article_dt_df_nlae3,train_active_time_upper,features__temporal_midline__article_dt_df__p3__sw1,0.7778,113.1931,0.6295,0.0403
38.6,article,personalized_article_dt_df_vae_recon,boopi_upper,features__temporal_midline__article_dt_df__p3__sw1,0.5833,49.4411,0.4716,0.0631
36.11,article,personalized_article_dt_df_pca99_spe,boopi_upper,features__temporal_midline__article_dt_df__p3__sw1,0.5741,41.6706,0.3699,0.1083
35.25,article,personalized_article_dt_df_vae_recon,train_composite_alarm_upper,features__temporal_midline__article_dt_df__p3__sw1,0.5463,27.097,0.39,0.098
35.25,article,personalized_article_dt_df_vae_recon,bootstrap_composite_alarm_upper,features__temporal_midline__article_dt_df__p3__sw1,0.5463,27.097,0.39,0.098
35.25,article,personalized_article_dt_df_vae_recon,train_event_rate_upper,features__temporal_midline__article_dt_df__p3__sw1,0.5463,27.097,0.39,0.098
31.38,article,personalized_article_dt_df_nlae3,boopi_upper,features__temporal_midline__article_dt_df__p3__sw1,0.4907,23.8706,0.3293,0.0947
27.35,article,personalized_article_dt_df_pca99_spe,bootstrap_composite_alarm_upper,features__temporal_midline__article_dt_df__p3__sw1,0.4259,28.5031,0.2976,0.0738
27.26,article,personalized_article_dt_df_pca99_spe,train_composite_alarm_upper,features__temporal_midline__article_dt_df__p3__sw1,0.4259,37.5031,0.2976,0.0738
27.26,article,personalized_article_dt_df_pca99_spe,train_event_rate_upper,features__temporal_midline__article_dt_df__p3__sw1,0.4259,37.5031,0.2976,0.0738
25.74,article,personalized_article_dt_df_nlae3,train_composite_alarm_upper,features__temporal_midline__article_dt_df__p3__sw1,0.2361,4.3731,0.071,0.1628
25.74,article,personalized_article_dt_df_nlae3,train_event_rate_upper,features__temporal_midline__article_dt_df__p3__sw1,0.2361,4.3731,0.071,0.1628
25.74,article,personalized_article_dt_df_nlae3,bootstrap_composite_alarm_upper,features__temporal_midline__article_dt_df__p3__sw1,0.2361,4.3731,0.071,0.1628"""

old_csv = """overall_score,model,features,method,source_folder,event_sensitivity,event_fp_per_24h,sample_sensitivity,event_f1
65.62,article,personalized_article_dt_df_pca99_spe,bootstrap_boxplot_upper,features__article_dt_df__p1__sw1,0.9977,292.9507,0.7868,0.0394
65.62,article,personalized_article_vc_dt_df_pca99_spe,bootstrap_boxplot_upper,features__article_vc_dt_df__p1__sw1,0.9977,292.9507,0.7868,0.0394
65.6,article,personalized_article_vc_dt_df_pca99_spe,boxplot_upper,features__article_vc_dt_df__p1__sw1,0.9977,292.7311,0.7857,0.0394
65.6,article,personalized_article_dt_df_pca99_spe,boxplot_upper,features__article_dt_df__p1__sw1,0.9977,292.7311,0.7857,0.0394
65.05,article,personalized_article_vc_dt_df_nlae3,boxplot_upper,features__article_vc_dt_df__p1__sw1,0.9962,295.1795,0.7622,0.039
64.99,article,personalized_article_vc_dt_df_vae_recon,boxplot_upper,features__article_vc_dt_df__p1__sw1,0.9939,294.3085,0.7644,0.0388
56.7,article,personalized_raw_vae_lstm,bootstrap_boxplot_upper,raw_vae_lstm__p1__sw1__seq5__pred_recon_nll,0.8636,204.1023,0.676,0.0472
56.7,article,personalized_raw_vae_lstm,boxplot_upper,raw_vae_lstm__p1__sw1__seq5__pred_recon_nll,0.8636,203.8078,0.676,0.0473
54.43,article,personalized_raw_vae_lstm,bootstrap_boxplot_upper,raw_vae_lstm__p5__sw1__seq5__pred_recon_nll,0.8227,132.2721,0.6649,0.0655
50.17,article,personalized_raw_vae_lstm,article_p98,raw_vae_lstm__p1__sw1__seq5__pred_recon_nll,0.7879,136.0504,0.539,0.1025
48.47,article,personalized_article_vc_dt_df_pca99_spe,boopi_upper,features__article_vc_dt_df__p1__sw1,0.8023,164.4887,0.4175,0.0739
44.82,article,personalized_article_vc_dt_df_vae_recon,boopi_upper,features__article_vc_dt_df__p1__sw1,0.7348,159.4282,0.4039,0.0547
38.04,article,personalized_article_vc_dt_df_nlae3,boopi_upper,features__article_vc_dt_df__p1__sw1,0.6306,123.876,0.3256,0.0341
34.52,article,personalized_raw_vae_lstm,bootstrap_upper,raw_vae_lstm__p1__sw1__seq5__pred_recon_nll,0.5555,60.8008,0.3374,0.0852
34.24,article,personalized_raw_vae_lstm,empirical_upper,raw_vae_lstm__p1__sw1__seq5__pred_recon_nll,0.551,60.2071,0.3348,0.0849
32.3,article,personalized_raw_vae_lstm,fp_target_composite_upper,raw_vae_lstm__p1__sw1__seq5__pred_recon_nll,0.5272,50.4085,0.2969,0.0936
32.3,article,personalized_raw_vae_lstm,boopi_upper,raw_vae_lstm__p1__sw1__seq5__pred_recon_nll,0.5272,50.4085,0.2969,0.0936
"""

df_new = pd.read_csv(io.StringIO(new_csv))
df_old = pd.read_csv(io.StringIO(old_csv))

# Table 1: VAE-LSTM thresholds
vae_lstm_rows = df_old[df_old['features'] == 'personalized_raw_vae_lstm']
print("TABLE 1: VAE-LSTM")
# P98, Empírico, Valor-p/bootstrap, BOOPI, Boxplot, Boxplot bootstrap, FP-target
thresh_map = {
    'article_p98': 'P98',
    'empirical_upper': 'Empírico',
    'bootstrap_upper': 'Valor-$p$/bootstrap',
    'boopi_upper': 'BOOPI',
    'boxplot_upper': 'Boxplot',
    'bootstrap_boxplot_upper': 'Boxplot bootstrap',
    'fp_target_composite_upper': 'FP-target'
}
for k, v in thresh_map.items():
    row = vae_lstm_rows[vae_lstm_rows['method'] == k]
    if len(row) > 0:
        row = row.iloc[0]
        # Sens. evento, Precisão evento (we don't have this, we can approximate or leave as --? We can leave as --), F1 evento, FP/dia, Latência (--)
        print(f"VAE-LSTM & {v} & {row['event_sensitivity']:.4f} & -- & {row['event_f1']:.4f} & {row['event_fp_per_24h']:.1f} & -- \\\\ \\hline")
        
print("\\nTABLE 2: Models")
# DT+DF (from new_csv)
print(f"DT+DF & PCA-AE & BOOPI & {df_new[(df_new['features']=='personalized_article_dt_df_pca99_spe') & (df_new['method']=='boopi_upper')].iloc[0]['sample_sensitivity']:.4f} & -- & {df_new[(df_new['features']=='personalized_article_dt_df_pca99_spe') & (df_new['method']=='boopi_upper')].iloc[0]['event_sensitivity']:.4f} & {df_new[(df_new['features']=='personalized_article_dt_df_pca99_spe') & (df_new['method']=='boopi_upper')].iloc[0]['event_f1']:.4f} & {df_new[(df_new['features']=='personalized_article_dt_df_pca99_spe') & (df_new['method']=='boopi_upper')].iloc[0]['event_fp_per_24h']:.1f} \\\\ \\hline")
print(f"DT+DF & AE-MLP & BOOPI & {df_new[(df_new['features']=='personalized_article_dt_df_nlae3') & (df_new['method']=='boopi_upper')].iloc[0]['sample_sensitivity']:.4f} & -- & {df_new[(df_new['features']=='personalized_article_dt_df_nlae3') & (df_new['method']=='boopi_upper')].iloc[0]['event_sensitivity']:.4f} & {df_new[(df_new['features']=='personalized_article_dt_df_nlae3') & (df_new['method']=='boopi_upper')].iloc[0]['event_f1']:.4f} & {df_new[(df_new['features']=='personalized_article_dt_df_nlae3') & (df_new['method']=='boopi_upper')].iloc[0]['event_fp_per_24h']:.1f} \\\\ \\hline")
print(f"DT+DF & VAE & BOOPI & {df_new[(df_new['features']=='personalized_article_dt_df_vae_recon') & (df_new['method']=='boopi_upper')].iloc[0]['sample_sensitivity']:.4f} & -- & {df_new[(df_new['features']=='personalized_article_dt_df_vae_recon') & (df_new['method']=='boopi_upper')].iloc[0]['event_sensitivity']:.4f} & {df_new[(df_new['features']=='personalized_article_dt_df_vae_recon') & (df_new['method']=='boopi_upper')].iloc[0]['event_f1']:.4f} & {df_new[(df_new['features']=='personalized_article_dt_df_vae_recon') & (df_new['method']=='boopi_upper')].iloc[0]['event_fp_per_24h']:.1f} \\\\ \\hline")

# DT+DF (but wait, what about VAE-LSTM for DT+DF? We don't have it. We can just put --)
print("DT+DF & VAE-LSTM & -- & -- & -- & -- & -- & -- \\\\ \\hline")

# VC+DT+DF (from old_csv)
print(f"VC+DT+DF & PCA-AE & BOOPI & {df_old[(df_old['features']=='personalized_article_vc_dt_df_pca99_spe') & (df_old['method']=='boopi_upper')].iloc[0]['sample_sensitivity']:.4f} & -- & {df_old[(df_old['features']=='personalized_article_vc_dt_df_pca99_spe') & (df_old['method']=='boopi_upper')].iloc[0]['event_sensitivity']:.4f} & -- & {df_old[(df_old['features']=='personalized_article_vc_dt_df_pca99_spe') & (df_old['method']=='boopi_upper')].iloc[0]['event_fp_per_24h']:.1f} \\\\ \\hline")
print(f"VC+DT+DF & AE-MLP & BOOPI & {df_old[(df_old['features']=='personalized_article_vc_dt_df_nlae3') & (df_old['method']=='boopi_upper')].iloc[0]['sample_sensitivity']:.4f} & -- & {df_old[(df_old['features']=='personalized_article_vc_dt_df_nlae3') & (df_old['method']=='boopi_upper')].iloc[0]['event_sensitivity']:.4f} & -- & {df_old[(df_old['features']=='personalized_article_vc_dt_df_nlae3') & (df_old['method']=='boopi_upper')].iloc[0]['event_fp_per_24h']:.1f} \\\\ \\hline")
print(f"VC+DT+DF & VAE & BOOPI & {df_old[(df_old['features']=='personalized_article_vc_dt_df_vae_recon') & (df_old['method']=='boopi_upper')].iloc[0]['sample_sensitivity']:.4f} & -- & {df_old[(df_old['features']=='personalized_article_vc_dt_df_vae_recon') & (df_old['method']=='boopi_upper')].iloc[0]['event_sensitivity']:.4f} & -- & {df_old[(df_old['features']=='personalized_article_vc_dt_df_vae_recon') & (df_old['method']=='boopi_upper')].iloc[0]['event_fp_per_24h']:.1f} \\\\ \\hline")
print("VC+DT+DF & VAE-LSTM & -- & -- & -- & -- & -- & -- \\\\ \\hline")

# EEG Bruto (from old_csv)
row = df_old[(df_old['features']=='personalized_raw_vae_lstm') & (df_old['method']=='boopi_upper')].iloc[0]
print(f"EEG bruto & VAE-LSTM & BOOPI & {row['sample_sensitivity']:.4f} & -- & {row['event_sensitivity']:.4f} & {row['event_f1']:.4f} & {row['event_fp_per_24h']:.1f} \\\\ \\hline")
