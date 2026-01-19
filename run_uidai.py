"""
UIDAI Data Hackathon 2026 — Analysis Pipeline
Unlocking Societal Trends in Aadhaar Enrolment and Updates
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "output")
FIG_DIR = os.path.join(BASE_DIR, "figures")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def load_concat(pattern: str) -> pd.DataFrame:
    """Load and concatenate CSV files matching pattern."""
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        raise FileNotFoundError(f"No files matched: {pattern}")
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)


def parse_date(df: pd.DataFrame) -> pd.DataFrame:
    """Parse date column and extract month period."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
    df["month"] = df["date"].dt.to_period("M")
    return df


def cap_outliers(series: pd.Series, lower_q=0.01, upper_q=0.99) -> pd.Series:
    """Cap outliers at specified quantiles."""
    s = series.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    lo, hi = s.quantile(lower_q), s.quantile(upper_q)
    return s.clip(lower=lo, upper=hi)


def safe_scale(X):
    """Scale features with robust handling of inf/nan values."""
    X = np.array(X, dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, np.percentile(X, 1, axis=0), np.percentile(X, 99, axis=0))
    return StandardScaler().fit_transform(X)


def zscore(s):
    """Calculate z-score with outlier capping."""
    s = pd.to_numeric(s, errors="coerce").fillna(0.0)
    s = cap_outliers(s, 0.01, 0.99)
    mu, sd = s.mean(), s.std()
    return (s - mu) / (sd if sd > 0 else 1.0)


# =============================================================================
# 1. DATA LOADING
# =============================================================================
enr = load_concat(os.path.join(DATA_DIR, "**", "*enrolment*.csv"))
bio = load_concat(os.path.join(DATA_DIR, "**", "*biometric*.csv"))
dem = load_concat(os.path.join(DATA_DIR, "**", "*demographic*.csv"))

enr = parse_date(enr)
bio = parse_date(bio)
dem = parse_date(dem)

# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================
enr["enr_total"] = enr[["age_0_5", "age_5_17", "age_18_greater"]].sum(axis=1)
bio["bio_total"] = bio[["bio_age_5_17", "bio_age_17_"]].sum(axis=1)
dem["demo_total"] = dem[["demo_age_5_17", "demo_age_17_"]].sum(axis=1)

enr_sm = enr.groupby(["state", "month"], as_index=False)["enr_total"].sum()
bio_sm = bio.groupby(["state", "month"], as_index=False)["bio_total"].sum()
dem_sm = dem.groupby(["state", "month"], as_index=False)["demo_total"].sum()

m = enr_sm.merge(bio_sm, on=["state", "month"], how="outer")
m = m.merge(dem_sm, on=["state", "month"], how="outer")
m = m[~m["state"].str.strip().str.lower().isin(["india", "all india", "total"])].copy()

for c in ["enr_total", "bio_total", "demo_total"]:
    m[c] = pd.to_numeric(m[c], errors="coerce").fillna(0.0)

m = m.sort_values(["state", "month"]).reset_index(drop=True)

m["bio_to_enr"] = np.where(m["enr_total"] > 0, m["bio_total"] / m["enr_total"], np.nan)
m["demo_to_enr"] = np.where(m["enr_total"] > 0, m["demo_total"] / m["enr_total"], np.nan)
m["bio_mom_growth"] = m.groupby("state")["bio_total"].pct_change(fill_method=None)
m["demo_mom_growth"] = m.groupby("state")["demo_total"].pct_change(fill_method=None)
m["bio_roll3"] = m.groupby("state")["bio_total"].rolling(3).mean().reset_index(level=0, drop=True)
m["demo_roll3"] = m.groupby("state")["demo_total"].rolling(3).mean().reset_index(level=0, drop=True)

m.to_csv(os.path.join(OUT_DIR, "state_month_metrics.csv"), index=False)

# =============================================================================
# 3. UNIVARIATE ANALYSIS
# =============================================================================
tot_bio = m.groupby("state")["bio_total"].sum().sort_values(ascending=False).head(10)
plt.figure(figsize=(10, 4))
tot_bio.plot(kind="bar")
plt.title("Top 10 States by Total Biometric Updates")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "top10_bio_total.png"), dpi=200)
plt.close()

# =============================================================================
# 4. BIVARIATE ANALYSIS - HEATMAPS
# =============================================================================
top_states = m.groupby("state")["bio_total"].sum().sort_values(ascending=False).head(15).index
pivot = m[m["state"].isin(top_states)].pivot_table(
    index="state", columns="month", values="bio_total", aggfunc="sum", fill_value=0
)

plt.figure(figsize=(12, 5))
im = plt.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
plt.colorbar(im, label="Biometric Updates")
plt.yticks(range(len(pivot.index)), pivot.index)
plt.xticks(range(len(pivot.columns)), [str(c) for c in pivot.columns], rotation=45, ha="right")
plt.title("Biometric Updates Heatmap (Top 15 States × Month)")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "bio_heatmap_top.png"), dpi=200)
plt.close()

# =============================================================================
# 5. KMEANS CLUSTERING
# =============================================================================
state_feat = m.groupby("state").agg(
    bio_mean=("bio_total", "mean"),
    bio_std=("bio_total", "std"),
    bio_mom_mean=("bio_mom_growth", "mean"),
    ratio_mean=("bio_to_enr", "mean"),
).reset_index()

for c in ["bio_mean", "bio_std", "bio_mom_mean", "ratio_mean"]:
    state_feat[c] = pd.to_numeric(state_feat[c], errors="coerce").fillna(0.0)
    state_feat[c] = state_feat[c].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    state_feat[c] = cap_outliers(state_feat[c])

X = safe_scale(state_feat[["bio_mean", "bio_std", "bio_mom_mean", "ratio_mean"]].values)
k = 4 if len(state_feat) >= 12 else 3
km = KMeans(n_clusters=k, random_state=42, n_init="auto")
state_feat["cluster"] = km.fit_predict(X)
state_feat.to_csv(os.path.join(OUT_DIR, "state_features_clusters.csv"), index=False)

plt.figure(figsize=(7, 5))
for cl in sorted(state_feat["cluster"].unique()):
    sub = state_feat[state_feat["cluster"] == cl]
    plt.scatter(sub["bio_mean"], sub["ratio_mean"], label=f"Cluster {cl}")
plt.title("State Operational Profiles (KMeans)")
plt.xlabel("Mean Monthly Biometric Updates")
plt.ylabel("Mean Bio/Enrolment Ratio")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "kmeans_profiles.png"), dpi=200)
plt.close()

# =============================================================================
# 6. ANOMALY DETECTION
# =============================================================================
anom_df = m.copy()
features = ["enr_total", "bio_total", "demo_total", "bio_to_enr", "demo_to_enr", 
            "bio_mom_growth", "demo_mom_growth"]

for c in features:
    if c not in anom_df.columns:
        anom_df[c] = np.nan
    anom_df[c] = pd.to_numeric(anom_df[c], errors="coerce")

anom_df.replace([np.inf, -np.inf], np.nan, inplace=True)
anom_df[features] = anom_df[features].fillna(0.0)

for c in features:
    anom_df[c] = cap_outliers(anom_df[c], 0.01, 0.99)

X_anom = safe_scale(anom_df[features].values)
iso = IsolationForest(n_estimators=250, contamination=0.03, random_state=42)
anom_df["anom_label"] = iso.fit_predict(X_anom)
anom_df["anom_score"] = iso.decision_function(X_anom)

top_anom = anom_df.sort_values("anom_score").head(25)[["state", "month"] + features + ["anom_score"]]
top_anom.to_csv(os.path.join(OUT_DIR, "top_state_month_anomalies.csv"), index=False)

top_state = m.groupby("state")["bio_total"].sum().sort_values(ascending=False).index[0]
ts = anom_df[anom_df["state"] == top_state].sort_values("month")

plt.figure(figsize=(10, 4))
plt.plot(ts["month"].astype(str), ts["bio_total"], label="Bio Total")
anom_points = ts[ts["anom_label"] == -1]
plt.scatter(anom_points["month"].astype(str), anom_points["bio_total"], label="Anomalies")
plt.title(f"Biometric Updates with Detected Anomalies — {top_state}")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "anomalies_timeseries.png"), dpi=200)
plt.close()

# =============================================================================
# 7. TRIVARIATE ANALYSIS - INTENSITY HEATMAP
# =============================================================================
pivot_ratio = m[m["state"].isin(top_states)].pivot_table(
    index="state", columns="month", values="bio_to_enr", aggfunc="mean"
).fillna(0.0)

plt.figure(figsize=(12, 5))
im = plt.imshow(pivot_ratio.values, aspect="auto", cmap="coolwarm")
plt.colorbar(im, label="Bio/Enrolment Ratio")
plt.yticks(range(len(pivot_ratio.index)), pivot_ratio.index)
plt.xticks(range(len(pivot_ratio.columns)), [str(c) for c in pivot_ratio.columns], rotation=45, ha="right")
plt.title("Biometric Update Intensity Heatmap (Top 15 States × Month)")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "bio_to_enr_heatmap.png"), dpi=200)
plt.close()

# =============================================================================
# 8. PCA VISUALIZATION
# =============================================================================
feat_cols = ["bio_mean", "bio_std", "bio_mom_mean", "ratio_mean"]
X_state = safe_scale(state_feat[feat_cols].values)

pca = PCA(n_components=2, random_state=42)
Z = pca.fit_transform(X_state)
state_feat["pca1"], state_feat["pca2"] = Z[:, 0], Z[:, 1]

plt.figure(figsize=(7, 5))
for cl in sorted(state_feat["cluster"].unique()):
    sub = state_feat[state_feat["cluster"] == cl]
    plt.scatter(sub["pca1"], sub["pca2"], label=f"Cluster {cl}")
plt.title("PCA View of State Operational Profiles")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "pca_clusters.png"), dpi=200)
plt.close()

cluster_summary = state_feat.groupby("cluster")[feat_cols].mean().reset_index()
cluster_summary.to_csv(os.path.join(OUT_DIR, "cluster_summary.csv"), index=False)

# =============================================================================
# 9. OPERATIONAL RISK INDEX (ORI)
# =============================================================================
ori = m.copy()
ori["total_updates"] = ori["bio_total"] + ori["demo_total"]
ori["load"] = ori["total_updates"].fillna(0.0)
ori["intensity"] = ori["bio_to_enr"].fillna(0.0)
ori["shock"] = (ori["bio_total"] - ori["bio_roll3"]).abs().fillna(0.0)
ori["volatility"] = ori["bio_mom_growth"].abs().fillna(0.0)

ori["z_load"] = zscore(ori["load"])
ori["z_intensity"] = zscore(ori["intensity"])
ori["z_shock"] = zscore(ori["shock"])
ori["z_vol"] = zscore(ori["volatility"])

w_load, w_int, w_shock, w_vol = 0.35, 0.25, 0.25, 0.15
ori["ORI"] = w_load * ori["z_load"] + w_int * ori["z_intensity"] + w_shock * ori["z_shock"] + w_vol * ori["z_vol"]

ori_out = ori[["state", "month", "ORI", "load", "intensity", "shock", "volatility"]].copy()
ori_out.to_csv(os.path.join(OUT_DIR, "ori_state_month.csv"), index=False)

top_ori = ori_out.sort_values("ORI", ascending=False).head(25)
top_ori.to_csv(os.path.join(OUT_DIR, "top_ori_state_month.csv"), index=False)

top_states_updates = ori.groupby("state")["total_updates"].sum().sort_values(ascending=False).head(15).index
pivot_ori = ori[ori["state"].isin(top_states_updates)].pivot_table(
    index="state", columns="month", values="ORI", aggfunc="mean"
).fillna(0.0)

plt.figure(figsize=(12, 5))
im = plt.imshow(pivot_ori.values, aspect="auto", cmap="RdYlGn_r")
plt.colorbar(im, label="ORI Score")
plt.yticks(range(len(pivot_ori.index)), pivot_ori.index)
plt.xticks(range(len(pivot_ori.columns)), [str(c) for c in pivot_ori.columns], rotation=45, ha="right")
plt.title("Operational Risk Index (ORI) Heatmap — Top 15 States × Month")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "ori_heatmap.png"), dpi=200)
plt.close()

# =============================================================================
# 10. UPDATE MIX ANALYSIS
# =============================================================================
mix = m.copy()
mix["total_updates"] = mix["bio_total"] + mix["demo_total"]
mix["bio_share"] = np.where(mix["total_updates"] > 0, mix["bio_total"] / mix["total_updates"], np.nan)
mix["demo_share"] = np.where(mix["total_updates"] > 0, mix["demo_total"] / mix["total_updates"], np.nan)
mix = mix.merge(state_feat[["state", "cluster"]], on="state", how="left")

plt.figure(figsize=(7, 5))
for cl in sorted(mix["cluster"].dropna().unique()):
    sub = mix[mix["cluster"] == cl]
    plt.scatter(sub["bio_share"], sub["total_updates"], label=f"Cluster {int(cl)}", alpha=0.6)
plt.title("Update Mix: Biometric Share vs Total Updates")
plt.xlabel("Biometric Share of Total Updates")
plt.ylabel("Total Updates")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "update_mix_scatter.png"), dpi=200)
plt.close()

mix.to_csv(os.path.join(OUT_DIR, "state_month_update_mix.csv"), index=False)

# =============================================================================
# 11. CLUSTER TRENDS
# =============================================================================
cluster_month = mix.groupby(["cluster", "month"], as_index=False).agg(
    bio_total=("bio_total", "sum"),
    demo_total=("demo_total", "sum"),
    total_updates=("total_updates", "sum"),
    n_states=("state", "nunique")
).dropna(subset=["cluster"])

plt.figure(figsize=(10, 5))
for cl in sorted(cluster_month["cluster"].unique()):
    sub = cluster_month[cluster_month["cluster"] == cl].sort_values("month")
    plt.plot(sub["month"].astype(str), sub["bio_total"], marker="o", label=f"Cluster {int(cl)}")
plt.title("Cluster-wise Biometric Update Trends Over Time")
plt.xlabel("Month")
plt.ylabel("Total Biometric Updates")
plt.xticks(rotation=45, ha="right")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "cluster_trends.png"), dpi=200)
plt.close()

cluster_month.to_csv(os.path.join(OUT_DIR, "cluster_month_trends.csv"), index=False)

# =============================================================================
# 12. TOP STATES COMPARISON
# =============================================================================
tot_updates = m.groupby("state")[["bio_total", "demo_total"]].sum()
tot_updates["total"] = tot_updates["bio_total"] + tot_updates["demo_total"]
tot_updates = tot_updates.sort_values("total", ascending=False).head(10)

plt.figure(figsize=(10, 5))
x = range(len(tot_updates))
w = 0.35
plt.bar([i - w/2 for i in x], tot_updates["bio_total"], w, label="Biometric", color="steelblue")
plt.bar([i + w/2 for i in x], tot_updates["demo_total"], w, label="Demographic", color="coral")
plt.xticks(x, tot_updates.index, rotation=45, ha="right")
plt.title("Top 10 States: Biometric vs Demographic Updates")
plt.ylabel("Total Updates")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "top10_updates_stacked.png"), dpi=200)
plt.close()

# =============================================================================
# 13. VOLATILITY ANALYSIS
# =============================================================================
vol_state = m.groupby("state").agg(
    bio_volatility=("bio_mom_growth", lambda x: x.abs().mean()),
    demo_volatility=("demo_mom_growth", lambda x: x.abs().mean()),
    bio_mean=("bio_total", "mean")
).reset_index()
vol_state = vol_state.replace([np.inf, -np.inf], np.nan).fillna(0.0)

plt.figure(figsize=(8, 5))
sc = plt.scatter(vol_state["bio_mean"], vol_state["bio_volatility"],
                 c=vol_state["demo_volatility"], cmap="viridis", alpha=0.7, s=60)
plt.colorbar(sc, label="Demo Volatility")
plt.xlabel("Mean Biometric Updates")
plt.ylabel("Biometric Growth Volatility")
plt.title("State-Level Volatility Analysis (Trivariate)")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "volatility_scatter.png"), dpi=200)
plt.close()

vol_state.to_csv(os.path.join(OUT_DIR, "state_volatility.csv"), index=False)

# =============================================================================
# 14. NATIONAL TRENDS
# =============================================================================
national = m.groupby("month", as_index=False).agg(
    bio_total=("bio_total", "sum"),
    demo_total=("demo_total", "sum"),
    enr_total=("enr_total", "sum")
).sort_values("month")

fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.bar(national["month"].astype(str), national["enr_total"], alpha=0.4, label="Enrolments", color="gray")
ax1.set_ylabel("Enrolments", color="gray")
ax1.tick_params(axis="y", labelcolor="gray")
ax1.set_xticklabels(national["month"].astype(str), rotation=45, ha="right")

ax2 = ax1.twinx()
ax2.plot(national["month"].astype(str), national["bio_total"], marker="o", color="steelblue", label="Biometric")
ax2.plot(national["month"].astype(str), national["demo_total"], marker="s", color="coral", label="Demographic")
ax2.set_ylabel("Updates")
ax2.legend(loc="upper right")

plt.title("National Monthly Trends: Enrolments vs Updates")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "national_trends.png"), dpi=200)
plt.close()

national.to_csv(os.path.join(OUT_DIR, "national_monthly.csv"), index=False)

# =============================================================================
# 15. AGE-BRACKET SOCIETAL ANALYSIS
# =============================================================================
enr_age = enr.groupby("month")[["age_0_5", "age_5_17", "age_18_greater"]].sum().reset_index()
enr_age["month_str"] = enr_age["month"].astype(str)

plt.figure(figsize=(10, 5))
x = range(len(enr_age))
w = 0.25
plt.bar([i - w for i in x], enr_age["age_0_5"], w, label="Age 0-5", color="#2ecc71")
plt.bar([i for i in x], enr_age["age_5_17"], w, label="Age 5-17", color="#3498db")
plt.bar([i + w for i in x], enr_age["age_18_greater"], w, label="Age 18+", color="#9b59b6")
plt.xticks(x, enr_age["month_str"], rotation=45, ha="right")
plt.title("New Aadhaar Enrolments by Age Bracket")
plt.ylabel("Enrolments")
plt.xlabel("Month")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "enrolment_age_trends.png"), dpi=200)
plt.close()

bio_age = bio.groupby("month")[["bio_age_5_17", "bio_age_17_"]].sum().reset_index()
bio_age["month_str"] = bio_age["month"].astype(str)
bio_age["youth_share"] = bio_age["bio_age_5_17"] / (bio_age["bio_age_5_17"] + bio_age["bio_age_17_"])

fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.bar(bio_age["month_str"], bio_age["bio_age_5_17"], label="Youth (5-17)", color="#3498db", alpha=0.7)
ax1.bar(bio_age["month_str"], bio_age["bio_age_17_"], bottom=bio_age["bio_age_5_17"],
        label="Adult (17+)", color="#e74c3c", alpha=0.7)
ax1.set_ylabel("Biometric Updates")
ax1.set_xlabel("Month")
ax1.legend(loc="upper left")
ax1.tick_params(axis='x', rotation=45)

ax2 = ax1.twinx()
ax2.plot(bio_age["month_str"], bio_age["youth_share"] * 100, marker="o", color="black", linewidth=2)
ax2.set_ylabel("Youth Share (%)")
ax2.set_ylim(0, 50)

plt.title("Biometric Updates: Youth vs Adult Distribution")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "bio_age_distribution.png"), dpi=200)
plt.close()

bio_state_age = bio.groupby("state")[["bio_age_5_17", "bio_age_17_"]].sum().reset_index()
bio_state_age["youth_ratio"] = bio_state_age["bio_age_5_17"] / (bio_state_age["bio_age_5_17"] + bio_state_age["bio_age_17_"])
bio_state_age["total_bio"] = bio_state_age["bio_age_5_17"] + bio_state_age["bio_age_17_"]
bio_state_age = bio_state_age.sort_values("total_bio", ascending=False).head(20)

plt.figure(figsize=(10, 6))
colors = plt.cm.RdYlGn(bio_state_age["youth_ratio"])
plt.barh(bio_state_age["state"], bio_state_age["total_bio"], color=colors)
plt.xlabel("Total Biometric Updates")
plt.ylabel("State")
plt.title("Top 20 States: Biometric Updates (Color = Youth Share)")
sm = plt.cm.ScalarMappable(cmap="RdYlGn", norm=plt.Normalize(
    vmin=bio_state_age["youth_ratio"].min(), vmax=bio_state_age["youth_ratio"].max()
))
sm.set_array([])
plt.colorbar(sm, ax=plt.gca(), label="Youth Share")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "state_youth_ratio.png"), dpi=200)
plt.close()

bio_state_age.to_csv(os.path.join(OUT_DIR, "state_age_demographics.csv"), index=False)

# =============================================================================
# 16. DISTRICT ANALYSIS
# =============================================================================
bio_district = bio.groupby(["state", "district"])["bio_total"].sum().reset_index()
bio_district = bio_district.sort_values("bio_total", ascending=False).head(20)

plt.figure(figsize=(10, 6))
labels = bio_district["district"] + " (" + bio_district["state"].str[:3] + ")"
plt.barh(labels, bio_district["bio_total"], color="steelblue")
plt.xlabel("Total Biometric Updates")
plt.title("Top 20 Districts by Biometric Update Volume")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "top_districts.png"), dpi=200)
plt.close()

bio_district.to_csv(os.path.join(OUT_DIR, "top_districts.csv"), index=False)

# =============================================================================
# SUMMARY
# =============================================================================
summary_stats = {
    "Total States": m["state"].nunique(),
    "Total Months": m["month"].nunique(),
    "Total Enrolments": m["enr_total"].sum(),
    "Total Biometric Updates": m["bio_total"].sum(),
    "Total Demographic Updates": m["demo_total"].sum(),
    "Anomalies Detected": (anom_df["anom_label"] == -1).sum(),
    "Clusters": state_feat["cluster"].nunique(),
    "Youth Bio Updates (5-17)": bio["bio_age_5_17"].sum(),
    "Adult Bio Updates (17+)": bio["bio_age_17_"].sum()
}
pd.DataFrame([summary_stats]).T.to_csv(os.path.join(OUT_DIR, "summary_stats.csv"), header=["Value"])

print("\n" + "=" * 60)
print("UIDAI DATA HACKATHON 2026 — PIPELINE COMPLETE")
print("=" * 60)
print("\nOutputs Generated:")
print("  CSVs:", len([f for f in os.listdir(OUT_DIR) if f.endswith(".csv")]))
print("  Figures:", len([f for f in os.listdir(FIG_DIR) if f.endswith(".png")]))
print("\nSummary:")
for k, v in summary_stats.items():
    print(f"  {k}: {v:,.0f}" if isinstance(v, (int, float)) else f"  {k}: {v}")
