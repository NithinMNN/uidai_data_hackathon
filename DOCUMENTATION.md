# UIDAI Data Hackathon 2026 — Technical Documentation

**Team ID:** UIDAI_1022  
**Authors:** Nithin M, Killana Santosh  
**Version:** 1.0  
**Last Updated:** January 2026

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Understanding the Data](#2-understanding-the-data)
3. [Data Pipeline Architecture](#3-data-pipeline-architecture)
4. [Data Preprocessing](#4-data-preprocessing)
5. [Feature Engineering](#5-feature-engineering)
6. [Machine Learning Techniques](#6-machine-learning-techniques)
7. [Visualization Strategy](#7-visualization-strategy)
8. [Code Walkthrough](#8-code-walkthrough)
9. [Results Interpretation](#9-results-interpretation)
10. [Reproducibility Guide](#10-reproducibility-guide)

---

## 1. Project Overview

### 1.1 Problem Context

The Unique Identification Authority of India (UIDAI) manages Aadhaar, the world's largest biometric identity system with over 1.4 billion enrolled individuals. The system handles three main types of transactions:

| Transaction Type | Description | Why It Happens |
|------------------|-------------|----------------|
| **Enrolment** | New Aadhaar registration | Birth, first-time registration |
| **Biometric Update** | Fingerprint/iris update | Aging, injury, mandatory refresh |
| **Demographic Update** | Address/name/DOB change | Migration, marriage, corrections |

### 1.2 Objective

> Identify meaningful patterns, trends, anomalies, or predictive indicators in Aadhaar data that can support informed decision-making and system improvements.

### 1.3 Our Approach

We adopted a **multi-layered analytical framework**:

```
┌─────────────────────────────────────────────────────────────────┐
│                    ANALYTICAL LAYERS                             │
├─────────────────────────────────────────────────────────────────┤
│  DESCRIPTIVE    →  What happened?     →  Aggregation, Charts    │
│  DIAGNOSTIC     →  Why did it happen? →  Ratios, Comparisons    │
│  PREDICTIVE     →  What will happen?  →  Clustering, Anomalies  │
│  PRESCRIPTIVE   →  What should we do? →  ORI Risk Scoring       │
└─────────────────────────────────────────────────────────────────┘
```

### 1.4 Key Innovation: Operational Risk Index (ORI)

We developed a novel composite metric called **Operational Risk Index (ORI)** that combines multiple signals into a single score for prioritizing operational attention.

---

## 2. Understanding the Data

### 2.1 Dataset Structure

UIDAI provided three datasets, each split into multiple CSV files due to size:

```
data/
├── api_data_aadhar_enrolment/
│   ├── api_data_aadhar_enrolment_0_500000.csv
│   ├── api_data_aadhar_enrolment_500000_1000000.csv
│   └── api_data_aadhar_enrolment_1000000_1006029.csv
├── api_data_aadhar_biometric/
│   ├── api_data_aadhar_biometric_0_500000.csv
│   ├── ... (4 files total)
└── api_data_aadhar_demographic/
    ├── api_data_aadhar_demographic_0_500000.csv
    └── ... (5 files total)
```

### 2.2 Schema Details

#### Enrolment Dataset (~1M records)
```
┌──────────────────┬─────────────┬───────────────────────────────────┐
│ Column           │ Type        │ Description                       │
├──────────────────┼─────────────┼───────────────────────────────────┤
│ date             │ DD-MM-YYYY  │ Transaction date                  │
│ state            │ String      │ Indian state/UT name              │
│ district         │ String      │ District within state             │
│ pincode          │ Integer     │ 6-digit postal code               │
│ age_0_5          │ Integer     │ Enrolments for infants (0-5 yrs)  │
│ age_5_17         │ Integer     │ Enrolments for youth (5-17 yrs)   │
│ age_18_greater   │ Integer     │ Enrolments for adults (18+ yrs)   │
└──────────────────┴─────────────┴───────────────────────────────────┘
```

#### Biometric Update Dataset (~1.8M records)
```
┌──────────────────┬─────────────┬───────────────────────────────────┐
│ Column           │ Type        │ Description                       │
├──────────────────┼─────────────┼───────────────────────────────────┤
│ date             │ DD-MM-YYYY  │ Transaction date                  │
│ state            │ String      │ Indian state/UT name              │
│ district         │ String      │ District within state             │
│ pincode          │ Integer     │ 6-digit postal code               │
│ bio_age_5_17     │ Integer     │ Bio updates for youth (5-17 yrs)  │
│ bio_age_17_      │ Integer     │ Bio updates for adults (17+ yrs)  │
└──────────────────┴─────────────┴───────────────────────────────────┘
```

#### Demographic Update Dataset (~2M records)
```
┌──────────────────┬─────────────┬───────────────────────────────────┐
│ Column           │ Type        │ Description                       │
├──────────────────┼─────────────┼───────────────────────────────────┤
│ date             │ DD-MM-YYYY  │ Transaction date                  │
│ state            │ String      │ Indian state/UT name              │
│ district         │ String      │ District within state             │
│ pincode          │ Integer     │ 6-digit postal code               │
│ demo_age_5_17    │ Integer     │ Demo updates for youth (5-17 yrs) │
│ demo_age_17_     │ Integer     │ Demo updates for adults (17+ yrs) │
└──────────────────┴─────────────┴───────────────────────────────────┘
```

### 2.3 Data Characteristics

| Characteristic | Value | Implication |
|----------------|-------|-------------|
| Total Records | ~5M across 3 datasets | Large-scale analysis required |
| Time Span | 9 months (Mar-Nov 2025) | Captures seasonal patterns |
| Geographic Coverage | 68 states/UTs | All India representation |
| Granularity | Date × State × District × Pincode | Multiple aggregation levels possible |
| Age Brackets | 2-3 groups per dataset | Limited demographic segmentation |

### 2.4 Data Quality Observations

1. **Split Files**: Data split into chunks of 500K rows — requires concatenation
2. **Date Format**: Indian format (DD-MM-YYYY) — needs explicit parsing
3. **National Aggregates**: Rows with state="India" or "Total" — must be excluded
4. **Missing Values**: Some state-month combinations may be missing — outer joins needed
5. **Age Bracket Overlap**: Biometric uses "17+" while demographic uses "17+" — consistent

---

## 3. Data Pipeline Architecture

### 3.1 High-Level Flow

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  RAW CSVs   │───▶│   CONCAT    │───▶│  AGGREGATE  │───▶│   ANALYZE   │
│  (12 files) │    │  & PARSE    │    │ State×Month │    │  ML + VIZ   │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
                          │                  │                  │
                          ▼                  ▼                  ▼
                   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
                   │ Date Parsing│    │   Feature   │    │   Outputs   │
                   │ Month Extract│   │ Engineering │    │ CSVs + PNGs │
                   └─────────────┘    └─────────────┘    └─────────────┘
```

### 3.2 Why State × Month Aggregation?

We chose **State × Month** as our primary analytical unit for several reasons:

| Reason | Explanation |
|--------|-------------|
| **Privacy** | Individual-level analysis not possible/ethical with this data |
| **Statistical Stability** | Daily fluctuations smoothed out |
| **Interpretability** | State-level insights actionable for policy |
| **Computational Efficiency** | Reduces 5M rows to ~600 rows |
| **Pattern Detection** | Monthly trends visible across states |

**Calculation:**
- 68 states × 9 months = 612 possible state-month combinations
- After removing national aggregates and nulls: ~500 valid observations

---

## 4. Data Preprocessing

### 4.1 Loading Split Files

The data comes in split CSV files. We use **glob patterns** to find and concatenate them:

```python
def load_concat(pattern: str) -> pd.DataFrame:
    """Load and concatenate CSV files matching pattern."""
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        raise FileNotFoundError(f"No files matched: {pattern}")
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
```

**How it works:**
1. `glob.glob(pattern, recursive=True)` finds all files matching the pattern
2. `sorted()` ensures consistent ordering
3. `pd.concat()` stacks all DataFrames vertically
4. `ignore_index=True` resets the index after concatenation

**Pattern used:** `data/**/*enrolment*.csv`
- `**` = match any subdirectory
- `*enrolment*` = filename contains "enrolment"

### 4.2 Date Parsing

Indian date format (DD-MM-YYYY) must be explicitly specified:

```python
def parse_date(df: pd.DataFrame) -> pd.DataFrame:
    """Parse date column and extract month period."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
    df["month"] = df["date"].dt.to_period("M")
    return df
```

**Key points:**
- `format="%d-%m-%Y"` specifies day-month-year order
- `errors="coerce"` converts unparseable dates to NaT (Not a Time)
- `.dt.to_period("M")` extracts year-month as a Period object (e.g., "2025-03")

### 4.3 Building Totals

Each dataset has age-bracket columns. We sum them to get totals:

```python
enr["enr_total"] = enr[["age_0_5", "age_5_17", "age_18_greater"]].sum(axis=1)
bio["bio_total"] = bio[["bio_age_5_17", "bio_age_17_"]].sum(axis=1)
dem["demo_total"] = dem[["demo_age_5_17", "demo_age_17_"]].sum(axis=1)
```

**Why sum across columns?**
- Each row represents transactions at a specific date/location
- Age columns are mutually exclusive counts
- Total = sum of all age brackets

### 4.4 Aggregation to State × Month

```python
enr_sm = enr.groupby(["state", "month"], as_index=False)["enr_total"].sum()
bio_sm = bio.groupby(["state", "month"], as_index=False)["bio_total"].sum()
dem_sm = dem.groupby(["state", "month"], as_index=False)["demo_total"].sum()
```

**What this does:**
- Groups all rows by (state, month) combination
- Sums the total column within each group
- `as_index=False` keeps state/month as columns (not index)

### 4.5 Merging Datasets

```python
m = enr_sm.merge(bio_sm, on=["state", "month"], how="outer")
m = m.merge(dem_sm, on=["state", "month"], how="outer")
```

**Why outer join?**
- Some states may have enrolments but no updates in a given month
- Outer join preserves all state-month combinations from all datasets
- Missing values filled with NaN (later replaced with 0)

### 4.6 Removing National Aggregates

```python
m = m[~m["state"].str.strip().str.lower().isin(["india", "all india", "total"])].copy()
```

**Why exclude these?**
- National totals would be double-counting
- They would dominate visualizations
- State-level analysis requires state-level data only

---

## 5. Feature Engineering

### 5.1 Overview of Derived Features

We create several derived metrics to capture different aspects of operational dynamics:

```
┌─────────────────────────────────────────────────────────────────────┐
│                    FEATURE HIERARCHY                                 │
├─────────────────────────────────────────────────────────────────────┤
│  RAW COUNTS                                                          │
│  └── enr_total, bio_total, demo_total                               │
│                                                                      │
│  RATIOS (Intensity Metrics)                                          │
│  └── bio_to_enr = bio_total / enr_total                             │
│  └── demo_to_enr = demo_total / enr_total                           │
│                                                                      │
│  TEMPORAL METRICS (Momentum)                                         │
│  └── bio_mom_growth = month-over-month % change                     │
│  └── bio_roll3 = 3-month rolling average                            │
│                                                                      │
│  DERIVED SIGNALS (For ORI)                                           │
│  └── shock = |bio_total - bio_roll3|                                │
│  └── volatility = |bio_mom_growth|                                  │
└─────────────────────────────────────────────────────────────────────┘
```

### 5.2 Ratio Features

#### Bio-to-Enrolment Ratio

```python
m["bio_to_enr"] = np.where(m["enr_total"] > 0, m["bio_total"] / m["enr_total"], np.nan)
```

**Interpretation:**
- Ratio > 1: More biometric updates than new enrolments (mature population)
- Ratio < 1: More new enrolments than updates (growing coverage)
- Typical values: 5-50 (updates far exceed new enrolments)

**Why use `np.where`?**
- Prevents division by zero
- Returns NaN when enrolment is 0 (undefined ratio)

### 5.3 Growth Metrics

#### Month-over-Month Growth

```python
m["bio_mom_growth"] = m.groupby("state")["bio_total"].pct_change(fill_method=None)
```

**What this calculates:**
```
growth_t = (value_t - value_{t-1}) / value_{t-1}
```

**Example:**
- March: 100,000 updates
- April: 120,000 updates
- Growth = (120,000 - 100,000) / 100,000 = 0.20 = 20%

**Why `groupby("state")` first?**
- Growth must be calculated within each state's time series
- Without groupby, it would compare across different states

### 5.4 Rolling Averages

```python
m["bio_roll3"] = m.groupby("state")["bio_total"].rolling(3).mean().reset_index(level=0, drop=True)
```

**What this does:**
1. Groups by state
2. Calculates 3-month rolling mean
3. `reset_index(level=0, drop=True)` fixes index alignment after rolling

**Why 3 months?**
- Smooths short-term fluctuations
- Captures quarterly trends
- Balances responsiveness vs stability

**Example:**
```
Month 1: 100,000
Month 2: 110,000
Month 3: 105,000  → rolling_3 = (100+110+105)/3 = 105,000
Month 4: 120,000  → rolling_3 = (110+105+120)/3 = 111,667
```

### 5.5 Shock and Volatility

```python
ori["shock"] = (ori["bio_total"] - ori["bio_roll3"]).abs().fillna(0.0)
ori["volatility"] = ori["bio_mom_growth"].abs().fillna(0.0)
```

**Shock:** Absolute deviation from the rolling average
- High shock = unexpected surge or drop
- Low shock = stable, predictable demand

**Volatility:** Absolute growth rate
- High volatility = erratic month-to-month changes
- Low volatility = consistent growth/decline

---

## 6. Machine Learning Techniques

### 6.1 Outlier Handling

Before applying ML algorithms, we must handle extreme values:

```python
def cap_outliers(series: pd.Series, lower_q=0.01, upper_q=0.99) -> pd.Series:
    """Cap outliers at specified quantiles."""
    s = series.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    lo, hi = s.quantile(lower_q), s.quantile(upper_q)
    return s.clip(lower=lo, upper=hi)
```

**Process:**
1. Replace infinity values with NaN
2. Fill NaN with 0
3. Calculate 1st and 99th percentiles
4. Clip values outside this range

**Why cap at 1%/99%?**
- Preserves data distribution shape
- Removes only extreme outliers
- More robust than arbitrary thresholds

### 6.2 Safe Scaling

StandardScaler requires finite values. We created a robust wrapper:

```python
def safe_scale(X):
    """Scale features with robust handling of inf/nan values."""
    X = np.array(X, dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, np.percentile(X, 1, axis=0), np.percentile(X, 99, axis=0))
    return StandardScaler().fit_transform(X)
```

**StandardScaler formula:**
```
z = (x - μ) / σ
```
Where:
- μ = mean of the feature
- σ = standard deviation
- z = standardized value (mean=0, std=1)

**Why standardize?**
- KMeans uses Euclidean distance
- Features with larger scales would dominate
- Standardization puts all features on equal footing

### 6.3 KMeans Clustering

#### What is KMeans?

KMeans partitions data into k clusters by minimizing within-cluster variance:

```
┌─────────────────────────────────────────────────────────────────┐
│                    KMEANS ALGORITHM                              │
├─────────────────────────────────────────────────────────────────┤
│  1. Initialize k random centroids                               │
│  2. Assign each point to nearest centroid                       │
│  3. Recalculate centroids as mean of assigned points            │
│  4. Repeat steps 2-3 until convergence                          │
└─────────────────────────────────────────────────────────────────┘
```

#### Our Implementation

```python
state_feat = m.groupby("state").agg(
    bio_mean=("bio_total", "mean"),
    bio_std=("bio_total", "std"),
    bio_mom_mean=("bio_mom_growth", "mean"),
    ratio_mean=("bio_to_enr", "mean"),
).reset_index()

X = safe_scale(state_feat[["bio_mean", "bio_std", "bio_mom_mean", "ratio_mean"]].values)
km = KMeans(n_clusters=4, random_state=42, n_init="auto")
state_feat["cluster"] = km.fit_predict(X)
```

**Features used for clustering:**
| Feature | Interpretation |
|---------|----------------|
| `bio_mean` | Average monthly biometric updates |
| `bio_std` | Variability in monthly updates |
| `bio_mom_mean` | Average growth rate |
| `ratio_mean` | Average update intensity |

**Why k=4?**
- Rule of thumb: √(n/2) where n=68 states → ~6
- But with only 68 observations, fewer clusters are more interpretable
- 4 clusters balance granularity vs interpretability

#### Cluster Interpretation

After clustering, we interpret each cluster by examining centroids:

| Cluster | States | Characteristics |
|---------|--------|-----------------|
| 0 | Small states/UTs | Low volume, stable |
| 1 | UP, Maharashtra, Bihar | High volume, moderate growth |
| 2 | MP, WB, Rajasthan | Medium volume, high intensity |
| 3 | Very small UTs | Low volume, high volatility |

### 6.4 Principal Component Analysis (PCA)

#### What is PCA?

PCA reduces dimensionality while preserving variance:

```
┌─────────────────────────────────────────────────────────────────┐
│                    PCA CONCEPT                                   │
├─────────────────────────────────────────────────────────────────┤
│  Original: 4 features (bio_mean, bio_std, bio_mom_mean, ratio)  │
│                           ↓                                      │
│  Transformed: 2 principal components (PC1, PC2)                  │
│                           ↓                                      │
│  PC1: Direction of maximum variance                              │
│  PC2: Direction of second-most variance (orthogonal to PC1)      │
└─────────────────────────────────────────────────────────────────┘
```

#### Our Implementation

```python
pca = PCA(n_components=2, random_state=42)
Z = pca.fit_transform(X_state)
state_feat["pca1"], state_feat["pca2"] = Z[:, 0], Z[:, 1]
```

**Why 2 components?**
- Enables 2D visualization
- Typically captures 70-90% of variance
- Higher dimensions harder to visualize

**Explained Variance Ratio:**
```python
pca.explained_variance_ratio_  # e.g., [0.65, 0.20]
```
- PC1 explains 65% of variance
- PC2 explains 20% of variance
- Together: 85% of original information preserved

### 6.5 Isolation Forest (Anomaly Detection)

#### What is Isolation Forest?

Isolation Forest detects anomalies by isolating observations:

```
┌─────────────────────────────────────────────────────────────────┐
│                ISOLATION FOREST CONCEPT                          │
├─────────────────────────────────────────────────────────────────┤
│  Intuition: Anomalies are "few and different"                    │
│                                                                  │
│  Algorithm:                                                       │
│  1. Build random trees by randomly selecting features/splits     │
│  2. Anomalies require fewer splits to isolate                    │
│  3. Average path length across trees = anomaly score             │
│                                                                  │
│  Short path → Anomaly (easy to isolate)                          │
│  Long path → Normal (hard to isolate, similar to others)         │
└─────────────────────────────────────────────────────────────────┘
```

#### Our Implementation

```python
features = ["enr_total", "bio_total", "demo_total", "bio_to_enr", 
            "demo_to_enr", "bio_mom_growth", "demo_mom_growth"]

iso = IsolationForest(n_estimators=250, contamination=0.03, random_state=42)
anom_df["anom_label"] = iso.fit_predict(X_anom)
anom_df["anom_score"] = iso.decision_function(X_anom)
```

**Parameters:**
| Parameter | Value | Meaning |
|-----------|-------|---------|
| `n_estimators` | 250 | Number of isolation trees |
| `contamination` | 0.03 | Expected proportion of anomalies (3%) |
| `random_state` | 42 | Reproducibility seed |

**Output:**
- `anom_label`: -1 for anomaly, 1 for normal
- `anom_score`: Continuous score (lower = more anomalous)

### 6.6 Operational Risk Index (ORI)

#### Concept

ORI is a **composite metric** that combines multiple risk signals:

```
ORI = 0.35 × z_load + 0.25 × z_intensity + 0.25 × z_shock + 0.15 × z_volatility
```

Where each component is z-scored (standardized):

```python
def zscore(s):
    """Calculate z-score with outlier capping."""
    s = pd.to_numeric(s, errors="coerce").fillna(0.0)
    s = cap_outliers(s, 0.01, 0.99)
    mu, sd = s.mean(), s.std()
    return (s - mu) / (sd if sd > 0 else 1.0)
```

#### Components Explained

| Component | Weight | Source | Interpretation |
|-----------|--------|--------|----------------|
| **Load** | 35% | bio_total + demo_total | Total volume pressure |
| **Intensity** | 25% | bio_to_enr ratio | Updates per enrolment |
| **Shock** | 25% | |current - rolling_avg| | Deviation from trend |
| **Volatility** | 15% | |growth_rate| | Growth instability |

#### Why These Weights?

- **Load (35%)**: Primary driver of operational strain
- **Intensity (25%)**: Indicates processing complexity
- **Shock (25%)**: Unexpected demand requires rapid response
- **Volatility (15%)**: Secondary indicator of unpredictability

#### Interpretation

| ORI Score | Risk Level | Action |
|-----------|------------|--------|
| > 2.0 | High | Immediate attention required |
| 1.0 - 2.0 | Medium | Monitor closely |
| 0.0 - 1.0 | Low | Normal operations |
| < 0.0 | Below Average | Capacity available |

---

## 7. Visualization Strategy

### 7.1 Analysis Types

We implement three levels of analysis as required by the hackathon:

| Level | Variables | Example |
|-------|-----------|---------|
| **Univariate** | 1 variable | Bar chart of top states |
| **Bivariate** | 2 variables | Heatmap (state × month) |
| **Trivariate** | 3 variables | Scatter with color encoding |

### 7.2 Visualization Catalog

#### Univariate Visualizations

1. **Top 10 States Bar Chart** (`top10_bio_total.png`)
   - Shows distribution of biometric updates across states
   - Reveals geographic concentration

2. **Enrolment Age Trends** (`enrolment_age_trends.png`)
   - Grouped bar chart by age bracket over time
   - Shows demographic patterns in new registrations

#### Bivariate Visualizations

3. **Biometric Heatmap** (`bio_heatmap_top.png`)
   - State × Month matrix
   - Color intensity = update volume
   - Reveals temporal and geographic patterns

4. **Bio vs Demo Stacked** (`top10_updates_stacked.png`)
   - Compares biometric vs demographic by state
   - Shows update type distribution

5. **Youth vs Adult** (`bio_age_distribution.png`)
   - Stacked bar + line chart
   - Bar = absolute values, Line = youth share %

#### Trivariate Visualizations

6. **Volatility Scatter** (`volatility_scatter.png`)
   - X = Mean biometric updates
   - Y = Biometric volatility
   - Color = Demographic volatility

7. **State Youth Ratio** (`state_youth_ratio.png`)
   - Horizontal bar with color encoding
   - Bar length = total updates
   - Color = youth share proportion

8. **Update Mix** (`update_mix_scatter.png`)
   - X = Biometric share
   - Y = Total updates
   - Color = Cluster assignment

#### ML Visualizations

9. **KMeans Profiles** (`kmeans_profiles.png`)
   - Scatter plot of cluster assignments
   - X = Mean updates, Y = Intensity ratio

10. **PCA Clusters** (`pca_clusters.png`)
    - 2D projection of 4D feature space
    - Validates cluster separation

11. **Cluster Trends** (`cluster_trends.png`)
    - Time series by cluster
    - Shows temporal patterns per archetype

12. **Anomaly Timeseries** (`anomalies_timeseries.png`)
    - Line chart with anomaly markers
    - Highlights unusual state-months

13. **ORI Heatmap** (`ori_heatmap.png`)
    - State × Month ORI scores
    - Red = high risk, Green = low risk

### 7.3 Color Scheme Rationale

| Colormap | Used For | Interpretation |
|----------|----------|----------------|
| `YlOrRd` | Volume heatmaps | Yellow (low) → Red (high) |
| `coolwarm` | Ratio heatmaps | Blue (low) → Red (high) |
| `RdYlGn_r` | Risk heatmaps | Green (good) → Red (bad) |
| `viridis` | Continuous color | Perceptually uniform |

---

## 8. Code Walkthrough

### 8.1 File Structure

```
UIDAI Data Hackathon 2026/
├── run_uidai.py           # Main analysis script
├── requirements.txt       # Python dependencies
├── data/                  # Input data (CSV files)
├── output/                # Generated CSV files
├── figures/               # Generated PNG visualizations
├── SUBMISSION_UIDAI_Hackathon_2026.md
└── DOCUMENTATION.md       # This file
```

### 8.2 Script Organization

The script is organized into 16 numbered sections:

```python
# =============================================================================
# 1. DATA LOADING
# =============================================================================
# ... load and parse CSV files

# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================
# ... create derived metrics

# ... sections 3-16 follow same pattern
```

### 8.3 Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Single script | Easy to run, review, and debug |
| No external config | Self-contained, reproducible |
| Matplotlib over Plotly | Static images for PDF submission |
| CSV outputs | Machine-readable, easy to verify |
| DPI=200 for figures | High quality for documentation |

### 8.4 Error Handling

We handle common data issues:

```python
# Infinity values from division
series.replace([np.inf, -np.inf], np.nan)

# Missing values
.fillna(0.0)

# Type coercion
pd.to_numeric(col, errors="coerce")

# Zero division
np.where(denominator > 0, numerator / denominator, np.nan)
```

---

## 9. Results Interpretation

### 9.1 Summary Statistics

| Metric | Value | Insight |
|--------|-------|---------|
| Total States | 68 | All states/UTs covered |
| Time Period | 9 months | Mar-Nov 2025 |
| Total Enrolments | 5.4M | New registrations |
| Total Bio Updates | 70M | Biometric changes |
| Total Demo Updates | 49M | Demographic changes |
| Youth Share | 49% | Nearly half are school-age |
| Anomalies | 14 | 3% of observations flagged |
| Clusters | 4 | Distinct operational archetypes |

### 9.2 Key Findings

#### Finding 1: Youth-Driven Demand

**Observation:** 49% of biometric updates are for ages 5-17

**Implication:** 
- School-age children drive nearly half of update demand
- Likely linked to school admissions, scholarships, exam registrations
- Biometric maturation (growing children need updates)

**Recommendation:** 
- Schedule update camps aligned with academic calendar
- Prioritize child-friendly enrolment centers

#### Finding 2: Geographic Concentration

**Observation:** Top 5 states handle >50% of all update activity

**States:** Uttar Pradesh, Maharashtra, Bihar, West Bengal, Madhya Pradesh

**Implication:**
- Operational resources should be concentrated here
- Infrastructure scaling critical in these regions

#### Finding 3: Temporal Patterns

**Observation:** March 2025 shows elevated activity across multiple states

**Possible Causes:**
- End of financial year deadlines
- Academic exam season
- Government scheme enrollment deadlines

#### Finding 4: Four Operational Archetypes

| Cluster | Profile | States | Strategy |
|---------|---------|--------|----------|
| 0 | Low volume, stable | Most small states | Maintain current capacity |
| 1 | High volume, moderate growth | UP, MH, BR | Scale infrastructure |
| 2 | Medium volume, high intensity | MP, WB, RJ | Optimize processing |
| 3 | Low volume, high volatility | Small UTs | Flexible resource allocation |

### 9.3 Anomaly Analysis

Top detected anomalies:

| State | Month | Anomaly Type |
|-------|-------|--------------|
| Maharashtra | Mar-25 | Extreme intensity spike |
| Bihar | Sep-25 | 13x demographic surge |
| Rajasthan | Mar-25 | Unusual demo:bio ratio |

**Action Required:** Investigate data quality and operational events

---

## 10. Reproducibility Guide

### 10.1 Environment Setup

```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.\.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 10.2 Requirements

```
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
```

### 10.3 Running the Analysis

```bash
python run_uidai.py
```

### 10.4 Expected Output

```
============================================================
UIDAI DATA HACKATHON 2026 — PIPELINE COMPLETE
============================================================

Outputs Generated:
  CSVs: 13
  Figures: 16

Summary:
  Total States: 68
  Total Months: 9
  Total Enrolments: 5,435,702
  Total Biometric Updates: 69,763,095
  ...
```

### 10.5 Output Files

**CSV Files (13):**
- `state_month_metrics.csv` - Core analytical table
- `state_features_clusters.csv` - State-level features with clusters
- `cluster_summary.csv` - Cluster centroids
- `top_state_month_anomalies.csv` - Flagged anomalies
- `ori_state_month.csv` - ORI scores
- And 8 more...

**Figure Files (16):**
- All visualizations as PNG files at 200 DPI

---

## Appendix A: Mathematical Formulas

### A.1 Month-over-Month Growth
$$\text{Growth}_t = \frac{V_t - V_{t-1}}{V_{t-1}}$$

### A.2 Rolling Average
$$\text{Roll3}_t = \frac{V_{t-2} + V_{t-1} + V_t}{3}$$

### A.3 Z-Score
$$z = \frac{x - \mu}{\sigma}$$

### A.4 Operational Risk Index
$$\text{ORI} = 0.35 \cdot z_{\text{load}} + 0.25 \cdot z_{\text{intensity}} + 0.25 \cdot z_{\text{shock}} + 0.15 \cdot z_{\text{volatility}}$$

### A.5 KMeans Objective
$$\min_{C} \sum_{i=1}^{k} \sum_{x \in C_i} ||x - \mu_i||^2$$

---

## Appendix B: Glossary

| Term | Definition |
|------|------------|
| **Aadhaar** | 12-digit unique identity number issued by UIDAI |
| **Biometric Update** | Change to fingerprint or iris data |
| **Demographic Update** | Change to address, name, or date of birth |
| **Enrolment** | New Aadhaar registration |
| **ORI** | Operational Risk Index (our novel metric) |
| **State-Month** | Our primary analytical unit |
| **Contamination** | Expected proportion of anomalies in Isolation Forest |
| **Z-score** | Number of standard deviations from mean |

---

**END OF DOCUMENTATION**
