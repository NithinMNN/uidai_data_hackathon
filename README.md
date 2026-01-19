# UIDAI Data Hackathon 2026

Unlocking Societal Trends in Aadhaar Enrolment and Updates: A Multi-Dimensional Analysis Using Machine Learning

## Team

- **Team ID:** UIDAI_1022
- **Members:** Nithin M, Killana Santosh

## Overview

This project analyzes UIDAI's Aadhaar enrolment and update datasets to uncover societal trends, operational patterns, and anomalies using machine learning techniques.

### Key Features

- **KMeans Clustering:** Identifies 4 distinct state operational archetypes
- **Isolation Forest:** Detects anomalous state-month combinations
- **PCA Visualization:** Validates cluster separation in reduced dimensions
- **Operational Risk Index (ORI):** Novel composite metric for prioritizing operational attention

### Key Findings

- ~70M biometric updates and ~49M demographic updates across 68 states over 9 months
- Youth (5-17) account for 49% of biometric updates
- 14 anomalous state-month combinations detected
- Top 5 states handle >50% of all update activity

## Project Structure

```
├── run_uidai.py           # Main analysis pipeline
├── requirements.txt       # Python dependencies
├── DOCUMENTATION.md       # Detailed technical documentation
├── data/                  # Input datasets (not tracked)
├── output/                # Generated CSV files
└── figures/               # Generated visualizations
```

## Quick Start

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/uidai_data_hackathon.git
cd uidai_data_hackathon

# Create virtual environment
python -m venv .venv
.\.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Place data files in data/ directory

# Run analysis
python run_uidai.py
```

## Requirements

- Python 3.10+
- pandas >= 2.0.0
- numpy >= 1.24.0
- matplotlib >= 3.7.0
- scikit-learn >= 1.3.0

## Outputs

### CSV Files (13)
- `state_month_metrics.csv` - Core analytical table
- `state_features_clusters.csv` - State clustering results
- `ori_state_month.csv` - Operational Risk Index scores
- And more...

### Visualizations (16)
- Heatmaps, scatter plots, bar charts, time series
- All saved at 200 DPI in `figures/`

## Documentation

See [DOCUMENTATION.md](DOCUMENTATION.md) for detailed technical documentation including:
- Data preprocessing steps
- Feature engineering rationale
- ML algorithm explanations
- Results interpretation

## License

This project was created for UIDAI Data Hackathon 2026.
