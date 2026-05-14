# Amazon Reviews NLP Intelligence Project

## Overview
This project builds an end-to-end NLP pipeline to clean Amazon reviews, engineer text features, train a sentiment model, and surface decision-ready insights through a lightweight desktop console and executive-ready reporting.

## Business Impact (Actionable Insights)
- Identify categories and brands driving positive sentiment and prioritize inventory and merchandising
- Detect negative drivers early and inform product quality fixes and vendor negotiations
- Track sentiment drift over time to support campaign effectiveness and customer experience KPIs
- Provide an evidence-backed narrative for leadership updates and investment decisions

## Repository Structure
- [app.py](app.py): Desktop console for quick review of datasets and reports
- [scripts](scripts): Pipeline scripts for data audit, preprocessing, feature engineering, and modeling
- [data](data): Raw and processed datasets
- [reports](reports): Quality, preprocessing, and modeling reports

## Quickstart
Create and activate a virtual environment, then install dependencies from your project requirements (if available):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the desktop console:

```bash
python app.py
```

## Pipeline Execution
Run the scripts in order to reproduce the pipeline outputs:

```bash
python scripts/audit_and_clean_reviews.py
python scripts/preprocess_text.py
python scripts/feature_engineering.py
python scripts/model_and_evaluate.py
```

## Executive Metrics (Placeholder)
These values are placeholders. Replace with computed results after analysis.

| Metric | Value |
| --- | --- |
| Total reviews | TBD |
| Ratings distribution (1-5) | TBD |
| Net Sentiment Score (NSS) | TBD |
| Avg polarity | TBD |
| Avg subjectivity | TBD |
| Top 10 meaningful words | TBD |

## Reports
- Data quality summary: [reports/quality_report.json](reports/quality_report.json)
- Text preprocessing report: [reports/text_preprocessing_report.md](reports/text_preprocessing_report.md)
- Modeling and evaluation report: [reports/modeling_and_evaluation_report.md](reports/modeling_and_evaluation_report.md)

## Presentation (Marp)
If you plan to generate a Marp deck, include:
- Sentiment distribution (doughnut chart or ASCII/diagram alternative)
- Most frequent words (bar chart or table)
- NSS highlights (big number callout)
- 10-phase project architecture (Mermaid timeline)
- Business impact slide focused on actions and ROI

## Notes
- The default processed dataset path is configured in [app.py](app.py).
- Reports and artifacts are written into [reports](reports) and [data](data).
