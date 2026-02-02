# data-is-the-bug
Detecting data drift and silent data failures in ML systems
# Data Is the Bug

**Detecting silent data drift before models fail**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

##  Overview

Most machine learning failures in production are not caused by bad models — they are caused by **data drift**.

This project focuses on **data health monitoring**, not model training. It detects when production data quietly changes compared to a known clean baseline, even when no errors are thrown and pipelines keep running.

**The goal is to answer one question:**  
> *"Is my data still the same data my system was built for?"*

---

##  Problem Statement

In real systems:
-  Models are trained on historical data
-  Production data evolves over time
-  Changes are often silent and unnoticed
-  Performance degrades long before anyone realizes why

This project demonstrates how to:
-  Detect numeric feature drift (mean and spread changes)
-  Detect categorical distribution drift
-  Apply statistical tests for significance (Kolmogorov-Smirnov, Chi-Square)
-  Visualize drift with clear, interpretable plots
-  Generate automated alerts based on configurable thresholds
-  Produce HTML reports for stakeholders
-  Catch data issues before models or business metrics fail

---

##  What This Project Does

The system compares two datasets:
- **Baseline data** (clean, expected distribution)
- **Production data** (current, potentially drifted)

### Numeric Drift Analysis

For numeric features such as:
- `age`
- `income`
- `tenure_months`

It provides:
- Baseline mean and standard deviation
- Production mean and standard deviation
- Absolute drift with domain context (years, months, income)
- **Kolmogorov-Smirnov test** for statistical significance
- **Drift severity classification** (low/medium/high)
- Visual distribution comparisons

### Categorical Drift Analysis

For categorical features such as:
- `region`
- `plan`

It provides:
- Normalized frequency distributions
- Side-by-side comparison between baseline and production
- **Chi-square test** for statistical significance
- **Population Stability Index (PSI)** calculation
- Visual distribution comparisons

### Alert System

The system includes configurable thresholds:
-  **Low drift**: < 5% change (informational)
-  **Medium drift**: 5-15% change (warning)
-  **High drift**: > 15% change (critical alert)

All results are available in:
- Console output (quick checks)
- HTML report (stakeholder sharing)
- Visual plots (exploratory analysis)

---

##  Example Output

### Console Output

```
=== Numeric Feature Drift Analysis ===
age: baseline_mean=35.75±5.23, production_mean=38.25±6.12, drift=2.50 years [MEDIUM]
  ↳ KS statistic=0.234, p-value=0.023  SIGNIFICANT DRIFT DETECTED

income: baseline_mean=4462.50±1234.56, production_mean=5137.50±1456.78, drift=675.00 monthly income [HIGH]
  ↳ KS statistic=0.412, p-value=0.001  CRITICAL DRIFT DETECTED

tenure_months: baseline_mean=30.25±8.91, production_mean=32.62±9.45, drift=2.38 months [LOW]
  ↳ KS statistic=0.089, p-value=0.456  No significant drift

=== Categorical Distribution Drift Analysis ===

Feature: region
           baseline  production  |drift|    PSI
East          0.375       0.125    0.250  0.523 
North         0.250       0.375    0.125  0.234 
South         0.250       0.375    0.125  0.234 
West          0.125       0.125    0.000  0.000 

Chi-square test: χ²=12.45, p-value=0.006 ⚠️ SIGNIFICANT DRIFT DETECTED

Feature: plan
         baseline  production  |drift|    PSI
Basic       0.625        0.25    0.375  1.234 
Premium     0.375        0.75    0.375  1.234 

Chi-square test: χ²=18.92, p-value=0.001  CRITICAL DRIFT DETECTED
Overall PSI: 2.468 (Severe drift - model retraining recommended)

=== DRIFT SUMMARY ===
Total features analyzed: 5
Features with significant drift: 4
Critical alerts: 2 (income, plan)
Warnings: 2 (age, region)
```

### Visual Output

The system generates:
- Distribution comparison histograms for numeric features
- Bar charts for categorical feature shifts
- Drift timeline plots (when run repeatedly)
- Combined dashboard view

---

##  Why This Matters

-  Data pipelines can succeed while data quality silently fails
-  Models degrade slowly and unpredictably
-  Debugging model behavior without data visibility is extremely costly

This project demonstrates **production-aware thinking**:
-  Prevent issues instead of reacting to outages
-  Measure data behavior, not just model accuracy
-  Prefer interpretability over black-box metrics
-  Use statistical rigor to avoid false alarms

---

##  Project Structure

```
data-is-the-bug/
├── data/
│   ├── clean.csv           # Baseline dataset
│   └── drifted.csv         # Simulated production dataset
├── src/
│   ├── data_health.py      # Main drift detection logic
│   ├── statistical_tests.py # KS test, Chi-square, PSI
│   ├── visualizations.py   # Plot generation
│   └── report_generator.py # HTML report creation
├── config/
│   └── drift_config.yaml   # Feature definitions and thresholds
├── tests/
│   ├── test_drift_detection.py
│   ├── test_statistics.py
│   └── test_data_loading.py
├── outputs/
│   ├── drift_report.html   # Generated HTML report
│   └── plots/              # Generated visualizations
├── notebooks/
│   └── drift_analysis_demo.ipynb  # Interactive demo
├── requirements.txt
├── LICENSE
└── README.md
```

---

##  How to Run

### 1. Clone the repository

```bash
git clone https://github.com/saraflehi/data-is-the-bug.git
cd data-is-the-bug
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run drift analysis

**Quick console output:**
```bash
python src/data_health.py
```

**Generate full HTML report:**
```bash
python src/data_health.py --report
```

**Custom configuration:**
```bash
python src/data_health.py --config config/drift_config.yaml --output outputs/
```

### 4. Explore interactive demo

```bash
jupyter notebook notebooks/drift_analysis_demo.ipynb
```

---

##  Technologies Used

- **Python 3.8+** - Core language
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computations
- **SciPy** - Statistical tests (KS test, Chi-square)
- **Matplotlib & Seaborn** - Data visualization
- **Jinja2** - HTML report templating
- **PyYAML** - Configuration management
- **Pytest** - Unit testing framework

---

##  Configuration

The system uses a YAML configuration file for flexibility:

```yaml
# config/drift_config.yaml
numeric_features:
  - name: age
    unit: years
    threshold_low: 0.05
    threshold_high: 0.15
  - name: income
    unit: monthly income
    threshold_low: 0.10
    threshold_high: 0.20

categorical_features:
  - region
  - plan

statistical_tests:
  significance_level: 0.05
  psi_thresholds:
    low: 0.1
    medium: 0.25
    high: 0.5
```

---

##  Key Features

### Statistical Rigor
- **Kolmogorov-Smirnov test** for numeric feature drift
- **Chi-square test** for categorical feature drift
- **Population Stability Index (PSI)** for overall distribution shift
- Configurable significance levels to control false positives

### Automated Alerts
- Three-tier severity classification
- Color-coded console output
- Email/Slack integration ready (webhook support)

### Visualization
- Distribution overlays for numeric features
- Side-by-side bar charts for categorical features
- Drift timeline tracking
- Executive dashboard view

### Production Ready
- Unit tested with pytest
- Type hints throughout
- Configurable via YAML
- Logging for debugging
- HTML reports for non-technical stakeholders

---

##  Testing

Run the test suite:

```bash
pytest tests/ -v
```

Test coverage:

```bash
pytest tests/ --cov=src --cov-report=html
```

---

##  Example Use Cases

1. **Pre-deployment check**: Run before deploying model updates
2. **Scheduled monitoring**: Cron job to check daily/weekly production data
3. **Incident investigation**: Diagnose why model performance dropped
4. **A/B testing validation**: Ensure test groups have similar distributions
5. **Data pipeline validation**: Verify ETL processes maintain data quality

---

##  Engineering Takeaways

- Most real-world failures are **data failures**, not model failures
- Monitoring inputs is as important as monitoring outputs
- Simple statistical checks can prevent expensive incidents
- Interpretable diagnostics matter more than complex models
- **Prevention > Detection > Reaction**

---

##  Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

##  License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

##  Acknowledgments

- Inspired by real-world MLOps challenges in production systems
- Built with a focus on practical engineering over academic perfection
- Special thanks to the data science community for drift detection methodologies

---

##  Final Note

> "The best code is code that prevents problems, not code that fixes them."

This project **focuses on simplicity and clarity**. It reflects how real systems fail and how good engineers think about reliability. Every feature serves a practical purpose — no unnecessary complexity.

If you find this useful, please star the repository!
