# Multivariate Psychosocial Stress Risk Modeling

Predicts student stress risk level (**Low**, **Medium**, **High**) from psychosocial, physiological, social, environmental, and academic features using classical machine learning.

## Dataset

**Student Stress Factors: A Comprehensive Analysis** ([Kaggle — rxnach](https://www.kaggle.com/datasets/rxnach/student-stress-factors-a-comprehensive-analysis))

- 1,100 real student survey responses
- 20 features across 5 categories: Psychological (anxiety, depression, self-esteem), Physiological (sleep quality, headache, blood pressure), Social (peer pressure, bullying, social support), Environmental (noise, living conditions, safety), Academic (study load, performance)
- Target: `stress_level` (0 = Low, 1 = Medium, 2 = High) — roughly balanced

## Models

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Decision Tree** | **87.3%** | **87.8%** | **87.3%** | **87.3%** |
| Logistic Regression | 85.9% | 86.2% | 85.9% | 86.0% |
| Random Forest | 85.0% | 85.3% | 85.0% | 85.0% |
| Naive Bayes | 84.6% | 87.5% | 84.6% | 84.8% |
| SVM | 83.6% | 85.0% | 83.7% | 83.7% |
| KNN | 83.2% | 83.6% | 83.2% | 83.1% |

All models tuned via **RandomizedSearchCV** optimizing for recall. Best model selected by recall (Decision Tree, 87.3%).

### Why Recall?

In stress screening, missing a truly stressed student (false negative) is more harmful than a false alarm. Recall measures the proportion of actually stressed individuals correctly identified.

## Comparison With Other Approaches

See [COMPARISON.md](COMPARISON.md) for a detailed comparison against 3 published approaches using the same or similar datasets, as required for Kaggle-based course projects.

## Project Structure

```
stress-risk-ml/
├── data/
│   ├── real_dataset.csv             # Real Kaggle dataset (1100 students)
│   └── dataset.csv                  # Synthetic dataset (for testing)
├── src/
│   ├── data_loader.py               # Data loading + synthetic generation
│   ├── preprocessing.py             # Imputation, encoding, scaling, splitting
│   ├── feature_engineering.py       # Derived features & ANOVA selection
│   ├── models.py                    # 6 model definitions + hyperparam grids
│   ├── train.py                     # Training, CV, hyperparameter tuning
│   ├── evaluate.py                  # Metrics, comparison, all visualizations
│   ├── predict.py                   # Inference on new data
│   └── utils.py                     # Logging, save/load, project paths
├── tests/                           # 34 unit + integration tests
├── notebooks/
│   └── exploration.ipynb            # EDA notebook
├── results/
│   ├── metrics.json                 # All model scores
│   ├── models/                      # Saved .joblib models + preprocessor
│   └── plots/                       # Visualizations
├── main.py                          # Pipeline entry point
├── config.yaml                      # Configuration
├── COMPARISON.md                    # Comparison with other approaches
└── requirements.txt
```

## Setup

Requires **Python 3.10+**.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

**Run the full pipeline (real dataset):**
```bash
python main.py
```

**Skip hyperparameter tuning (faster):**
```bash
python main.py --no-tune
```

**Use synthetic dataset instead:**
```bash
python main.py --data-path data/dataset.csv
```

**Custom options:**
```bash
python main.py --samples 2000 --cv-folds 10 --seed 123 --log-level DEBUG
```

**Run inference on new data:**
```bash
python -m src.predict input.csv --model decision_tree --output predictions.csv
```

**Run tests:**
```bash
python -m pytest tests/ -v
```

## Feature Engineering

6 derived features created from raw survey data:

| Feature | Formula | Rationale |
|---|---|---|
| `psych_distress` | anxiety + depression | Combined psychological burden |
| `esteem_anxiety_ratio` | self_esteem / anxiety | Resilience indicator |
| `academic_pressure` | study_load - academic_performance | Effort-outcome gap |
| `social_vulnerability` | peer_pressure + bullying - social_support | Net social risk |
| `env_quality` | living_conditions + safety - noise | Net environment quality |
| `physical_symptoms` | headache + blood_pressure + breathing_problem | Somatic stress markers |

ANOVA F-test selects top 15 features — all 6 derived features were retained, confirming their discriminative value.

