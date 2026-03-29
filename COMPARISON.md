# Comparison With Other Approaches

As required for Kaggle-based projects, we compare our approach against at least two other published approaches that used the same or similar student stress datasets.

## Dataset

**Student Stress Factors: A Comprehensive Analysis** by rxnach
- Source: [Kaggle](https://www.kaggle.com/datasets/rxnach/student-stress-factors-a-comprehensive-analysis)
- 1,100 students, 20 features + 1 target (stress_level: 0/1/2)
- 5 feature categories: Psychological, Physiological, Social, Environmental, Academic

---

## Approach 1: Arxiv Paper — "ML Algorithms for Detecting Mental Stress in College Students"

**Source:** [arxiv.org/html/2412.07415v1](https://arxiv.org/html/2412.07415v1)

- Dataset: 843 students, questionnaire-based (similar feature categories)
- 7 models tested, no hyperparameter tuning reported
- No feature engineering reported

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| SVM | **95%** | 93% | **97%** | 94% |
| RF | 90% | 87% | 92% | 89% |
| LR | 88% | 86% | 85% | 84% |
| DT | 87% | 85% | 88% | 86% |
| AdaBoost | 85% | 82% | 83% | 81% |
| NB | 83% | 80% | 78% | 78% |
| KNN | 80% | 77% | 75% | 76% |

**Best model:** SVM (95% accuracy)

---

## Approach 2: GitHub — Ayesha6026/Student-Stress-Level-Prediction

**Source:** [github.com/Ayesha6026/Student-Stress-Level-Prediction](https://github.com/Ayesha6026/Student-Stress-Level-Prediction)

- Dataset: Same rxnach dataset (1,100 students, 21 features)
- Models: KNN, Decision Tree, Random Forest
- Used validation matrices for model comparison
- KNN and Random Forest performed best
- Reported ~89% accuracy range for best models

---

## Approach 3: Springer Paper — "Comprehensive Analysis of Stress Factors Affecting Students"

**Source:** [Springer - Discover AI](https://link.springer.com/article/10.1007/s44163-024-00169-6)

- Dataset: Same StressLevelDataset (1,100 students)
- Focus on feature importance analysis using Random Forest
- Key finding: **Bullying** had highest importance score (0.4707), followed by social support (0.2248), peer pressure (0.1952)
- Identified psychological and physiological factors as crucial predictors

---

## Our Approach (This Project)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Decision Tree** | **87.27%** | **87.78%** | **87.32%** | **87.27%** |
| Logistic Regression | 85.91% | 86.16% | 85.91% | 85.98% |
| Random Forest | 85.00% | 85.27% | 85.02% | 84.96% |
| Naive Bayes | 84.55% | 87.50% | 84.55% | 84.82% |
| SVM | 83.64% | 85.00% | 83.72% | 83.70% |
| KNN | 83.18% | 83.57% | 83.23% | 83.14% |

**Best model by recall:** Decision Tree (87.32%)

### What We Do Differently

| Aspect | Approach 1 (Arxiv) | Approach 2 (GitHub) | Our Approach |
|---|---|---|---|
| Feature engineering | None reported | None reported | 6 derived features (psych_distress, esteem_anxiety_ratio, academic_pressure, social_vulnerability, env_quality, physical_symptoms) |
| Feature selection | None reported | None reported | ANOVA F-test (SelectKBest, top 15) |
| Hyperparameter tuning | None reported | None reported | RandomizedSearchCV (30 iterations, optimizing recall) |
| Number of models | 7 | 3 | 6 |
| Cross-validation | Not specified | Not specified | 5-fold Stratified K-Fold |
| Interpretability | Basic | Basic | SHAP values + feature importance plots |
| Inference pipeline | No | No | Yes (load model, predict on new data) |
| Test suite | No | No | 34 unit + integration tests |

### Key Observations

1. **Accuracy comparison:** Our results (83-87%) are in the same range as published approaches (80-95%). The Arxiv paper reports higher SVM accuracy (95%), but uses a different dataset (843 students from Chhattisgarh) and does not report hyperparameter tuning details.

2. **Feature importance alignment:** Our Random Forest feature importance confirms the Springer paper's finding that psychological factors (anxiety, depression → our `psych_distress`) and social factors (bullying, peer pressure → our `social_vulnerability`) are the strongest predictors.

3. **Engineering advantage:** Our derived features (composite scores for psychological distress, academic pressure, social vulnerability) capture interactions that raw features miss. The ANOVA feature selection retained all 6 derived features, confirming their discriminative power.

4. **Recall focus:** Unlike other approaches that optimize for accuracy, we explicitly optimize for recall — appropriate for stress screening where false negatives (missing a stressed student) are more costly than false positives.

---

## References

1. Gupta, A. et al. "Machine Learning Algorithms for Detecting Mental Stress in College Students." arXiv:2412.07415, 2024.
2. Ayesha6026. "Student-Stress-Level-Prediction." GitHub, 2024. https://github.com/Ayesha6026/Student-Stress-Level-Prediction
3. Thakur, A. et al. "Comprehensive analysis of stress factors affecting students: a machine learning approach." Discover Artificial Intelligence, Springer, 2024.
4. rxnach. "Student Stress Factors: A Comprehensive Analysis." Kaggle Dataset, 2023. https://www.kaggle.com/datasets/rxnach/student-stress-factors-a-comprehensive-analysis
