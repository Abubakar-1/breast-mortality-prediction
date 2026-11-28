<!-- # Breast Cancer Mortality and Survival Prediction

Can machine learning help doctors predict **which breast cancer patients will not survive**, and **how long** those patients have?

This project explores both questions with ~4,000 patient records derived from the US SEER cancer registry. It covers the full workflow: domain research, data cleaning, leakage prevention, model tuning, evaluation and an honest look at where the models fall short.

Built for the *Machine Learning and Data Mining* module of my MSc in Artificial Intelligence and Digital Health at the University of Westminster.

---

## The short version

- **A model can be 85% accurate and completely useless.** Only 15% of patients in the data died, so a KNN model that predicted "alive" for everyone scored 85% accuracy while finding **none** of the patients who died. Models were therefore judged on AUC-ROC, recall and F-score for the *Dead* class instead of accuracy.
- **Logistic Regression was the strongest classifier.** After tuning with class weighting, it went from finding **18 to 113 of the 185** patients who died in the test set (recall 0.10 → 0.61, AUC 0.73). Put simply, of every 3 patients it flags as high-risk, about 1 dies. That's useful for prioritising follow-up, with doctors making the final call.
- **Combining models didn't help.** A soft-voting ensemble (NB + LR + KNN) never beat the best single model.
- **The survival-month models didn't beat a simple average.** Both decision tree regressors had a higher error than predicting the mean survival for every patient. The data lacks key predictors (treatment, HER2 status), and survival times are censored. **Conclusion: ML has potential here, but not with these features alone.**

---

## Case Study A – Predicting mortality status (Alive / Dead)

| Model | AUC-ROC | Recall (Dead) | F-score (Dead) | Precision (Dead) | Accuracy |
|---|---|---|---|---|---|
| Naive Bayes | 0.709 | 0.357 | 0.354 | 0.351 | 0.800 |
| Decision Tree (depth 4) | 0.683 | 0.049 | 0.086 | 0.375 | 0.842 |
| Logistic Regression (C = 0.01) | 0.726 | 0.097 | 0.172 | 0.750 | 0.857 |
| KNN (K = 371) | 0.709 | 0.000 | 0.000 | 0.000 | 0.847 |
| Soft-voting ensemble (NB + LR + KNN) | 0.712 | 0.254 | 0.328 | 0.461 | 0.840 |
| **Logistic Regression – tuned (class_weight = 'balanced')** | **0.729** | **0.611** | **0.404** | 0.301 | 0.724 |

*Test set: 1,208 patients (185 died). Hyperparameters were chosen by 10-fold cross-validated AUC on the training set only.*

<p align="center">
  <img src="images/roc_curves_all_models.png" width="45%" alt="ROC curves for the four classifiers">
  <img src="images/lr_confusion_matrix_before_after_tuning.png" width="53%" alt="Logistic regression confusion matrices before and after tuning">
</p>

**Why AUC first?** The goal is to *discriminate* between patients who die and those who survive. AUC measures exactly that: the probability that a randomly chosen patient who died is ranked as higher-risk than one who survived. It doesn't depend on a single decision threshold. Recall and F-score were reported alongside it, which is how the KNN failure was caught.

## Case Study B – Predicting survival months (patients who died)

| Model | RMSE (months) | MAE (months) | R² |
|---|---|---|---|
| Baseline – always predict the training mean | **24.03** | – | −0.01 |
| DT-1 – fully grown (22 levels, 414 leaves) | 32.91 | 26.03 | −0.89 |
| DT-2 – pruned to 7 levels (61 leaves) | 29.55 | 23.63 | −0.53 |

Pruning reduced the error by 10%, but both trees overfit and lose to the baseline. A cross-validated depth search showed the error rising steadily with depth (depth 1 was best), which confirms the trees memorise noise rather than learn survival patterns from these features.

### Explaining a single prediction

Every prediction from the tree can be traced. For example patient **B002589**: ER-negative → aged over 31 → ≤ 12.5 nodes examined → tumour > 32.5 mm → more than 2 nodes examined → a leaf of 17 similar past patients with an **average survival of 30.35 months**.

<p align="center">
  <img src="images/dt2_patient_B002589_path.png" width="70%" alt="Decision path of patient B002589 highlighted on the pruned tree">
</p>

---

## Approach

1. **Domain understanding.** Research-backed decisions on which variables to keep. For example, `6th_Stage` was shown to be fully derived from T and N stage (AJCC 6th-edition rules) and dropped as redundant. `Survival_Months` was excluded from classification because it would leak the outcome.
2. **Data cleaning.**
   - Merged 7 spellings of 2 outcome labels.
   - Removed impossible values (an age of 502, a tumour of −75 mm).
   - Median imputation for the few missing values.
   - IQR outlier analysis; clinically plausible extremes were kept.
   - Ordinal and binary encoding.
3. **Leakage prevention.** Stratified 70/30 split (`random_state=42`). Feature scaling fitted on the training set only. All tuning by cross-validation inside the training set.
4. **Modelling and tuning.** `GridSearchCV` (10-fold, AUC scoring) for every model, plus a comparison of all possible 3-model soft-voting ensembles.
5. **Evaluation.** Metrics chosen against the clinical goal, no-skill baselines for both tasks, and a sensitivity check on a contradictory patient record.

## Limitations

- An AUC of 0.73 is "acceptable", not excellent. The tuned model still misses about 39% of deaths and flags about 26% of survivors as high-risk.
- The data has no treatment, HER2 or comorbidity information. "Alive" only means alive at the end of follow-up (a censored outcome).
- Evaluation uses a single train/test split. A small number of missing values (17 cells) were imputed before the split, a minor leakage.
- US registry data from 2006–2010 with AJCC 6th-edition staging. The model would need external validation before any real-world use.
- The cohort is almost entirely female, and ethnicity isn't included in this version of the data, so fairness across groups couldn't be audited.
- **Next step:** survival-analysis methods (e.g. Cox regression or survival trees) suit censored survival times better than standard regression.

> ⚠️ This is an educational project, **not a clinical tool**. It must not be used to make decisions about real patients.

---

## Repository structure

```
breast-cancer-mortality-prediction/
├── README.md
├── notebook.ipynb          # full analysis: cleaning, modelling, evaluation
├── images/                 # ROC curves, confusion matrices, decision trees
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

The notebook expects the data at `data/dataset.csv`. It was also built and run in Google Colab.

## Data

The dataset isn't included in this repository. The project used a version of the **SEER Breast Cancer Data** (Teng, 2019) prepared for the module, which adds some extra fields (e.g. month of birth, occupation, blood type) and deliberate data-quality issues to clean. The original public dataset (4,024 patients, CC BY 4.0) is available from IEEE Dataport: https://doi.org/10.21227/a9qy-ph35. Using it would require minor column renaming.

## Tools

Python · pandas · NumPy · scikit-learn · matplotlib · Plotly · Google Colab

## Author

**Abubakar Abdulkadir Usman** – MSc Artificial Intelligence and Digital Health, University of Westminster
GitHub: [Abubakar-1](https://github.com/Abubakar-1)

## Reference

Teng, J. (2019) *SEER breast cancer data*. IEEE Dataport. Available at: https://doi.org/10.21227/a9qy-ph35 -->

# Breast Cancer Mortality and Survival Prediction

> 🚧 **Full project coming soon**
>
> This project was completed as assessed coursework for my MSc in Artificial Intelligence and Digital Health at the University of Westminster. To protect academic integrity and avoid any plagiarism or similarity-check issues while it's being marked, **the code, notebook and detailed results will be published here once grading is complete.**

---

## About the project

Can machine learning help doctors predict **which breast cancer patients will not survive**, and **how long** those patients have?

The project uses patient records derived from the US SEER cancer registry and covers the full machine learning workflow:

- **Domain research** to decide which clinical variables to keep
- **Data cleaning and preparation:** inconsistent labels, impossible values, missing data and encoding
- **Leakage prevention:** stratified train/test splitting and training-only feature scaling
- **Classification:** predicting mortality status with several models, tuned by cross-validation
- **Regression:** predicting survival months with decision trees
- **Evaluation and interpretation:** choosing metrics that match the clinical goal, and explaining individual predictions in plain language

## Tools

Python · pandas · NumPy · scikit-learn · matplotlib · Plotly · Google Colab

## Status

|                  |                                  |
| ---------------- | -------------------------------- |
| Project          | ✅ Completed                     |
| Grading          | ⏳ In progress                   |
| Code and results | 🔒 To be published after grading |

⭐ Star or watch this repository to be notified when the full project is released.

---

**Abubakar Abdulkadir Usman**, MSc Artificial Intelligence and Digital Health, University of Westminster
GitHub: [Abubakar-1](https://github.com/Abubakar-1)
#   b r e a s t - m o r t a l i t y - p r e d i c t i o n  
 