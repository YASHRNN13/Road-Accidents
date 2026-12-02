# Relative Road Accident Risk Prediction from aggregated MoRTH Weather-Related record Using Machine Learning

## Overview

Road accidents are influenced by several interacting factors, including weather conditions, traffic patterns, road characteristics, geographical conditions, and human behaviour. Understanding these factors can help identify patterns associated with higher accident risk and support data-driven road-safety planning.

This project explores the application of machine learning to aggregated road accident statistics published by the Ministry of Road Transport and Highways (MoRTH), Government of India.

The system transforms historical accident and casualty counts into relative risk categories and develops machine learning models to:

- Classify accident-related observations into Low, Medium, and High relative-risk categories.
- Predict accident and casualty counts using regression models.
- Compare multiple machine learning algorithms.
- Evaluate performance using chronological validation and testing.
- Investigate model interpretability using SHAP.
- Examine the limitations of prediction under imbalanced and time-dependent data.

The project is a research prototype and is not currently intended to provide real-time accident warnings or individual-driver predictions.

## Problem Statement

Traditional accident reporting systems primarily document accidents after they occur. Historical accident statistics contain useful information, but extracting meaningful risk patterns from them requires systematic analysis.

The major challenges addressed in this project are:

1. **Class imbalance:** High-risk observations are less frequent than low-risk observations.
2. **Weather distribution imbalance:** Certain weather conditions dominate the available records.
3. **Temporal variation:** Accident patterns can change across different years.
4. **Prediction reliability:** Random train-test splitting may not accurately represent future prediction scenarios.
5. **Interpretability:** Understanding which input variables influence predictions is important for evaluating model behaviour.

The objective is to investigate whether machine learning can identify relative accident-risk patterns and estimate accident-related counts from historical aggregated data.

## Project Objectives

- Collect and prepare historical MoRTH road accident data.
- Clean duplicate records and handle missing values.
- Explore accident distributions across years, states, categories, and weather conditions.
- Construct relative risk labels using category-specific percentile thresholds.
- Train and compare classification algorithms.
- Develop regression models for accident and casualty count prediction.
- Use chronological data splitting to reduce temporal leakage.
- Evaluate generalization using forward-chaining validation.
- Explore feature importance and SHAP-based explainability.
- Document limitations and opportunities for further improvement.

## Dataset

**Primary data source:** Ministry of Road Transport and Highways (MoRTH), Government of India.

The project uses aggregated weather-related road accident records rather than individual accident-level observations.

### Dataset characteristics

| Attribute | Description |
|---|---|
| Source | Ministry of Road Transport and Highways, India |
| Data type | Aggregated statistical records |
| Raw observations | 6,390 |
| Time period | 2019–2023 |
| Geographic information | State and city fields |
| Weather information | Sunny/Clear, Rainy, Foggy/Misty, Cloudy and other conditions |
| Accident categories | Accidents, Grievously Injured, Killed, Minor Injured, Persons Injured |
| Target variables | Accident and casualty counts |
| Format | CSV |

The dataset contains aggregated counts across reporting categories. It does not represent individual accident events.

### Weather categories

The records contain weather conditions such as:

- Sunny/Clear
- Rainy
- Foggy/Misty
- Cloudy
- Dust Storm
- Hail/Sleet
- Snowfall
- Strong Wind
- Other reported conditions

The weather distribution is imbalanced, with Sunny/Clear observations representing the largest share of the dataset.

### Dataset limitations

- The data is aggregated and does not contain individual accident-level details.
- Reporting frequency and completeness may vary across regions and years.
- Weather categories are not uniformly represented.
- Aggregated counts cannot independently establish causal relationships between weather and accident occurrence.
- The dataset does not provide a complete real-time traffic or road-surface measurement system.

## Data Preprocessing

The preprocessing workflow includes the following operations:

1. Loading the raw dataset using Pandas.
2. Inspecting column names, data types, and missing values.
3. Identifying and removing exact duplicate records.
4. Examining repeated observation keys.
5. Handling missing city information in the audit copy.
6. Removing unsuitable geographic fields from the model feature set.
7. Converting and preparing numerical and categorical variables.
8. Creating derived temporal and weather-related features.
9. Encoding categorical variables for machine learning.

### Data cleaning audit

The raw dataset contained 6,390 observations.

Removing 44 exact duplicate records resulted in 6,346 observations. A subsequent deduplication step in the earlier modelling run removed 469 additional records, resulting in the 5,877-observation modelling snapshot used for the reported experimental metrics.

The additional removal requires careful validation because repeated observation keys do not necessarily represent exact duplicate records. The reported model results should therefore be treated as results from that earlier 5,877-row experimental run, not as results from a fully rerun 6,346-row pipeline.

## Feature Engineering

The model uses a combination of temporal, geographical, categorical, and derived features.

### Features used

| Feature | Description |
|---|---|
| Year | Reporting year |
| State | State-level geographical category |
| Weather | Recorded weather condition |
| Category | Accident or casualty measurement category |
| years_since_2019 | Number of years elapsed since 2019 |
| covid_year | Indicator for the year 2020 |
| is_adverse_weather | Derived indicator for adverse weather conditions |

Categorical variables are transformed using encoding before being supplied to the models.

The original modelling pipeline generated 54 encoded features. SelectKBest feature selection was used to retain the top 30 features for the tuned XGBoost classifier.

The feature `is_fatal_category` was excluded because it was considered redundant with the existing category information.

## Relative Risk Classification

A central part of this project is converting accident-related numerical counts into relative risk categories.

Instead of using arbitrary fixed thresholds, category-specific percentile thresholds are calculated from the training-period data.

### Percentile-based risk labelling

Two percentile thresholds are calculated for each accident-related category:

- **P60:** 60th percentile threshold.
- **P85:** 85th percentile threshold.

The resulting labels are:

| Condition | Risk label |
|---|---|
| Value below P60 | Low |
| Value from P60 up to P85 | Medium |
| Value at or above P85 | High |

Thresholds are calculated separately for each accident-related category using training-period observations from 2019–2021.

### Risk threshold table

| Category | P60 | P85 |
|---|---:|---:|
| Accidents | 110 | 128 |
| Grievously Injured | 33 | 43 |
| Killed | 25 | 33 |
| Minor Injured | 49 | 59 |
| Persons Injured | 86 | 100 |

These thresholds represent relative levels within the corresponding categories. They should not be interpreted as universal road-safety standards or absolute accident probabilities.

## Model Development

The project implements classification and regression approaches.

### 1. Classification models

The following models were evaluated:

**Logistic Regression**

- Used as a linear classification baseline.
- Evaluated using the three relative-risk categories.
- Hyperparameter tuning performed for the regularization parameter.

**Random Forest Classifier**

- Uses an ensemble of decision trees.
- Captures non-linear patterns and feature interactions.
- Tuned using randomized hyperparameter search.

**XGBoost Classifier**

- Uses gradient-boosted decision trees.
- Evaluated for multi-class risk classification.
- Hyperparameter optimization performed using randomized search.
- SelectKBest feature selection used to retain 30 features from the encoded feature set.

**Dummy Classifier**

- Used as a baseline to compare machine learning performance against a simple prediction strategy.

### 2. Class imbalance handling

The training dataset showed an unequal distribution across the three risk categories.

The original training distribution was:

| Risk category | Records | Percentage |
|---|---:|---:|
| Low | 2,133 | 60.94% |
| Medium | 896 | 25.60% |
| High | 471 | 13.46% |
| **Total** | **3,500** | **100%** |

Random oversampling was applied to the training data to balance the Medium and High classes with the Low class.

After oversampling:

- Low: 2,133
- Medium: 2,133
- High: 2,133
- Total: 6,399 training observations

Oversampling was applied to training data rather than the validation or test sets.

### 3. Regression models

Regression models were developed to estimate numerical accident and casualty counts.

The evaluated approaches include:

- Category Mean Baseline
- Previous-Year Mean Baseline
- Linear Regression
- XGBoost Regressor

The regression task evaluates numerical prediction performance rather than relative-risk classification.

## Experimental Setup

### Chronological data splitting

To preserve temporal ordering, the earlier experimental run used a chronological split.

| Dataset | Years | Records |
|---|---|---:|
| Training | 2019–2021 | 3,500 |
| Validation | 2022 | 1,188 |
| Testing | 2023 | 1,189 |
| **Total** | **2019–2023** | **5,877** |

The 2023 dataset was used for final evaluation in the reported experimental run.

### Hyperparameter optimization

Randomized hyperparameter search was used to identify suitable configurations.

For the classification models:

- 25 randomized trials were performed for each tuned classifier.
- Random seed: 42.
- Validation macro-F1 was used for model selection.

The tuned XGBoost classifier used the following configuration:

| Parameter | Value |
|---|---:|
| max_depth | 5 |
| learning_rate | 0.02 |
| min_child_weight | 10 |
| subsample | 0.7 |
| colsample_bytree | 1.0 |
| reg_lambda | 5 |
| gamma | 0.1 |
| n_estimators | 116 |

The tuned Logistic Regression model used C = 0.001.

The Random Forest configuration used 400 estimators, minimum samples per leaf of 10, square-root feature selection, and unrestricted maximum depth.

The XGBoost regressor was separately tuned using 20 randomized trials.

## Model Evaluation

Classification performance was measured using:

- Accuracy
- Macro-F1 score
- Weighted-F1 score
- Precision
- Recall
- Confusion Matrix

Macro-F1 is particularly important because it gives equal importance to all risk categories, including less frequent High-risk observations.

Regression performance was evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## Classification Results

The following values are from the earlier 5,877-record experimental run.

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Dummy Classifier | 0.4340 | 0.2018 | 0.2627 |
| Logistic Regression | 0.6156 | 0.5463 | 0.6195 |
| Random Forest | 0.6131 | 0.5486 | 0.6201 |
| Tuned XGBoost | 0.6131 | 0.5486 | 0.6201 |

### Interpretation

The classification models performed substantially better than the Dummy Classifier baseline.

Logistic Regression achieved the highest overall accuracy, while Random Forest and tuned XGBoost achieved the highest macro-F1 score among the evaluated models.

The results also demonstrate that overall accuracy alone does not fully describe model performance.

### XGBoost classification report

| Risk category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Low | 0.988 | 0.651 | 0.785 |
| Medium | 0.521 | 0.764 | 0.620 |
| High | 0.262 | 0.223 | 0.241 |

The High-risk category remains challenging for the classifier. Its low recall indicates that many actual High-risk observations are not correctly identified.

## Confusion Matrix

The XGBoost confusion matrix for the 2023 test set is:

| Actual / Predicted | Low | Medium | High |
|---|---:|---:|---:|
| Low | 336 | 141 | 39 |
| Medium | 4 | 343 | 102 |
| High | 0 | 174 | 50 |

This matrix highlights the difficulty of identifying High-risk observations.

In particular, 174 actual High-risk observations were predicted as Medium, demonstrating the need for further improvement in minority-class detection.

## Regression Results

The regression models were evaluated using the 2023 test set.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Category Mean Baseline | 18.2870 | 22.5743 | 0.6095 |
| Previous-Year Mean | 9.6695 | 14.1940 | 0.8456 |
| Linear Regression | 10.1635 | 12.9264 | 0.8719 |
| XGBoost Regressor | 5.9739 | 7.6997 | 0.9546 |

### Regression interpretation

The XGBoost Regressor achieved the lowest MAE and RMSE and the highest R² among the evaluated approaches.

Its average MAE across the five categories was approximately 5.97 count units.

These results indicate strong performance on the available chronological test split, but they do not establish generalization to unseen regions or future periods.

## Temporal Validation and Generalization

In addition to the chronological validation split, the project investigated multiple validation strategies.

### Validation approaches

1. **Stratified five-fold validation:** Evaluates model behaviour across folds stratified by weather.
2. **GroupKFold by state:** Evaluates performance when state groups are separated.
3. **Forward-chaining validation:** Trains on earlier years and evaluates on subsequent years.

### Recorded validation results

| Validation strategy | Model | Macro-F1 | Accuracy |
|---|---|---:|---:|
| Stratified 5-fold by weather | XGBoost | 0.5455 ± 0.0221 | 0.6397 ± 0.0177 |
| GroupKFold by state | XGBoost | 0.4633 ± 0.0385 | 0.6025 ± 0.0141 |
| Forward chaining (3 folds) | XGBoost | 0.2835 ± 0.1963 | 0.3909 ± 0.1610 |

The first forward-chaining fold, which evaluated 2020, contained only Low-risk observations. It did not contain Medium- or High-risk samples.

The lower forward-chaining performance indicates that model performance may vary significantly when evaluated under strict chronological conditions.

These results highlight the importance of temporal validation rather than relying exclusively on conventional cross-validation.

## Model Explainability

SHAP (SHapley Additive exPlanations) was included in the notebook to investigate feature contributions and improve model interpretability.

The explainability workflow includes:

- Calculating SHAP values.
- Estimating mean absolute SHAP feature importance.
- Generating class-specific summary plots.
- Examining which features contribute to individual risk-category predictions.

The SHAP analysis code is present in the experimental notebook. The final feature rankings and plots still need to be exported and verified before being reported as completed findings.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning, preprocessing and evaluation |
| XGBoost | Gradient-boosted classification and regression |
| Imbalanced-learn | Random oversampling |
| SHAP | Model explainability |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Google Colab / Jupyter Notebook | Experimental development |

## Project Workflow

```text
MoRTH Aggregated Dataset
          |
          v
     Data Loading
          |
          v
  Data Cleaning and Audit
          |
          v
    Exploratory Analysis
          |
          v
    Feature Engineering
          |
          v
  Category-wise P60/P85
     Risk Labelling
          |
          v
  Chronological Data Split
          |
          v
   Training and Oversampling
          |
          v
  Classification and Regression
          |
          v
   Model Evaluation
          |
          v
 Temporal Validation and SHAP
          |
          v
   Results and Limitations
```

## Repository Structure

A suggested repository organization is:

```text
Road-Accident-Risk-Prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── road_accident_risk_prediction.ipynb
│
├── results/
│   ├── classification/
│   ├── regression/
│   ├── confusion_matrix/
│   └── explainability/
│
├── figures/
│
├── README.md
├── requirements.txt
└── .gitignore
```

The structure above is a recommended organization. Adjust filenames to match the actual files in the repository.

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
```

Navigate to the project directory:

```bash
cd Road-Accident-Risk-Prediction
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Example dependencies:

```text
pandas
numpy
scikit-learn
xgboost
imbalanced-learn
shap
matplotlib
seaborn
jupyter
```

Open the notebook:

```bash
Google notebook
```

Run the notebook cells in sequence after placing the dataset in the expected location.

**Note:** The actual notebook may require additional dependencies or dataset path adjustments.

## Reproducibility

For reproducible experiments:

- Use the same dataset version.
- Maintain chronological ordering.
- Calculate percentile thresholds using training data only.
- Apply oversampling only to training data.
- Preserve the random seed of 42 where applicable.
- Keep validation and test data separate from model fitting.
- Record model parameters and evaluation metrics.
- Recheck the deduplication procedure before reproducing the reported 5,877-row results.

## Limitations

The current implementation has several limitations:

1. **Aggregated data:** The dataset does not contain individual accident-level observations.
2. **Limited feature coverage:** The current implemented model does not integrate a complete real-time traffic and road-surface measurement pipeline.
3. **Class imbalance:** High-risk observations remain difficult to identify.
4. **Weather imbalance:** Some weather categories contain considerably fewer observations.
5. **Temporal generalization:** Forward-chaining results are weaker than conventional validation results.
6. **Geographical generalization:** Cross-agency and independent regional evaluation is not yet established.
7. **Interpretability:** Final SHAP feature rankings and plots require verification.
8. **Data quality:** The additional deduplication step in the earlier experiment requires further auditing.

The model should not be interpreted as a causal system or a deployed accident-warning service.

## Future Improvements

Planned directions for further development include:

- Re-running the complete modelling pipeline on the audited dataset.
- Integrating traffic-volume and road-surface information.
- Evaluating independent NCRB datasets.
- Investigating Chennai and Tamil Nadu accident datasets for external evaluation.
- Improving High-risk class recall.
- Exploring alternative imbalance-handling methods.
- Performing additional time-based and geographical validation.
- Completing and documenting SHAP analysis.
- Developing a user-facing dashboard for historical risk analysis.
- Investigating real-time data integration after suitable data availability and validation.

## Research Contribution

The main contribution of this work is the investigation of relative accident-risk classification and numerical accident-count prediction using aggregated Indian road accident records.

The study emphasizes:

- Category-specific percentile-based risk labelling.
- Comparison of linear and tree-based machine learning methods.
- Separate classification and regression experiments.
- Chronological model evaluation.
- Forward-chaining validation to investigate temporal generalization.
- Examination of minority-class prediction challenges.
- Inclusion of explainability techniques in the experimental workflow.

## Disclaimer

This project is developed for academic and research purposes.

The predicted categories represent relative risk levels derived from historical aggregated counts. They do not represent the probability of an individual accident occurring.

The model is not a substitute for official road-safety assessments, emergency services, or professional traffic-management systems.

## Author

**Yash Gupta**
**Asavare Trivedi**
