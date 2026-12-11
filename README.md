# Predicting Car Insurance Claims Using Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hjarrar14/Predicting-Car-Insurance-Claims-Using-Machine-Learning/blob/main/Car_Insurance.ipynb)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-classification-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-red)

Machine learning project that predicts whether a car insurance customer will file a claim. It helps to understand which customer and vehicle features are linked to claims, for better risk assessment and pricing.

**Author:** Hisham Jarrar

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Data Cleaning](#data-cleaning)
4. [Exploratory Data Analysis](#exploratory-data-analysis)
5. [Preprocessing](#preprocessing)
6. [Modeling](#modeling)
7. [Results](#results)
8. [Feature Importance](#feature-importance)
9. [Conclusion](#conclusion)
10. [Tools](#tools)

---

<a id="project-overview"></a>

## Project Overview

**Goal:** build a classification model that predicts `OUTCOME` (1 = the customer filed a claim, 0 = no claim).

**What was done:**
1. Cleaned the data with Pandas and NumPy.
2. Explored the data with charts and statistics.
3. Built a preprocessing pipeline (scaling, ordinal encoding, one-hot encoding).
4. Trained a Random Forest classifier and checked its feature importance.
5. Reduced the number of features (feature selection) and tested PCA.
6. Used KMeans clustering (elbow method and silhouette score) and added the cluster as a feature.
7. Built a Neural Network with Keras/TensorFlow and tuned it with Keras Tuner.

**Best test accuracy: about 84%.**

---

<a id="dataset"></a>

## Dataset

- **File:** `Car_Insurance_Claim.csv`
- **Size:** 10,000 rows (one row = one customer) and 18 columns (17 features + the target)
- **Target:** `OUTCOME`
  - `0` = no claim: 6,867 customers (68.7%)
  - `1` = claim: 3,133 customers (31.3%)
- No data dictionary came with the dataset, so the table below describes the values found in the data.

| Column | Type | Values in the data |
|---|---|---|
| `AGE` | Ordinal | 16-25, 26-39, 40-64, 65+ |
| `GENDER` | Categorical | female, male |
| `RACE` | Categorical | majority, minority |
| `DRIVING_EXPERIENCE` | Ordinal | 0-9y, 10-19y, 20-29y, 30y+ |
| `EDUCATION` | Ordinal | none, high school, university |
| `INCOME` | Ordinal | poverty, working class, middle class, upper class |
| `CREDIT_SCORE` | Numeric | 0.05 to 0.96 |
| `VEHICLE_OWNERSHIP` | Binary | 0 / 1 |
| `VEHICLE_YEAR` | Ordinal | before 2015, after 2015 |
| `MARRIED` | Binary | 0 / 1 |
| `CHILDREN` | Binary | 0 / 1 |
| `POSTAL_CODE` | Numeric | 4 different codes |
| `ANNUAL_MILEAGE` | Numeric | 2,000 to 22,000 |
| `VEHICLE_TYPE` | Categorical | sedan, sports car |
| `SPEEDING_VIOLATIONS` | Numeric | 0 to 22 |
| `DUIS` | Numeric | 0 to 6 |
| `PAST_ACCIDENTS` | Numeric | 0 to 15 |
| `OUTCOME` | Target | 0 / 1 |

---

<a id="data-cleaning"></a>

## Data Cleaning

| Check | Finding | What was done |
|---|---|---|
| Missing values | 1,939 in total: `CREDIT_SCORE` (982) and `ANNUAL_MILEAGE` (957) | Filled with the **median**, because the data is spread out and has outliers |
| Duplicates | 23 rows flagged as duplicated | Checked only (rows were kept) |
| Inconsistent categories | None found | No change needed |
| Impossible numeric values | None found | No change needed |

---

<a id="exploratory-data-analysis"></a>

## Exploratory Data Analysis

The analysis used histograms and boxplots for numeric features, count plots for categorical features, plots of each feature against the target, a pairplot, and a correlation heatmap.

**Main findings:**

- **Driving experience:** customers with 0-9 years of driving experience have the highest claim rate. The claim rate goes down as experience goes up.
- **Vehicle year:** about 40% of vehicles made before 2015 had a claim.
- Most customers drive a sedan (95.2%), are in the majority race group (90.1%), and live in the same postal code (69.4% in `10238`).

**Correlation with the target (`OUTCOME`):**

| Feature | Correlation |
|---|---:|
| `VEHICLE_OWNERSHIP` | -0.38 |
| `CREDIT_SCORE` | -0.31 |
| `PAST_ACCIDENTS` | -0.31 |
| `SPEEDING_VIOLATIONS` | -0.29 |
| `MARRIED` | -0.26 |
| `CHILDREN` | -0.23 |
| `DUIS` | -0.19 |
| `ANNUAL_MILEAGE` | +0.18 |
| `POSTAL_CODE` | +0.10 |

No single feature has a strong linear link with the target. Because of this, a Random Forest was chosen as the first model.

---

<a id="preprocessing"></a>

## Preprocessing

The data was split into **75% train (7,500 rows)** and **25% test (2,500 rows)** with `random_state=42`. A `ColumnTransformer` was used:

| Pipeline | Columns | Steps |
|---|---|---|
| Numeric | `CREDIT_SCORE`, `POSTAL_CODE`, `ANNUAL_MILEAGE`, `SPEEDING_VIOLATIONS`, `DUIS`, `PAST_ACCIDENTS` | StandardScaler |
| Ordinal | `AGE`, `DRIVING_EXPERIENCE`, `EDUCATION`, `INCOME`, `VEHICLE_YEAR` | OrdinalEncoder (with a fixed order) → StandardScaler |
| One-hot | `GENDER`, `RACE`, `VEHICLE_TYPE` | OneHotEncoder |
| Passthrough | `VEHICLE_OWNERSHIP`, `MARRIED`, `CHILDREN` | No change (already 0/1) |

---

<a id="modeling"></a>

## Modeling

### 1. Random Forest with all features
A default Random Forest was trained first. It fits the training data perfectly (accuracy 1.00) but gets only 0.83 on the test data, which means **overfitting**.

### 2. Feature selection
`SequentialFeatureSelector` (forward selection with a Decision Tree, 2-fold CV) selected the **10 best features**:

`POSTAL_CODE`, `DUIS`, `DRIVING_EXPERIENCE`, `VEHICLE_YEAR`, `GENDER_female`, `GENDER_male`, `VEHICLE_TYPE_sedan`, `VEHICLE_TYPE_sports car`, `VEHICLE_OWNERSHIP`, `MARRIED`

With these 10 features, the gap between train and test is much smaller (0.86 vs. 0.84).

### 3. PCA
PCA with **3 components** was applied to the 10 selected features. The 3 components explain about **68.5%** of the variance (29.5%, 19.8%, 19.2%).

### 4. KMeans clustering
The elbow method and the silhouette score were used for 2 to 10 clusters. **3 clusters** were chosen, and the cluster label was added to the data as a new feature (11 features in total).

### 5. Neural Network (Keras/TensorFlow)
- **Basic model:** 1 hidden layer (10 neurons, ReLU) and a sigmoid output, Adam optimizer, binary cross-entropy loss, early stopping on `val_accuracy`.
- **Tuned model:** tuned with **Keras Tuner (Hyperband)** for the number of units, the dropout rate, and the optimizer.
  - Best settings: `units=25`, `dropout=0.4`, `optimizer=rmsprop`

---

<a id="results"></a>

## Results

### Test data (2,500 customers)

| Model | Accuracy | Precision (claim) | Recall (claim) | F1 (claim) |
|---|---:|---:|---:|---:|
| Random Forest (all features) | 0.83 | 0.76 | 0.68 | 0.72 |
| Random Forest (10 selected features) | 0.84 | 0.76 | 0.72 | 0.74 |
| Random Forest (PCA, 3 components) | 0.84 | 0.76 | 0.72 | 0.74 |
| Random Forest (10 features + cluster) | 0.84 | 0.76 | 0.72 | 0.74 |
| Neural Network (basic) | 0.836 | 0.753 | 0.705 | 0.73 |
| **Neural Network (tuned)** | **0.843** | **0.755** | **0.732** | **0.74** |

"Claim" means the class `OUTCOME = 1`.

### Overfitting check (Random Forest)

| Model | Train accuracy | Test accuracy |
|---|---:|---:|
| All features | 1.00 | 0.83 |
| 10 selected features | 0.86 | 0.84 |

---

<a id="feature-importance"></a>

## Feature Importance

Permutation importance was calculated on the test data for the Random Forest.

| Feature | All features | 10 selected features |
|---|---:|---:|
| `DRIVING_EXPERIENCE` | 0.05 | 0.13 |
| `VEHICLE_OWNERSHIP` | 0.05 | 0.05 |
| `VEHICLE_YEAR` | 0.04 | 0.04 |
| `POSTAL_CODE` | 0.01 | 0.02 |

**Main insight:** `DRIVING_EXPERIENCE`, `VEHICLE_OWNERSHIP`, and `VEHICLE_YEAR` are the most important features for predicting a claim. Less driving experience and older vehicles go with a higher claim rate.

---

<a id="conclusion"></a>

## Conclusion

- Selecting 10 features removed most of the overfitting of the Random Forest (test accuracy from 0.83 to 0.84).
- PCA and the cluster feature did not change the test accuracy of the Random Forest (0.84).
- The **tuned Neural Network** had the highest test accuracy (**84.3%**), with a recall of 73% for customers who filed a claim. The Random Forest with 10 features is very close.

---
<a id="tools"></a>

## Tools

- **Language:** Python
- **Data:** pandas, NumPy
- **Visualization:** matplotlib, seaborn
- **Machine learning:** scikit-learn (Pipeline, ColumnTransformer, RandomForestClassifier, SequentialFeatureSelector, PCA, KMeans, permutation importance)
- **Deep learning:** TensorFlow / Keras, Keras Tuner

---
## Repository Files

| File | Description |
|---|---|
| `Car_Insurance.ipynb` | Full project: cleaning, EDA, preprocessing, Random Forest, feature selection, PCA, KMeans, Neural Network |
| `README.md` | Project documentation |
