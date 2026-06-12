# Univariate Imputation using Mean and Median

This notebook demonstrates how to handle missing numerical data using **Univariate Imputation** techniques and evaluates their impact on feature distributions and statistical properties.

## Dataset

The dataset contains the following columns:

| Feature  | Description     |
| -------- | --------------- |
| Age      | Passenger age   |
| Fare     | Ticket fare     |
| Survived | Target variable |

The `Age` and `Fare` columns contain missing values.

---

## Topics Covered

### 1. Exploratory Analysis of Missing Values

```python
df.isnull().mean()
```

Calculate the percentage of missing values in each feature.

---

### 2. Train-Test Split

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

Separate training and testing data before applying imputation to avoid data leakage.

---

### 3. Mean Imputation

Replace missing values with the mean of the feature.

```python
X_train['Age_mean'] = X_train['Age'].fillna(mean_age)
```

---

### 4. Median Imputation

Replace missing values with the median of the feature.

```python
X_train['Age_median'] = X_train['Age'].fillna(median_age)
```

---

### 5. Variance Comparison

Compare how imputation affects feature variance.

```python
X_train['Age'].var()
X_train['Age_mean'].var()
X_train['Age_median'].var()
```

Observation:

* Mean and Median imputation generally reduce variance.
* Excessive missing values can significantly distort the original distribution.

---

### 6. KDE Distribution Analysis

Kernel Density Estimation (KDE) plots are used to compare:

* Original Distribution
* Mean Imputed Distribution
* Median Imputed Distribution

```python
X_train['Age'].plot(kind='kde')
```

Purpose:

* Visualize distribution changes caused by imputation.
* Determine which strategy preserves the original distribution more effectively.

---

### 7. Covariance Analysis

```python
X_train.cov()
```

Measure how imputation affects relationships between features.

---

### 8. Correlation Analysis

```python
X_train.corr()
```

Evaluate changes in feature correlation after imputation.

---

### 9. Boxplot Comparison

```python
X_train[['Age','Age_mean','Age_median']].boxplot()
```

Used to identify:

* Changes in spread
* Outlier behavior
* Distribution shifts

---

### 10. SimpleImputer

Implementation using Scikit-Learn:

```python
SimpleImputer(strategy='mean')
SimpleImputer(strategy='median')
```

Strategies:

* mean
* median
* most_frequent
* constant

---

### 11. ColumnTransformer

Apply different imputers to different columns.

```python
ColumnTransformer([
    ('Age_imputer', age_imputer, ['Age']),
    ('Fare_imputer', fare_imputer, ['Fare'])
])
```

---

### 12. Introduction to Arbitrary Value Imputation

Replace missing values using predefined constants.

Example:

```python
X_train['Age'] = X_train['Age'].fillna(99)
```

Useful when missingness itself carries information.

---

## Key Learnings

* Difference between Mean and Median Imputation
* Impact of imputation on variance
* Distribution preservation using KDE plots
* Statistical effects on covariance and correlation
* Implementation using Scikit-Learn pipelines
* Introduction to Arbitrary Value Imputation

---

## Libraries Used

```bash
pip install pandas numpy matplotlib scikit-learn
```

---

## Author

Parmeet Singh

GitHub: https://github.com/itsparmeet007
