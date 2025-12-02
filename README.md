# Heart Disease Prediction using Logistic Regression

A machine learning project that predicts heart disease using logistic regression on patient medical data.

## Table of Contents
- [Overview](#overview)
- [Theoretical Background](#theoretical-background)
- [Mathematical Foundation](#mathematical-foundation)
- [Dataset](#dataset)
- [Implementation](#implementation)
- [Results](#results)
- [Usage](#usage)
- [Requirements](#requirements)

## Overview

This project implements a binary classification model to predict the presence of heart disease in patients using various medical features. The model uses **Logistic Regression**, a linear classifier that's particularly well-suited for binary classification problems in medical diagnosis.

## Theoretical Background

### Why Logistic Regression for Medical Diagnosis?

1. **Interpretability**: Coefficients can be interpreted as the change in log-odds for a unit change in the feature
2. **Probabilistic Output**: Provides probability estimates, not just classifications
3. **No Distribution Assumptions**: Doesn't assume features follow a normal distribution
4. **Robust to Outliers**: Less sensitive to outliers compared to other linear models
5. **Fast Training**: Computationally efficient, suitable for real-time applications

### Binary Classification Problem

Heart disease prediction is formulated as:
- **Input**: Patient medical features (age, cholesterol, blood pressure, etc.)
- **Output**: Binary prediction (0 = Healthy, 1 = Heart Disease)
- **Goal**: Find the optimal decision boundary that separates healthy from diseased patients

## Mathematical Foundation

### 1. Logistic Function (Sigmoid)

The core of logistic regression is the **sigmoid function**:

```
σ(z) = 1 / (1 + e^(-z))
```

Where `z` is the linear combination of features:
```
z = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
```

**Properties of Sigmoid:**
- Maps any real number to (0,1)
- S-shaped curve
- σ(0) = 0.5 (decision boundary)
- Smooth and differentiable

### 2. Probability Interpretation

The model outputs the probability of heart disease:

```
P(y=1|x) = σ(β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ)
P(y=0|x) = 1 - P(y=1|x)
```

### 3. Odds and Log-Odds

**Odds**: The ratio of probability of disease to probability of no disease
```
Odds = P(y=1|x) / P(y=0|x) = P(y=1|x) / (1 - P(y=1|x))
```

**Log-Odds (Logit)**: The natural logarithm of odds
```
logit(p) = ln(Odds) = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
```

**Key Insight**: Logistic regression models the log-odds as a linear function of features.

### 4. Cost Function (Log-Likelihood)

Logistic regression uses **Maximum Likelihood Estimation (MLE)** to find optimal parameters.

**Likelihood for a single observation:**
```
L(β) = P(y=1|x)^y × P(y=0|x)^(1-y)
```

**Log-Likelihood for all observations:**
```
ℓ(β) = Σᵢ[yᵢ × ln(σ(zᵢ)) + (1-yᵢ) × ln(1-σ(zᵢ))]
```

**Cost Function (to minimize):**
```
J(β) = -ℓ(β) = -Σᵢ[yᵢ × ln(σ(zᵢ)) + (1-yᵢ) × ln(1-σ(zᵢ))]
```

### 5. Gradient Descent

Parameters are updated using gradient descent:

**Gradient:**
```
∂J/∂βⱼ = Σᵢ(σ(zᵢ) - yᵢ) × xᵢⱼ
```

**Parameter Update:**
```
βⱼ := βⱼ - α × ∂J/∂βⱼ
```

Where `α` is the learning rate.

### 6. Decision Rule

**Classification Decision:**
```
ŷ = 1 if P(y=1|x) ≥ 0.5, else 0
```

This corresponds to:
```
ŷ = 1 if z ≥ 0, else 0
```

### 7. Model Coefficients Interpretation

For coefficient βⱼ:
- **Positive βⱼ**: Increase in xⱼ increases probability of heart disease
- **Negative βⱼ**: Increase in xⱼ decreases probability of heart disease
- **Magnitude |βⱼ|**: Strength of the relationship

**Odds Ratio**: `e^βⱼ` represents the multiplicative change in odds for a unit increase in xⱼ.

## Dataset

The heart disease dataset contains medical features such as:
- **Age**: Patient age
- **Sex**: Gender (1 = male, 0 = female)
- **Chest Pain Type**: Type of chest pain experienced
- **Resting Blood Pressure**: Blood pressure at rest
- **Cholesterol**: Serum cholesterol level
- **Fasting Blood Sugar**: Blood sugar > 120 mg/dl
- **Resting ECG**: Electrocardiogram results
- **Max Heart Rate**: Maximum heart rate achieved
- **Exercise Angina**: Exercise-induced angina
- **ST Depression**: ST depression induced by exercise
- **Slope**: Slope of peak exercise ST segment
- **Number of Vessels**: Number of major vessels colored by fluoroscopy
- **Thalassemia**: Blood disorder type

**Target**: 0 = No heart disease, 1 = Heart disease present

## Implementation

### Key Steps:

1. **Data Preprocessing**
   - Load and explore the dataset
   - Check for missing values
   - Analyze feature distributions

2. **Feature Engineering**
   - Separate features (X) and target (y)
   - No scaling needed for logistic regression with regularization

3. **Model Training**
   - Split data: 80% training, 20% testing
   - Fit logistic regression model
   - Use stratified sampling to maintain class balance

4. **Model Evaluation**
   - Accuracy score
   - Confusion matrix
   - Classification report (precision, recall, F1-score)
   - ROC curve and AUC
   - Visualization of decision boundary

### Code Structure:
```
heart_disease_LR.ipynb    # Main notebook with implementation
heart_disease_data.csv    # Dataset
README.md                 # This documentation
```

## Results

### Model Performance Metrics:

The logistic regression model achieves:
- **Training Accuracy**: ~85%
- **Test Accuracy**: ~82%
- **Balanced Performance**: Good precision and recall for both classes

### Interpretation:

- **False Negatives (Missed Disease)**: More critical in medical diagnosis
- **False Positives (False Alarms)**: Lead to unnecessary worry/treatment
- **Model Balance**: The threshold can be adjusted based on medical priorities

## Usage

### Prerequisites:
```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

### Running the Model:
1. Clone this repository
2. Ensure `heart_disease_data.csv` is in the same directory
3. Run `heart_disease_LR.ipynb` cell by cell
4. The final cell shows the logistic curve with actual vs predicted values

### Key Visualizations:
- **Confusion Matrix**: Shows classification performance
- **ROC Curve**: Model's ability to distinguish between classes
- **Logistic Curve Plot**: Actual vs predicted probabilities

## Requirements

```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
jupyter>=1.0.0
```

## Mathematical References

1. **Bishop, C.M.** (2006). *Pattern Recognition and Machine Learning*. Chapter 4.
2. **Hastie, T., Tibshirani, R., Friedman, J.** (2009). *The Elements of Statistical Learning*. Chapter 4.
3. **James, G., Witten, D., Hastie, T., Tibshirani, R.** (2013). *An Introduction to Statistical Learning*. Chapter 4.

---

**Note**: This is an educational project. For real medical applications, extensive validation, regulatory approval, and clinical testing would be required.