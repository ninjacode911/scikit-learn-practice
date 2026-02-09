# Scikit-Learn Practice Revision Guide

This guide summarizes the key concepts and code examples found in the practice repository.

## Table of Contents

1. [Introduction](#introduction)
2. [Scikit-Learn Basics](#scikit-learn-basics)
3. [Data Preparation](#data-preparation)
4. [Metrics and Evaluation](#metrics-and-evaluation)
5. [Meta-Estimators](#meta-estimators)
6. [Matplotlib Visualization](#matplotlib-visualization)
7. [Human-Learn](#human-learn)
8. [Probability & Simulation](#probability--simulation)
9. [Optimization](#optimization)
10. [Approximate Nearest Neighbors (Annoy)](#approximate-nearest-neighbors-annoy)
11. [The Birthday Problem & Simulation](#the-birthday-problem--simulation)
12. [Python Comprehensions & Unpacking](#python-comprehensions--unpacking)
13. [Jax: High-Performance Numerical Computing](#jax-high-performance-numerical-computing)
14. [Cleanlab: Finding Label Errors](#cleanlab-finding-label-errors)
15. [Incremental Learning (partial_fit)](#incremental-learning-partial_fit)
16. [Permutation Testing (Reshuffling)](#permutation-testing-reshuffling)
17. [Data Science Pitfalls: Simpson's Paradox](#data-science-pitfalls-simpsons-paradox)
18. [CLI Applications (Typer)](#cli-applications-typer)

## Introduction

This repository contains various practice notebooks covering scikit-learn and related data science libraries.

## Scikit-Learn Basics

*Based on `scikit-learn/scikit-learn.ipynb`*

This notebook demonstrates the basic workflow of using scikit-learn for regression tasks.

### Key Concepts

1.  **Loading Data**: Using built-in datasets like `load_boston`.
2.  **Model Instantiation & Fitting**:
    *   `LinearRegression`
    *   `KNeighborsRegressor`
3.  **Prediction**: Using `.predict(X)` to generate predictions.
4.  **Pipelines**:
    *   Combining preprocessing steps (e.g., `StandardScaler`) with a model using `Pipeline`.
    *   Prevents data leakage and simplifies the workflow.
5.  **Hyperparameter Tuning**:
    *   Using `GridSearchCV` to find optimal hyperparameters (e.g., `n_neighbors` for KNN).
    *   Visualizing results with pandas DataFrame.

### Code Example

```python
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_boston
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

X, y = load_boston(return_X_y=True)

# Create a pipeline
pipe = Pipeline([
    ("scale", StandardScaler()),
    ("model", KNeighborsRegressor())
])

# Grid Search
mod = GridSearchCV(estimator=pipe,
                 param_grid={
                   'model__n_neighbors': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
                 },
                 cv=3)
mod.fit(X, y)
```

## Data Preparation

*Based on `scikit-prep/scikit-prepare.ipynb`*

Preprocessing is crucial, especially for distance-based algorithms like K-Nearest Neighbors.

### Key Concepts

1.  **Effect of Scaling**:
    *   Unscaled data can lead to distorted distance metrics.
    *   `StandardScaler`: Standardizes features by removing the mean and scaling to unit variance.
2.  **Advanced Scaling**:
    *   `QuantileTransformer(output_distribution='normal')`: Transforms features to follow a normal distribution, handling outliers better than standard scaling in some cases.
3.  **Visualization**:
    *   Visualizing decision boundaries helps understand the impact of preprocessing.

### Code Example

```python
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

# Standard Scaling
pipe_std = Pipeline([
    ("scale", StandardScaler()),
    ("model", KNeighborsClassifier())
])

# Non-linear transformation to Gaussian
pipe_quant = Pipeline([
    ("scale", QuantileTransformer(output_distribution='normal')),
    ("model", KNeighborsClassifier())
])
```

## Metrics and Evaluation

*Based on `scikit-metrics/scikit-metrics.ipynb`*

This notebook focuses on imbalanced classification (Credit Card Fraud) and custom metric optimization.

### Key Concepts

1.  **Imbalanced Data**:
    *   Handling classes with extreme imbalances (e.g., 99% vs 1%).
    *   Using `class_weight` parameter in models like `LogisticRegression`.
2.  **Custom Scoring**:
    *   Creating custom metrics to balance trade-offs (e.g., Precision vs Recall).
    *   Using `make_scorer` to wrap metric functions.
3.  **GridSearch with Multiple Metrics**:
    *   Calculating multiple metrics during GridSearch (`scoring={'prec':..., 'rec':...}`).
    *   Using `refit` to select the best model based on a specific custom metric.

### Code Example

```python
from sklearn.metrics import precision_score, recall_score, make_scorer
from sklearn.model_selection import GridSearchCV

# Custom metric scorer
def min_recall_precision(est, X, y_true, sample_weight=None):
    y_pred = est.predict(X)
    recall = recall_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    return min(recall, precision)

# Grid Search with Custom Scoring
grid = GridSearchCV(
    estimator=LogisticRegression(class_weight='balanced'),
    param_grid={'C': [0.1, 1, 10]},
    scoring={
        'precision': make_scorer(precision_score),
        'recall': make_scorer(recall_score),
        'min_both': min_recall_precision
    },
    refit='min_both',
    return_train_score=True,
    cv=10
)
```


## Meta-Estimators

*Based on `scikit-meta/scikit-meta.ipynb`*

Meta-estimators combine multiple models to improve performance.

### Key Concepts

1.  **Voting Classifier**:
    *   Combines predictions from multiple classifiers (e.g., Logistic Regression, KNN, Decision Tree).
    *   `voting='soft'`: Averages predicted probabilities.
    *   `voting='hard'`: Majority vote of predicted labels.
2.  **Ensemble Power**:
    *   Often performs better than any single individual model by reducing variance or bias.

### Code Example

```python
from sklearn.ensemble import VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

model1 = DecisionTreeClassifier()
model2 = LogisticRegression()
model3 = KNeighborsClassifier()

ensemble = VotingClassifier(
    estimators=[('dt', model1), ('lr', model2), ('knn', model3)],
    voting='soft'
)
ensemble.fit(X, y)
```

## Matplotlib Visualization

*Based on `matplotlib/matplotlib.ipynb` and `matplotlib/gif.ipynb`*

### Key Concepts

1.  **Basic Plotting**:
    *   `plt.hist()`: For looking at distributions.
    *   `plt.plot()`: For line plots.
2.  **Customization**:
    *   `plt.figure(figsize=(...))`: Set figure size.
    *   `plt.subplot()`: Create multiple plots in a grid.
    *   `plt.title()`, `plt.xlabel()`, `plt.ylabel()`: Add labels.
    *   `plt.legend()`: Add legends to distinguish multiple lines.
    *   Styling: Use arguments like `lw` (linewidth), `alpha` (transparency), and standard format strings (e.g., `'--'` for dashed lines).
3.  **Animations (`gif` library)**:
    *   Decorate a function with `@gif.frame` to define a single frame of plotting logic.
    *   Append frames to a list.
    *   Use `gif.save()` to generate the final GIF.

### Code Example

**Basic Plotting:**
```python
import matplotlib.pylab as plt
import numpy as np

x = np.linspace(0, 1, 100)
plt.figure(figsize=(10, 4))
plt.plot(x, x**2, label='squared')
plt.plot(x, x**3, label='cubed', linestyle='--')
plt.legend()
plt.title("Polynomials")
```

**Animation:**
```python
import gif
import matplotlib.pylab as plt

@gif.frame
def plot_frame(i):
    plt.scatter(i, i**2)
    plt.xlim(0, 10)
    plt.ylim(0, 100)

frames = [plot_frame(i) for i in range(10)]
gif.save(frames, "example.gif")
```

## Human-Learn

*Based on `human-learn/human-learn.ipynb`*

Human-learn (`hulearn`) allows you to turn domain knowledge and rules into scikit-learn compatible classifiers.

### Key Concepts

1.  **FunctionClassifier**:
    *   Converts a Python function (that takes a DataFrame and returns predictions) into a scikit-learn classifier.
    *   Can be used in Pipelines and GridSearchCV just like any other model.
2.  **Interactive Drawing**:
    *   `InteractiveCharts`: Allows drawing decision boundaries on plots to create rules visually.
3.  **Hybrid Approaches**:
    *   Combine rule-based systems with machine learning models.
    *   Use rules for "fallback" or "outlier" detection.

### Code Example

```python
from hulearn.classification import FunctionClassifier
from sklearn.model_selection import GridSearchCV

# Define a rule-based function
def fare_based(dataf, threshold=10):
    """
    Assume passengers who paid more than 'threshold' survived.
    """
    return np.array(dataf['fare'] > threshold).astype(int)

# Wrap it as a classifier
mod = FunctionClassifier(fare_based, threshold=10)

# Grid Search on the rule's threshold!
grid = GridSearchCV(mod,
                    cv=2,
                    param_grid={'threshold': np.linspace(0, 100, 30)},
                    scoring=['accuracy', 'precision', 'recall'],
                    refit='accuracy')
grid.fit(X, y)
```

## Probability & Simulation

*Based on `diseases/diseases.ipynb`*

Explores the mathematics of "Group Testing" (Pooled Testing) to identify rare diseases efficiently.

### Key Concepts

1.  **Group Testing Intuition**: Instead of testing everyone individually, pool samples into groups. If a group tests negative, everyone in it is negative. If positive, re-test individuals.
2.  **Optimization**:
    *   There is an optimal group size `g` that minimizes the expected number of tests.
    *   Depends heavily on the prevalence probability `p`.
    *   Formula for expected tests per person: `E(T)/N = 1/g + (1 - (1-p)^g)`.
3.  **Simulation Class**:
    *   Use Python classes to simulate the testing process over many epochs.
    *   Track metrics like number of tests performed vs. total population.

### Code Example

```python
import sympy as sp

# Symbolically find optimal group size
g, p = sp.symbols("g, p")
avg_tests = 1/g + 1 - (1-p)**g
# Differentiate and solve for g to find minimum
# ... (see notebook for symbolic derivation)
```

## Optimization

*Based on `stocks/cvxpy-stocks.ipynb`*

Uses `cvxpy` for Portfolio Optimization (Mean-Variance bounds).

### Key Concepts

1.  **Problem Setup**:
    *   Maximize: `Expected Return - Risk * (Risk Aversion)`
    *   Subject to: `Weights sum to 1`, `Weights >= 0` (no short selling).
2.  **CVXPY Syntax**:
    *   Variables: `x = cp.Variable(n)`
    *   Quad Form: `cp.quad_form(x, covariance_matrix)` represents variance/risk.
    *   Problem: `cp.Problem(cp.Maximize(obj), [constraints])`.
3.  **Efficient Frontier**:
    *   By varying the risk aversion parameter, you can plot the trade-off between return and risk.

### Code Example

```python
import cvxpy as cp

# mean_stock: vector of expected returns
# cov_stock: covariance matrix of returns
x = cp.Variable(len(mean_stock))
risk_aversion = 0.1

# Objective: Maximize Return - Penalty for Risk
objective = cp.Maximize(mean_stock @ x - risk_aversion * cp.quad_form(x, cov_stock))

# Constraints: Fully invested, long only
constraints = [cp.sum(x) == 1, x >= 0]

prob = cp.Problem(objective, constraints)
prob.solve()
optimal_weights = x.value
```

---

## 10. Approximate Nearest Neighbors (Annoy)

Annoy (Approximate Nearest Neighbors Oh Yeah) is a C++ library with Python bindings to search for points in space that are close to a given query point. 

### Indexing and Querying
```python
from annoy import AnnoyIndex
import random

f = 40  # Length of item vector
t = AnnoyIndex(f, 'angular')
for i in range(1000):
    v = [random.gauss(0, 1) for z in range(f)]
    t.add_item(i, v)

t.build(10) # 10 trees
t.save('test.ann')

# Querying
u = AnnoyIndex(f, 'angular')
u.load('test.ann') # mmap the file
print(u.get_nns_by_item(0, 10))
```

## 11. The Birthday Problem & Simulation

The birthday problem explores the probability of shared birthdays in a group.

### Simulation vs Analytical
```python
import numpy as np

def simulate_birthday(n_people, n_sims=10_000):
    count = 0
    for _ in range(n_sims):
        birthdays = np.random.randint(1, 366, n_people)
        if len(birthdays) != len(set(birthdays)):
            count += 1
    return count / n_sims
```

## 12. Python Comprehensions & Unpacking

### Comprehensions
```python
# List comprehension
[i**2 for i in range(10) if i % 2 == 0]

# Dict comprehension
{i: i**2 for i in range(5)}
```

### Unpacking & Zip
```python
# Unpacking
a, *b, c = [1, 2, 3, 4, 5]

# Zip
names = ["alice", "bob"]
scores = [10, 20]
dict(zip(names, scores))
```

## 13. Jax: High-Performance Numerical Computing

Jax provides automatic differentiation and XLA compilation for NumPy programs.

### Key Transformations
```python
from jax import grad, jit, vmap
import jax.numpy as jnp

def f(x):
    return jnp.sum(x**2)

grad_f = grad(f)
grad_f_jit = jit(grad_f)
batch_grad = vmap(grad_f_jit)
```

## 14. Cleanlab: Finding Label Errors

Identifies data quality issues using model output.

### Model Uncertainty
```python
probs = pipe.predict_proba(X)
# Samples with high entropy or near-decision-boundary probs are suspicious
```

## 15. Incremental Learning (partial_fit)

Used for out-of-core learning or streaming data.

```python
from sklearn.linear_model import SGDRegressor
mod = SGDRegressor()
mod.partial_fit(X_batch, y_batch)
```

## 16. Permutation Testing (Reshuffling)

Non-parametric testing for statistical significance.

```python
def reshuffle(df):
    return df.sample(frac=1).reset_index(drop=True)
```

## 17. Data Science Pitfalls: Simpson's Paradox

A trend appears in groups but reverses when combined. Always check for confounders (e.g., Age in survival studies).

## 18. CLI Applications (Typer)

Library for building reliable command line interfaces.

```python
import typer
app = typer.Typer()

@app.command()
def hello(name: str):
    print(f"Hello {name}")

if __name__ == "__main__":
    app()
```
