# Investigating Inductive Bias and Model Complexity: A Comparative Study on Highly Structured Deterministic Data

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Library](https://img.shields.io/badge/Scikit--Learn-1.0%2B-orange)](https://scikit-learn.org/)
[![Focus](https://img.shields.io/badge/Focus-Inductive_Bias-green)]()
[![Status](https://img.shields.io/badge/Status-Research_Complete-success)]()

## 📖 Abstract

In machine learning, the **"No Free Lunch" theorem** states that no single algorithm works best for every problem. The performance of an algorithm depends heavily on whether its **Inductive Bias** (the set of assumptions it uses to predict outputs) aligns with the underlying structure of the data.

This research project conducts an empirical analysis using the **Tic-Tac-Toe Endgame Dataset** (UCI) to evaluate three distinct learning paradigms:
1.  **Instance-Based Learning** (k-Nearest Neighbors)
2.  **Information-Theoretic Learning** (Decision Trees/J48)
3.  **Probabilistic Learning** (Naive Bayes)

Our experiments reveal that **k-NN ($k=1$)** achieves near-perfect accuracy (**~99%**), significantly outperforming Naive Bayes (**~70%**). This stark contrast provides a textbook example of how **feature dependencies** can violate the assumptions of probabilistic models while favoring geometric memorization in deterministic domains.

## 🧠 Theoretical Framework: Why Algorithms Fail or Succeed?

### 1. The Success of k-NN ($k=1$)
* **Inductive Bias**: Assumes that similar instances in feature space have similar labels (Local Smoothness).
* **Analysis**: The Tic-Tac-Toe dataset represents a complete, deterministic game state space. Since the data is dense and categorical, the "distance" between two board states directly correlates with the game outcome. $k=1$ effectively "memorizes" the specific board configurations, leading to **98.9% accuracy**.

### 2. The Failure of Naive Bayes
* **Inductive Bias**: Assumes that all features are **conditionally independent** given the class label.
* **Analysis**: This assumption is catastrophic for Tic-Tac-Toe. A mark in the center square is highly correlated with marks in the corners to form a winning line. The strong **spatial correlation** between features violates the independence assumption, causing Naive Bayes to fail (**~69% accuracy**).

### 3. The Trade-off of Decision Trees (J48)
* **Inductive Bias**: Prefers compact, hierarchical decision boundaries (Occam's Razor) based on Information Gain.
* **Analysis**: While Decision Trees can theoretically learn the rules, the winning conditions (e.g., "three in a row") require deep, complex trees (Disjunctive Normal Form). Standard pruning strategies (to prevent overfitting) often cut off these necessary deep branches, capping accuracy at **~85%**.

## 💻 Methodology

We replicated the standard Weka benchmarking protocol using Python and Scikit-Learn.

- **Dataset**: [Tic-Tac-Toe Endgame Data Set](https://archive.ics.uci.edu/ml/datasets/Tic-Tac-Toe+Endgame) (958 Instances, 9 Features).
- **Validation**: 10-Fold Stratified Cross-Validation.
- **Preprocessing**: One-Hot Encoding for categorical board positions ('x', 'o', 'b').

## 📊 Experimental Results

| Algorithm | Model Type | Accuracy | F1-Score | Key Observation |
| :--- | :--- | :---: | :---: | :--- |
| **k-NN ($k=1$)** | Lazy Learning | **98.96%** | **0.988** | Best Fit (Captures local geometry) |
| **Decision Tree** | Eager Learning | 85.12% | 0.825 | Good, but struggles with complex rules |
| **Naive Bayes** | Probabilistic | 69.83% | 0.672 | Poor Fit (Violates independence) |


## 🚀 How to Run

1.  **Clone the repository**
    ```bash
    git clone [https://github.com/YourUsername/Inductive-Bias-Analysis.git](https://github.com/YourUsername/Inductive-Bias-Analysis.git)
    ```

2.  **Install dependencies**
    ```bash
    pip install pandas numpy scikit-learn matplotlib seaborn
    ```

3.  **Run the experiment**
    ```bash
    python inductive_bias_analysis.py
    ```

