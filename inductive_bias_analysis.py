import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ==========================================
# 1. Data Acquisition & Preprocessing
# ==========================================
def load_and_preprocess_data():
    """
    Fetches the Tic-Tac-Toe Endgame dataset from UCI Repository.
    The dataset encodes the complete set of possible board configurations at the end of the game.
    """
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/tic-tac-toe/tic-tac-toe.data"
    columns = [f'pos_{i}' for i in range(9)] + ['class']
    
    print(f"Downloading dataset from {url}...")
    df = pd.read_csv(url, header=None, names=columns)
    
    # Separation of Features (X) and Target (y)
    X = df.drop('class', axis=1)
    y = df['class']
    
    # Encoding Target: positive -> 1, negative -> 0
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    
    # The features are categorical ('x', 'o', 'b'). 
    # We use OneHotEncoder to preserve information without imposing ordinality.
    preprocessor = ColumnTransformer(
        transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), X.columns)]
    )
    
    return X, y_enc, preprocessor

# ==========================================
# 2. Experiment Setup
# ==========================================
def run_comparison(X, y, preprocessor):
    """
    Replicates the Weka experiment using Scikit-Learn.
    Comparing:
    1. k-NN (IBk in Weka) with k=1
    2. Decision Tree (J48 equivalent)
    3. Naive Bayes
    """
    
    # Define Classifiers with specific hyperparameters to match the assignment context
    classifiers = {
        'k-NN (k=1)': KNeighborsClassifier(n_neighbors=1), # Instance-based learning
        'Decision Tree (J48-like)': DecisionTreeClassifier(criterion='entropy', random_state=42), # Hierarchical rule-based
        'Naive Bayes': GaussianNB() # Probabilistic (Independence assumption)
    }
    
    results = []
    
    # 10-Fold Stratified Cross-Validation (Standard Academic Protocol)
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    print("\nStarting 10-Fold Cross-Validation...")
    
    for name, clf in classifiers.items():
        # Create a pipeline: Preprocessing -> Model
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('classifier', clf)])
        
        # Calculate metrics
        scoring = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
        scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring)
        
        # Store mean results
        results.append({
            'Algorithm': name,
            'Accuracy': np.mean(scores['test_accuracy']),
            'Precision': np.mean(scores['test_precision_macro']),
            'Recall': np.mean(scores['test_recall_macro']),
            'F1-Score': np.mean(scores['test_f1_macro'])
        })
        
        print(f"Finished {name}: Acc={np.mean(scores['test_accuracy']):.4f}")

    return pd.DataFrame(results)

# ==========================================
# 3. Visualization
# ==========================================
def plot_results(results_df):
    """
    Generates a comparative bar chart for the algorithms.
    """
    df_melted = results_df.melt(id_vars="Algorithm", var_name="Metric", value_name="Score")
    
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    ax = sns.barplot(data=df_melted, x="Metric", y="Score", hue="Algorithm", palette="viridis")
    
    plt.title("Empirical Comparison of Inductive Biases: Tic-Tac-Toe Dataset", fontsize=14)
    plt.ylim(0.5, 1.05)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Add numerical labels
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', padding=3)
        
    plt.tight_layout()
    plt.savefig('bias_comparison.png', dpi=300)
    print("\nPlot saved as 'bias_comparison.png'")
    plt.show()

if __name__ == "__main__":
    X, y, preprocessor = load_and_preprocess_data()
    results_df = run_comparison(X, y, preprocessor)
    
    print("\n=== Final Experimental Results ===")
    print(results_df.to_string(index=False))
    
    plot_results(results_df)