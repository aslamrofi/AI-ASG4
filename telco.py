import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score


def main():
    # 1. Load the dataset
    df = pd.read_csv('Telco-Customer-Churn.csv')

    # 2. Preprocess data
    df.drop('customerID', axis=1, inplace=True)  # Drop ID
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(' ', np.nan))  # Fix empty strings
    df.dropna(subset=['TotalCharges'], inplace=True)  # Drop missing values

    # 3. Separate features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn'].map({'Yes': 1, 'No': 0})  # Map Yes/No to 1/0

    # Convert categorical text data into numeric data for the model
    X = pd.get_dummies(X, drop_first=True)

    # 4. Split the dataset (70% train, 30% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 5. Build and Train Decision Tree
    # Setting max_depth=4 keeps the tree from getting too complex and unreadable
    dt = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt.fit(X_train, y_train)

    # 6. Evaluate Accuracy
    y_pred = dt.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {acc:.2%}")

    # 7. Extract Feature Importances (What factors cause churn?)
    importances = pd.Series(dt.feature_importances_, index=X.columns).sort_values(ascending=False).head(5)
    print("\nTop 5 Most Important Features Causing Churn:")
    print(importances)

    # 8. Plot and Save the Decision Tree Image
    plt.figure(figsize=(24, 12))
    plot_tree(dt, feature_names=X.columns, class_names=['No Churn', 'Churn'], filled=True, rounded=True, fontsize=10)
    plt.title(f'Decision Tree for Customer Churn (Accuracy: {acc:.2%})', fontsize=18)
    plt.tight_layout()
    plt.savefig('churn_decision_tree.png')
    plt.close()

    print("\nDecision tree image saved as 'churn_decision_tree.png'")


if __name__ == "__main__":
    main()