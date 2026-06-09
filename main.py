import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree


def main():
    print("Loading data...")
    # 1. Load data
    df = pd.read_csv('Iris.csv')

    # Drop Id column as it's not a useful feature
    df = df.drop('Id', axis=1)

    # 2. Separate Features (X) and Target (y)
    X = df.drop('Species', axis=1)
    y = df['Species']

    # 3. Split the data (70% training, 30% testing)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 4. Initialize all the models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=200),
        'SVC (Linear Kernel)': SVC(kernel='linear'),
        'Gaussian Naive Bayes': GaussianNB(),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=3),
        'Decision Tree': DecisionTreeClassifier(random_state=42)
    }

    results = []

    print("Training models and generating confusion matrices...")
    # 5. Train each model, evaluate, and save confusion matrices
    for name, model in models.items():
        # Train the model
        model.fit(X_train, y_train)

        # Make predictions
        y_pred = model.predict(X_test)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='micro')
        recall = recall_score(y_test, y_pred, average='micro')
        f1 = f1_score(y_test, y_pred, average='micro')

        # Store results
        results.append({
            'Model': name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1
        })

        # Create and save Confusion Matrix plot
        cm = confusion_matrix(y_test, y_pred)
        cm_df = pd.DataFrame(cm, index=y.unique(), columns=y.unique())

        plt.figure(figsize=(6, 4))
        sns.heatmap(cm_df, annot=True, cmap='Blues', fmt='g')
        plt.title(f'{name}\nAccuracy: {accuracy:.3f}')
        plt.ylabel('Actual Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()

        # Save the plot as an image in your PyCharm project folder
        filename = name.replace(" ", "_").replace("-(", "").replace(")", "") + "_cm.png"
        plt.savefig(filename)
        plt.close()  # Close to prevent overlapping plots

    # 6. Create the final Comparison Table
    results_df = pd.DataFrame(results).sort_values(by='Accuracy', ascending=False).reset_index(drop=True)

    print("\n" + "=" * 50)
    print("FINAL MODEL COMPARISON:")
    print("=" * 50)
    print(results_df)
    print("=" * 50 + "\n")

    # 7. Plot the Accuracy Comparison Bar Chart
    print("Generating accuracy comparison chart...")
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x='Accuracy', y='Model', data=results_df, palette='viridis', hue='Model', legend=False)
    plt.title('Model Accuracy Comparison')
    plt.xlim(0, 1.1)  # Set x-axis limit slightly above 1 for label padding

    # Add number labels to the bars
    for i, v in enumerate(results_df['Accuracy']):
        ax.text(v + 0.01, i, f"{v:.3f}", color='black', va='center')

    plt.tight_layout()
    plt.savefig('Accuracy_Comparison_Chart.png')
    plt.close()

    # 8. Plot the Decision Tree mapping
    print("Generating Decision Tree diagram...")
    dt_model = models['Decision Tree']
    plt.figure(figsize=(15, 10))
    plot_tree(dt_model, filled=True, feature_names=X.columns, class_names=dt_model.classes_)
    plt.title('Decision Tree Visualization')
    plt.tight_layout()
    plt.savefig('Decision_Tree_Diagram.png')
    plt.close()

    print("\nSUCCESS! All models trained.")
    print("Check your PyCharm project folder on the left for the generated PNG images of your graphs!")


if __name__ == "__main__":
    main()
    