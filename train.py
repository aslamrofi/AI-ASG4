import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix


def main():
    print("Loading dataset...")
    # 1. Load the data (Must be the file containing 'price_range')
    df = pd.read_csv('train.csv')

    # 2. Separate features (X) and target (y)
    X = df.drop('price_range', axis=1)
    y = df['price_range']

    # 3. Split the data (80% training, 20% testing)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Feature Scaling (CRITICAL for Neural Networks)
    # Neural networks perform very poorly if features have different scales (e.g., RAM is in thousands, clock_speed is a small decimal).
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Training Neural Network (MLPClassifier)...")
    # 5. Build and train the MLPClassifier
    # We use 2 hidden layers with 100 and 50 neurons. max_iter=500 gives it enough time to converge.
    mlp = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
    mlp.fit(X_train_scaled, y_train)

    # 6. Make Predictions
    y_pred = mlp.predict(X_test_scaled)

    # 7. Evaluate the Model
    acc = accuracy_score(y_test, y_pred)
    print(f"\n--- Model Evaluation ---")
    print(f"Overall Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # 8. Plot Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Neural Network Confusion Matrix\nAccuracy: {acc:.2f}')
    plt.ylabel('Actual Price Range')
    plt.xlabel('Predicted Price Range')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()