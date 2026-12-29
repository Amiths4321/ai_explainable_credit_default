import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, recall_score


# Load dataset
df = pd.read_csv("data/borrowers.csv")

# Separate features and target
X = df.drop(columns=["borrower_id", "defaulted"])
y = df["defaulted"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create majority-class baseline
baseline = DummyClassifier(strategy="most_frequent")

# Train baseline
baseline.fit(X_train, y_train)

# Predict
predictions = baseline.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, predictions)
recall = recall_score(y_test, predictions, zero_division=0)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nBaseline Results")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Default Recall:", round(recall * 100, 2), "%")
print("Predictions:", predictions.tolist())
print("Actual labels:", y_test.tolist())
