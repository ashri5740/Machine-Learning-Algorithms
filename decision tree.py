# Decision Tree - Diabetes Dataset

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import precision_score, recall_score
from sklearn.metrics import f1_score, classification_report

# Load dataset
df = pd.read_csv("diabetes.csv")

# Replace unrealistic zero values
cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

for col in cols:
    df[col] = df[col].replace(0, df[col].median())

# Features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model 1 - Default Decision Tree
model1 = DecisionTreeClassifier(random_state=42)

model1.fit(X_train, y_train)

y_pred1 = model1.predict(X_test)

print("===== Default Decision Tree =====")

print("Accuracy:", accuracy_score(y_test, y_pred1))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred1))

print("\nPrecision:", precision_score(y_test, y_pred1))
print("Recall:", recall_score(y_test, y_pred1))
print("F1-score:", f1_score(y_test, y_pred1))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred1))

# Model 2 - Restricted Depth
model2 = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

model2.fit(X_train, y_train)

y_pred2 = model2.predict(X_test)

print("\n===== Decision Tree (max_depth=3) =====")

print("Accuracy:", accuracy_score(y_test, y_pred2))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred2))

print("\nPrecision:", precision_score(y_test, y_pred2))
print("Recall:", recall_score(y_test, y_pred2))
print("F1-score:", f1_score(y_test, y_pred2))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred2))

# Feature Importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model1.feature_importances_
})

print("\nFeature Importance:\n")
print(importance.sort_values(by="Importance", ascending=False))