# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris

# Step 2: Load dataset
iris = load_iris()

# Step 3: Convert dataset into DataFrame
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Step 4: Add target column
df["species"] = iris.target

# Step 5: Display dataset
print(df.head())

# Step 6: Dataset information
print("\nDataset Information:")
print(df.info())

# Step 7: Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Step 8: Species names
print("\nSpecies:")
print(iris.target_names)
# Step 9: Prepare input and output
X = iris.data
y = iris.target

# Step 10: Split dataset into training and testing
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 11: Train the model
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# Step 12: Make predictions
y_pred = model.predict(X_test)

print("\nActual Values:")
print(y_test)

print("\nPredicted Values:")
print(y_pred)
# Step 13: Evaluate model accuracy
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print(f"{accuracy * 100:.2f}%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))
# Step 14: Visualize confusion matrix

plt.figure(figsize=(7, 5))

sns.heatmap(
    confusion_matrix(y_test, y_pred),
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("Iris Flower Classification - Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")

plt.savefig("confusion_matrix.png")
plt.show()