import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report

# Load training data (non-HOG extended dataset features) that is #4
train_data = np.load("../ext_features_labels.npz")
X_train = train_data["X"]
y_train = train_data["y"]

# Load test data
test_data = np.load("../ext_features_labels_testing.npz")
X_test = test_data["X"]
y_test = test_data["y"]

print("Training data shape:", X_train.shape)
print("Test data shape (before):", X_test.shape)

# Remove 'unknown' class from the test set
# Assumes y_test is a numpy array of string labels
mask = (y_test != "unknown")
X_test = X_test[mask]
y_test = y_test[mask]

print("Test data shape (after removing 'unknown'):", X_test.shape)

# Train Random Forest classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Make predictions on filtered test data
y_pred = clf.predict(X_test)

# Evaluate results
print("\n=== Test Set Evaluation ===")
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification report:")
print(classification_report(y_test, y_pred))

# importsnce of features
features = ["area", "aspect_ratio", "extent", "mean_depth", "std_depth",
            "x", "y", "width", "height"]
for color in ["R", "G", "B"]:
    for bin_idx in range(16):
        features.append(f"{color}_bin_{bin_idx}")

fi = clf.feature_importances_
top10_idx = np.argsort(fi)[-10:][::-1]
print("\nTop 10 most important features:")
for idx in top10_idx:
    name = features[idx] if idx < len(features) else f"Feature_{idx}"
    print(f"{name}: {fi[idx]:.4f}")