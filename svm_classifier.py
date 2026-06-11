import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

def train_and_evaluate_svm(X_train, y_train, X_val, y_val, label=""):
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled   = scaler.transform(X_val)

    # Train SVM
    clf = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
    clf.fit(X_train_scaled, y_train)

    # Predict
    y_pred = clf.predict(X_val_scaled)

    # Remove 'unknown' from evaluation
    mask       = (y_val != "unknown")
    y_val_filt = y_val[mask]
    y_pred_filt= y_pred[mask]

    # Use the classes seen in training for consistent ordering
    labels = np.unique(y_train)

    print(f"\n=== SVM Results: {label} ===")
    print("Confusion matrix:")
    print(confusion_matrix(y_val_filt, y_pred_filt, labels=labels))
    print("Classification report:")
    print(classification_report(
        y_val_filt,
        y_pred_filt,
        labels=labels,
        zero_division=0
    ))


# === 1. NON-HOG FEATURES ===
train = np.load("../features_labels.npz")
X_train = train["X"]
y_train = train["y"]

val = np.load("../features_labels_validation.npz")
X_val = val["X"]
y_val = val["y"]

train_and_evaluate_svm(
    X_train, y_train,
    X_val,   y_val,
    label="SHAPE + DEPTH + COLOUR (no HOG)"
)


# === 2. HOG-ENHANCED FEATURES ===
train_hog   = np.load("../features_labels_hog.npz")
X_train_hog = train_hog["X"]
y_train_hog = train_hog["y"]

val_hog     = np.load("../features_labels_hog_validation.npz")
X_val_hog   = val_hog["X"]
y_val_hog   = val_hog["y"]

train_and_evaluate_svm(
    X_train_hog, y_train_hog,
    X_val_hog,   y_val_hog,
    label="SHAPE + DEPTH + COLOUR + HOG"
)


# === 3. REDUCED FEATURES ===
train_reduced   = np.load("../features_labels_reduced.npz")
X_train_reduced = train_reduced["X"]
y_train_reduced = train_reduced["y"]

val_reduced     = np.load("../features_labels_reduced_validation.npz")
X_val_reduced   = val_reduced["X"]
y_val_reduced   = val_reduced["y"]

train_and_evaluate_svm(
    X_train_reduced, y_train_reduced,
    X_val_reduced,   y_val_reduced,
    label="REDUCED (area, aspect_ratio, mean_depth, std_depth, colour_histogram)"
)


# === 4. NON-HOG FEATURES WITH EXTENDED DATASET ===
train_ext   = np.load("../ext_features_labels.npz")
X_train_ext = train_ext["X"]
y_train_ext = train_ext["y"]

val_ext     = np.load("../ext_features_labels_validation.npz")
X_val_ext   = val_ext["X"]
y_val_ext   = val_ext["y"]

train_and_evaluate_svm(
    X_train_ext, y_train_ext,
    X_val_ext,   y_val_ext,
    label="SHAPE + DEPTH + COLOUR (no HOG) with EXTENDED DATASET"
)

# === 4. HOG-ENHANCED FEATURES WITH EXTENDED DATASET ===
train_ext_hog = np.load("../ext_features_labels_hog.npz")
X_train_ext_hog = train_ext_hog["X"]
y_train_ext_hog = train_ext_hog["y"]

val_ext_hog   = np.load("../ext_features_labels_hog_validation.npz")
X_val_ext_hog = val_ext_hog["X"]
y_val_ext_hog = val_ext_hog["y"]

train_and_evaluate_svm(
    X_train_ext_hog, y_train_ext_hog,
    X_val_ext_hog,   y_val_ext_hog,
    label="SHAPE + DEPTH + COLOUR + HOG with EXTENDED DATASET"
)