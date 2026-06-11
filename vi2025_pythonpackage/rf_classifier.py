import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report

# === 1. NON-HOG FEATURES ===
print("=== Results using SHAPE + DEPTH + COLOUR features (no HOG) ===")

# Load training data (no HOG)
train = np.load("../features_labels.npz")
X_train = train["X"]
y_train = train["y"]

# Load validation data (no HOG)
val = np.load("../features_labels_validation.npz")
X_val = val["X"]
y_val = val["y"]

# Train classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Predict and filter out 'unknown'
y_pred = clf.predict(X_val)
mask = (y_val != "unknown")
y_val_filt  = y_val[mask]
y_pred_filt = y_pred[mask]

# Evaluate
print("Confusion matrix:")
print(confusion_matrix(y_val_filt, y_pred_filt))
print("Classification report:")
print(classification_report(y_val_filt, y_pred_filt, zero_division=0))

print("\n" + "="*60 + "\n")

# === 2. HOG-ENHANCED FEATURES ===
print("=== Results using SHAPE + DEPTH + COLOUR + HOG features ===")

# Load training data (with HOG)
train_hog = np.load("../features_labels_hog.npz")
X_train_hog = train_hog["X"]
y_train_hog = train_hog["y"]

# Load validation data (with HOG)
val_hog = np.load("../features_labels_hog_validation.npz")
X_val_hog = val_hog["X"]
y_val_hog = val_hog["y"]

# Train classifier
clf_hog = RandomForestClassifier(n_estimators=100, random_state=42)
clf_hog.fit(X_train_hog, y_train_hog)

# Predict and filter out 'unknown'
y_pred_hog = clf_hog.predict(X_val_hog)
mask_hog = (y_val_hog != "unknown")
y_val_hog_filt  = y_val_hog[mask_hog]
y_pred_hog_filt = y_pred_hog[mask_hog]

# Evaluate
print("Confusion matrix:")
print(confusion_matrix(y_val_hog_filt, y_pred_hog_filt))
print("Classification report:")
print(classification_report(y_val_hog_filt, y_pred_hog_filt, zero_division=0))

print("\n" + "="*60 + "\n")

# === 3. REDUCED FEATURES ===
print("=== Results using REDUCED features (area, aspect_ratio, mean_depth, std_depth, colour_histogram) ===")

# Load training data (reduced)
train_reduced = np.load("../features_labels_reduced.npz")
X_train_reduced = train_reduced["X"]
y_train_reduced = train_reduced["y"]

# Load validation data (reduced)
val_reduced = np.load("../features_labels_reduced_validation.npz")
X_val_reduced = val_reduced["X"]
y_val_reduced = val_reduced["y"]

# Train classifier
clf_reduced = RandomForestClassifier(n_estimators=100, random_state=42)
clf_reduced.fit(X_train_reduced, y_train_reduced)

# Predict and filter out 'unknown'
y_pred_reduced = clf_reduced.predict(X_val_reduced)
mask_reduced = (y_val_reduced != "unknown")
y_val_red_filt  = y_val_reduced[mask_reduced]
y_pred_red_filt = y_pred_reduced[mask_reduced]

# Evaluate
print("Confusion matrix:")
print(confusion_matrix(y_val_red_filt, y_pred_red_filt))
print("Classification report:")
print(classification_report(y_val_red_filt, y_pred_red_filt, zero_division=0))

print("\n" + "="*60 + "\n")

# === 4. NON-HOG FEATURES EXTENDED DATASET ===
print("=== Results using SHAPE + DEPTH + COLOUR features (no HOG) with EXTENDED 5 PICS PER CLASS ===")

# Load training data (extended)
train_ext = np.load("../ext_features_labels.npz")
X_train_ext = train_ext["X"]
y_train_ext = train_ext["y"]

# Load validation data (extended)
val_ext = np.load("../ext_features_labels_validation.npz")
X_val_ext = val_ext["X"]
y_val_ext = val_ext["y"]

# Train classifier
clf_ext = RandomForestClassifier(n_estimators=100, random_state=42)
clf_ext.fit(X_train_ext, y_train_ext)

# Predict and filter out 'unknown'
y_pred_ext = clf_ext.predict(X_val_ext)
mask_ext = (y_val_ext != "unknown")
y_val_ext_filt  = y_val_ext[mask_ext]
y_pred_ext_filt = y_pred_ext[mask_ext]

# Evaluate
print("Confusion matrix:")
print(confusion_matrix(y_val_ext_filt, y_pred_ext_filt))
print("Classification report:")
print(classification_report(y_val_ext_filt, y_pred_ext_filt, zero_division=0))

print("\n" + "="*60 + "\n")

# === 5. SPATIAL + DEPTH FEATURES ONLY ===
print("=== Results using SPATIAL + DEPTH features ONLY (no colour) ===")

# Load training data (spatial + depth only)
train_sd = np.load("../ext_features_labels_exc_color.npz")
X_train_sd = train_sd["X"]
y_train_sd = train_sd["y"]

# Load validation data (spatial + depth only)
val_sd = np.load("../ext_features_labels_validation_exc_color.npz")
X_val_sd = val_sd["X"]
y_val_sd = val_sd["y"]

# Train classifier
clf_sd = RandomForestClassifier(n_estimators=100, random_state=42)
clf_sd.fit(X_train_sd, y_train_sd)

# Predict and filter out 'unknown'
y_pred_sd = clf_sd.predict(X_val_sd)
mask_sd = (y_val_sd != "unknown")
y_val_sd_filt  = y_val_sd[mask_sd]
y_pred_sd_filt = y_pred_sd[mask_sd]

# Evaluate
print("Confusion matrix:")
print(confusion_matrix(y_val_sd_filt, y_pred_sd_filt))
print("Classification report:")
print(classification_report(y_val_sd_filt, y_pred_sd_filt, zero_division=0))

print("\n" + "="*60 + "\n")


# === 6. HOG-ENHANCED FEATURES WITH EXTENDED DATASET ===
print("=== Results using SHAPE + DEPTH + COLOUR + HOG features with EXTENDED DATASET ===")

# load extended HOG data
train_ext_hog = np.load("../ext_features_labels_hog.npz")
X_train_ext_hog = train_ext_hog["X"]
y_train_ext_hog = train_ext_hog["y"]

val_ext_hog = np.load("../ext_features_labels_hog_validation.npz")
X_val_ext_hog = val_ext_hog["X"]
y_val_ext_hog = val_ext_hog["y"]

# train
clf_ext_hog = RandomForestClassifier(n_estimators=100, random_state=42)
clf_ext_hog.fit(X_train_ext_hog, y_train_ext_hog)

# predict & filter 'unknown'
y_pred_ext_hog = clf_ext_hog.predict(X_val_ext_hog)
mask_ext_hog   = (y_val_ext_hog != "unknown")
y_val_filt     = y_val_ext_hog[mask_ext_hog]
y_pred_filt    = y_pred_ext_hog[mask_ext_hog]

# evaluate
print("Confusion matrix:")
print(confusion_matrix(y_val_filt, y_pred_filt))
print("Classification report:")
print(classification_report(y_val_filt, y_pred_filt, zero_division=0))