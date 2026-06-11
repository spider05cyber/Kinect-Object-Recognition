import numpy as np
import cv2
from pathlib import Path
import re


# ########## MARK#################

# input_dir = Path("../ext_extracted_frames")
# output_file = "../ext_features_labels_exc_color.npz"

# input_dir = Path("../ext_extracted_frames_validation")
# output_file = "../ext_features_labels_validation_exc_color.npz"

input_dir = Path("../ext_extracted_frames_testing")
output_file = "../ext_features_labels_testing_exc_color.npz"



feature_list = []
label_list = []

for depth_file in sorted(input_dir.glob("*_depth.npy")):
    m = re.match(r"(.+?)_(\d+)_depth\.npy", depth_file.name)
    if not m:
        continue
    label, idx = m.groups()

    # load data
    depth = np.load(depth_file)
    mask  = cv2.imread(str(input_dir/f"{label}_{idx}_mask.png"),
                       cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"Skipping {label}_{idx}: missing mask.")
        continue

    # build a binary image where object=white (255)
    obj_mask = (mask == 0).astype(np.uint8) * 255

    # find largest contour
    contours, _ = cv2.findContours(obj_mask,
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print(f"Skipping {label}_{idx}: no contours.")
        continue
    largest = max(contours, key=cv2.contourArea)

    # draw filled contour → ROI mask
    roi_mask = np.zeros_like(mask, dtype=np.uint8)
    cv2.drawContours(roi_mask, [largest], -1, 255, thickness=cv2.FILLED)

    # compute shape & depth stats on ROI only
    obj = (roi_mask == 255)
    area = int(obj.sum())
    coords = np.column_stack(np.where(obj))
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)
    w = x1 - x0 + 1
    h = y1 - y0 + 1
    aspect_ratio = w / h if h>0 else 0.0
    extent       = area / (w*h) if w*h>0 else 0.0
    mean_depth   = float(depth[obj].mean())
    std_depth    = float(depth[obj].std())
    bbox         = np.array([x0, y0, w, h], dtype=int)

    features = np.hstack([area,
                          aspect_ratio,
                          extent,
                          mean_depth,
                          std_depth,
                          bbox])
    feature_list.append(features)
    label_list.append(label)

# stack & save
X = np.vstack(feature_list)
y = np.array(label_list)
np.savez(output_file, X=X, y=y)
print(f"Saved features to {output_file}")
print("X shape:", X.shape, "y shape:", y.shape)