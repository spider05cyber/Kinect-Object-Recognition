import numpy as np
import cv2
from pathlib import Path
import re

input_dir = Path("../extracted_frames")
output_file = "../features_labels_reduced.npz"
bins = 16

# input_dir = Path("../extracted_frames_validation")
# output_file = "../features_labels_reduced_validation.npz"
# bins = 16

def extract_colour_histogram(rgb_rs, roi_mask, bins=16):
    obj = (roi_mask == 255)
    r   = rgb_rs[:, :, 2][obj]
    g   = rgb_rs[:, :, 1][obj]
    b   = rgb_rs[:, :, 0][obj]
    hist_r = cv2.calcHist([r],[0],None,[bins],[0,256]).flatten()
    hist_g = cv2.calcHist([g],[0],None,[bins],[0,256]).flatten()
    hist_b = cv2.calcHist([b],[0],None,[bins],[0,256]).flatten()
    for h in (hist_r, hist_g, hist_b):
        s = h.sum()
        if s>0:
            h /= s
    return np.hstack([hist_r, hist_g, hist_b])

feature_list = []
label_list   = []

for depth_file in sorted(input_dir.glob("*_depth.npy")):
    m = re.match(r"(.+?)_(\d+)_depth\.npy", depth_file.name)
    if not m:
        continue
    label, idx = m.groups()

    depth = np.load(depth_file)
    rgb   = cv2.imread(str(input_dir/f"{label}_{idx}_rgb.png"))
    mask  = cv2.imread(str(input_dir/f"{label}_{idx}_mask.png"),
                       cv2.IMREAD_GRAYSCALE)
    if rgb is None or mask is None:
        print(f"Skipping {label}_{idx}: missing files.")
        continue

    obj_mask = (mask == 0).astype(np.uint8) * 255
    contours,_ = cv2.findContours(obj_mask,
                                  cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print(f"Skipping {label}_{idx}: no contours.")
        continue
    largest = max(contours, key=cv2.contourArea)
    roi_mask = np.zeros_like(mask, dtype=np.uint8)
    cv2.drawContours(roi_mask, [largest], -1, 255, thickness=cv2.FILLED)

    # shape + depth
    obj          = (roi_mask == 255)
    area         = int(obj.sum())
    coords       = np.column_stack(np.where(obj))
    y0, x0       = coords.min(axis=0)
    y1, x1       = coords.max(axis=0)
    w            = x1 - x0 + 1
    h            = y1 - y0 + 1
    aspect_ratio = w/h if h>0 else 0.0
    mean_d       = float(depth[obj].mean())
    std_d        = float(depth[obj].std())

    # align RGB → mask resolution
    h_m, w_m = mask.shape
    rgb_rs    = cv2.resize(rgb, (w_m, h_m),
                           interpolation=cv2.INTER_AREA)

    colour_hist = extract_colour_histogram(rgb_rs, roi_mask, bins=bins)

    feats = np.hstack([area,
                       aspect_ratio,
                       mean_d,
                       std_d,
                       colour_hist])
    feature_list.append(feats)
    label_list.append(label)

X = np.vstack(feature_list)
y = np.array(label_list)
np.savez(output_file, X=X, y=y)
print(f"Saved features to {output_file}")
print("X shape:", X.shape, "y shape:", y.shape)