import numpy as np
import cv2
from pathlib import Path
import re

# input_dir = Path("../extracted_frames")
# output_file = "../features_labels.npz"
# bins = 16

# input_dir = Path("../extracted_frames_validation")
# output_file = "../features_labels_validation.npz"
# bins = 16

# input_dir = Path("../ext_extracted_frames")
# output_file = "../ext_features_labels.npz"
# bins = 16

# input_dir = Path("../ext_extracted_frames_validation")
# output_file = "../ext_features_labels_validation.npz"
# bins = 16

input_dir = Path("../ext_extracted_frames_testing")
output_file = "../ext_features_labels_testing.npz"
bins = 16
def extract_colour_histogram(rgb, mask, bins=16):
    h_mask, w_mask = mask.shape
    h_rgb, w_rgb  = rgb.shape[:2]

    # resize RGB → mask resolution so coords line up
    if (h_rgb,w_rgb) != (h_mask,w_mask):
        rgb_resized = cv2.resize(rgb, (w_mask,h_mask), interpolation=cv2.INTER_AREA)
    else:
        rgb_resized = rgb

    # object = black pixels in mask
    obj = (mask == 0)

    # grab each channel under that mask
    r = rgb_resized[:,:,2][obj]
    g = rgb_resized[:,:,1][obj]
    b = rgb_resized[:,:,0][obj]

    # build histograms
    hist_r = cv2.calcHist([r], [0], None, [bins], [0,256]).flatten()
    hist_g = cv2.calcHist([g], [0], None, [bins], [0,256]).flatten()
    hist_b = cv2.calcHist([b], [0], None, [bins], [0,256]).flatten()
    for h in (hist_r, hist_g, hist_b):
        s = h.sum()
        if s>0:
            h /= s

    return np.hstack([hist_r, hist_g, hist_b])

feature_list = []
label_list   = []

for depth_path in sorted(input_dir.glob("*_depth.npy")):
    m = re.match(r"(.+?)_(\d+)_depth\.npy", depth_path.name)
    if not m:
        continue
    label, idx = m.groups()

    # paired files
    rgb_path  = input_dir / f"{label}_{idx}_rgb.png"
    mask_path = input_dir / f"{label}_{idx}_mask.png"
    if not rgb_path.exists() or not mask_path.exists():
        print(f"Skipping {label}_{idx}: missing file.")
        continue

    depth = np.load(depth_path)
    rgb   = cv2.imread(str(rgb_path))
    mask  = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    # compute spatial+depth features in mask (depth) resolution
    obj       = (mask == 0)
    area      = int(obj.sum())
    coords    = np.column_stack(np.where(obj))
    if coords.size == 0:
        print(f"Skipping {label}_{idx}: empty mask.")
        continue

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)
    w       = x1 - x0 + 1
    h       = y1 - y0 + 1

    aspect_ratio = w/h if h>0 else 0
    extent       = area/(w*h) if w*h>0 else 0
    mean_depth   = float(depth[obj].mean())
    std_depth    = float(depth[obj].std())
    bbox         = np.array([x0, y0, w, h], dtype=int)

    # now colour histogram, also in mask‐aligned resolution
    colour_hist = extract_colour_histogram(rgb, mask, bins=bins)

    features = np.hstack([
        [area, aspect_ratio, extent, mean_depth, std_depth],
        bbox,
        colour_hist
    ])

    feature_list.append(features)
    label_list.append(label)

# save
X = np.vstack(feature_list)
y = np.array(label_list)
np.savez(output_file, X=X, y=y)

print(f"Saved features to {output_file}")
print("X shape:", X.shape, " y shape:", y.shape)