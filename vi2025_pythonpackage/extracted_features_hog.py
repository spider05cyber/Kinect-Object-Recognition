import numpy as np
import cv2
from pathlib import Path
import re

# 1) ORIGINAL TRAINING SET
input_dir   = Path("../extracted_frames")
output_file = "../features_labels_hog.npz"
#
# 2) ORIGINAL VALIDATION SET
# input_dir   = Path("../extracted_frames_validation")
# output_file = "../features_labels_hog_validation.npz"
#
# 3) EXTENDED TRAINING SET (5 images/class)
# input_dir   = Path("../ext_extracted_frames")
# output_file = "../ext_features_labels_hog.npz"
#
# 4) EXTENDED VALIDATION SET
# input_dir   = Path("../ext_extracted_frames_validation")
# output_file = "../ext_features_labels_hog_validation.npz"

# 5) EXTENDED TESTING SET
# input_dir   = Path("../ext_extracted_frames_testing")
# output_file = "../ext_features_labels_hog_testing.npz"
#
# Number of colour‐histogram bins
bins = 16
# HOG parameters
cell_size  = (8, 8)
block_size = (16, 16)
nbins      = 9
#

def extract_colour_histogram(rgb_rs, roi_mask, bins=16):
    """3×bins normalized RGB histogram over roi_mask==255."""
    obj = (roi_mask == 255)
    r = rgb_rs[:, :, 2][obj]
    g = rgb_rs[:, :, 1][obj]
    b = rgb_rs[:, :, 0][obj]
    h_r = cv2.calcHist([r], [0], None, [bins], [0,256]).flatten()
    h_g = cv2.calcHist([g], [0], None, [bins], [0,256]).flatten()
    h_b = cv2.calcHist([b], [0], None, [bins], [0,256]).flatten()
    for h in (h_r, h_g, h_b):
        s = h.sum()
        if s>0: h /= s
    return np.hstack([h_r, h_g, h_b])

def extract_hog_features(rgb_rs, roi_mask,
                         cell_size=cell_size,
                         block_size=block_size,
                         nbins=nbins):
    """
    Crop to the white region in roi_mask, build a HOGDescriptor
    at the crop’s native size, compute features, then average‐pool
    across all spatial blocks → 4*nbins dims.
    """
    coords = np.column_stack(np.where(roi_mask == 255))
    # if no object, return zero‐vector of length = (#cells_per_block * nbins)
    cells_per_block = (block_size[0]//cell_size[0]) * (block_size[1]//cell_size[1])  # = 2×2=4
    hist_per_block  = cells_per_block * nbins                                      # = 4×9=36
    if coords.size == 0:
        return np.zeros(hist_per_block, dtype=np.float32)

    # bounding‐box crop
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)
    crop   = rgb_rs[y0:y1+1, x0:x1+1]
    gray   = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # trim to multiples of cell_size
    h, w = gray.shape
    w_adj = (w // cell_size[0]) * cell_size[0]
    h_adj = (h // cell_size[1]) * cell_size[1]
    if w_adj < cell_size[0] or h_adj < cell_size[1]:
        return np.zeros(hist_per_block, dtype=np.float32)
    gray = gray[:h_adj, :w_adj]

    # build descriptor at this window size
    hog = cv2.HOGDescriptor(_winSize=(w_adj, h_adj),
                             _blockSize=block_size,
                             _blockStride=cell_size,
                             _cellSize=cell_size,
                             _nbins=nbins)
    desc = hog.compute(gray).flatten()

    # average‐pool across all blocks → fixed length
    n_blocks = desc.size // hist_per_block
    desc = desc.reshape(n_blocks, hist_per_block).mean(axis=0)
    return desc

# -------------------------------------------------------------------------
# Main loop: load each *_depth.npy, its rgb+mask, extract ROI, build features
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

    # build binary ROI mask: black=object in mask → white=255 in obj_mask
    obj_mask = (mask == 0).astype(np.uint8) * 255

    # get largest contour
    contours,_ = cv2.findContours(obj_mask,
                                  cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print(f"Skipping {label}_{idx}: no contours.")
        continue
    largest = max(contours, key=cv2.contourArea)
    roi_mask = np.zeros_like(mask, dtype=np.uint8)
    cv2.drawContours(roi_mask, [largest], -1, 255, thickness=cv2.FILLED)

    # shape+depth stats on ROI
    obj   = (roi_mask == 255)
    area  = int(obj.sum())
    coords= np.column_stack(np.where(obj))
    y0,x0 = coords.min(axis=0)
    y1,x1 = coords.max(axis=0)
    w     = x1 - x0 + 1
    h     = y1 - y0 + 1
    aspect_ratio = w/h if h>0 else 0.0
    extent       = area/(w*h) if w*h>0 else 0.0
    mean_d = float(depth[obj].mean()) if area>0 else 0.0
    std_d  = float(depth[obj].std())  if area>0 else 0.0
    bbox   = np.array([x0, y0, w, h], dtype=int)

    # resize RGB → mask resolution
    h_m, w_m = mask.shape
    rgb_rs   = cv2.resize(rgb, (w_m, h_m),
                          interpolation=cv2.INTER_AREA)

    colour_hist = extract_colour_histogram(rgb_rs, roi_mask, bins=bins)
    hog_feats   = extract_hog_features(rgb_rs, roi_mask,
                                       cell_size=cell_size,
                                       block_size=block_size,
                                       nbins=nbins)

    feats = np.hstack([area,
                       aspect_ratio,
                       extent,
                       mean_d,
                       std_d,
                       bbox,
                       colour_hist,
                       hog_feats])
    feature_list.append(feats)
    label_list.append(label)

# stack & save
X = np.vstack(feature_list)
y = np.array(label_list)
np.savez(output_file, X=X, y=y)
print(f"Saved features to {output_file}")
print("X shape:", X.shape, "y shape:", y.shape)