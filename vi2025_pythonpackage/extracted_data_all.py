import sys
import time
from pathlib import Path
import cv2
import numpy as np
from azure_kinect_video_player.playback_wrapper import AzureKinectPlaybackWrapper

# # PATHS
# video_filename = "../../kinect-training-set.mkv" 
# labels_file = "../../kinect-training-set-labels.txt"
# output_dir = "../extracted_frames"
# Path(output_dir).mkdir(exist_ok=True)

# # PATHS
# video_filename = "../../kinect-validation-set.mkv" 
# labels_file = "../../kinect-validation-set-labels.txt"
# output_dir = "../extracted_frames_validation"
# Path(output_dir).mkdir(exist_ok=True)

# # PATHS
# video_filename = "../../kinect-training-set.mkv" 
# labels_file = "../../kinect-training-set-labels.txt"
# output_dir = "../ext_extracted_frames"
# Path(output_dir).mkdir(exist_ok=True)

# PATHS
# video_filename = "../../kinect-validation-set.mkv" 
# labels_file = "../../kinect-validation-set-labels.txt"
# output_dir = "../ext_extracted_frames_validation"
# Path(output_dir).mkdir(exist_ok=True)

# PATHS
video_filename = "../../kinect-testing-set.mkv" 
labels_file = "../../kinect-testing-set-labels.txt"
output_dir = "../ext_extracted_frames_testing"
Path(output_dir).mkdir(exist_ok=True)

# PARAMS FOR MASK
DEPTH_MIN = 550
DEPTH_MAX = 1000

# LOAD LABELS from txt file provided by J.B.
with open(labels_file, "r") as f:
    labels = [l.strip() for l in f if l.strip()]
key_chars = [str((i+1)%10) for i in range(10)] + [chr(ord('a')+i) for i in range(26)]
key_map   = {key_chars[i]: labels[i] for i in range(min(len(labels), len(key_chars)))}

print("Key mapping for saving frames:")
for k,v in key_map.items():
    print(f"  Press '{k}' → {v}")

# set up playback
playback = AzureKinectPlaybackWrapper(
    Path(video_filename),
    realtime_wait=True,
    auto_start=False,
    rgb=True,
    depth=True,
    ir=False
)
cv2.namedWindow("Depth", cv2.WINDOW_NORMAL)
cv2.namedWindow("Depth Masked", cv2.WINDOW_NORMAL)
playback.start()

saved_counts = {lbl:0 for lbl in labels}
frame_idx = 0

for colour_img, depth_img, ir_img in playback.grab_frame():
    if depth_img is None:
        break

    # displayable depth
    depth_vis = cv2.convertScaleAbs(depth_img, alpha=(255.0/4000.0))

    # threshold
    mask      = (depth_img >= DEPTH_MIN) & (depth_img <= DEPTH_MAX)
    mask_vis  = (mask.astype(np.uint8)) * 255

    # defaults
    area = aspect_ratio = extent = mean_depth = std_depth = 0
    x = y = w = h = 0

    # find the largest contour
    contours, _ = cv2.findContours(mask_vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        # bounding‐box
        x, y, w, h = cv2.boundingRect(largest)
        cv2.rectangle(depth_vis, (x,y), (x+w,y+h), (0,255,0), 2)

        # shape features
        area         = cv2.contourArea(largest)
        aspect_ratio = w/h if h>0 else 0
        extent       = area/(w*h) if w>0 and h>0 else 0

        # build *filled* mask for that contour alone
        contour_mask = np.zeros_like(mask_vis, dtype=np.uint8)
        cv2.drawContours(contour_mask, [largest], -1, 255, thickness=cv2.FILLED)
        cm_bool = contour_mask.astype(bool)
        if cm_bool.any():
            mean_depth = depth_img[cm_bool].mean()
            std_depth  = depth_img[cm_bool].std()

    # show
    cv2.imshow("Depth", depth_vis)
    cv2.imshow("Depth Masked", mask_vis)

    # key handling
    key = cv2.waitKey(1) & 0xFF
    if key in (ord('q'), 27):
        break
    kc = chr(key)
    if kc in key_map:
        lbl   = key_map[kc]
        count = saved_counts[lbl]
        # NOTE: save raw data
        np.save(f"{output_dir}/{lbl}_{count:02d}_depth.npy", depth_img)
        cv2.imwrite(f"{output_dir}/{lbl}_{count:02d}_mask.png", mask_vis)
        cv2.imwrite(f"{output_dir}/{lbl}_{count:02d}_rgb.png", colour_img)
        # save computed features (now depth‐stats are on the largest contour only)
        np.savez(
            f"{output_dir}/{lbl}_{count:02d}_features.npz",
            area=area,
            aspect_ratio=aspect_ratio,
            extent=extent,
            mean_depth=mean_depth,
            std_depth=std_depth,
            bbox=np.array([x,y,w,h])
        )
        print(f"Saved {lbl}_{count:02d}")
        saved_counts[lbl] += 1

    frame_idx += 1

cv2.destroyAllWindows()
playback.stop()

print("Final counts:")
for lbl,c in saved_counts.items():
    print(f"  {lbl}: {c}")