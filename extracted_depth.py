# To run: pdm run extracted_depth.py

import sys
import time
from pathlib import Path
import cv2
import numpy as np
from azure_kinect_video_player.playback_wrapper import AzureKinectPlaybackWrapper

# PATHS
video_filename = "../../kinect-training-set.mkv" 
labels_file = "../../kinect-training-set-labels.txt"
output_dir = "../extracted_depth_frames"
Path(output_dir).mkdir(exist_ok=True)

# PARAMS FOR MASK
DEPTH_MIN = 500 
DEPTH_MAX = 2100 #+100 adjusted for some objects like ball

# LOAD LABELS from txt file provided by J.B.
with open(labels_file, "r") as f:
    labels = [line.strip() for line in f if line.strip()]

# Map keys 1-0 to labels (1=first label, 0=last label) as there are 10 things
key_map = {str((i+1)%10): label for i, label in enumerate(labels)}
print("Key mapping for saving frames:")
for k, v in key_map.items():
    print(f"  Press '{k}' to save frame for label: {v}")

# MAIN CODE
playback_wrapper = AzureKinectPlaybackWrapper(Path(video_filename), realtime_wait=True, auto_start=False, rgb=True, depth=True, ir=False)
cv2.namedWindow("Depth", cv2.WINDOW_NORMAL) # show depth
cv2.namedWindow("Depth Masked", cv2.WINDOW_NORMAL) # and the masked depth

# Play like we did in simple-player
playback_wrapper.start()
frame_idx = 0
saved_counts = {label: 0 for label in labels}

for colour_image, depth_image, ir_image in playback_wrapper.grab_frame():
    if depth_image is None:
        break

    # Normalise depth for display (assume max 4m based on Kinect)
    depth_vis = cv2.convertScaleAbs(depth_image, alpha=(255.0/4000.0))

    # thresholding
    mask = (depth_image > DEPTH_MIN) & (depth_image < DEPTH_MAX)
    mask_vis = (mask.astype(np.uint8)) * 255

    # bounding box
    contours, _ = cv2.findContours(mask_vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        cv2.rectangle(depth_vis, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # show frame by frame
    cv2.imshow("Depth", depth_vis)
    cv2.imshow("Depth Masked", mask_vis)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break
    elif chr(key) in key_map:
        label = key_map[chr(key)]
        count = saved_counts[label]
        # Save the raw depth frame and mask to DIR
        np.save(f"{output_dir}/{label}_{count:02d}.npy", depth_image)
        cv2.imwrite(f"{output_dir}/{label}_{count:02d}_mask.png", mask_vis)
        print(f"Saved depth frame for '{label}' as {label}_{count:02d}.npy")
        saved_counts[label] += 1

    frame_idx += 1

cv2.destroyAllWindows()
playback_wrapper.stop()
print("Saved frames per label:")
for label, count in saved_counts.items():
    print(f"  {label}: {count}")
