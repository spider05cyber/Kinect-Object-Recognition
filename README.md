# CS3IV Group Assignment 2

# Summary
This project presents an object classification system that uses depth data captured by the Azure Kinect sensor to recognise physical objects. Depth, RGB, and binary mask frames were extracted and processed using custom Python scripts, with thresholding applied to isolate objects from the background. Key shape and colour features were computed to form feature vectors, which were then used to train a Random Forest classifier, in addition others. The model was evaluated on a separate validation set, and performance was measured using a confusion matrix. The system successfully identified some object classes, with some misclassifications observed due to mismatch in depth masking between sets and noisy clipping.

The classifier showed strong performance on validation data but failed with the more variable test dataset. This highlights a classic machine learning challenge: overfitting to limited training data that does not represent real-world conditions. The test dataset itself contributed to poor results, as human hands appeared in most test images with the static mask, distorting the colour and shape features critical to the classifier's decision-making. In future, while this is out of scope for this assignment, a dynamic masking approach, such as Otsu’s threshold, could be used which would allow more consistent identification of the ROI, thus leading to higher quality masking, therefore producing better quality training data. In addition, morphological operations (opening, closing) could be used, had there been more scope and time, to clean edges and the human hand from the mask thus removing background noise and rough edges. Furthermore, as mentioned before, the quantity of images/class (from 3 to 5) made a substantial impact on the performance of the models. Thus, if the project had more time and scope (than the allocated 12 hours), every frame of the video where the ROI is apparent could be captured to gain a better spatial- temporal composition of the object in the video. For example, hundreds of masks and data points could be used to train a more accurate classifier. This relates to the theoretical approach of the “plenoptic function” (Adelson and Bergen, 1991) , such that a complete model of the object at different angles all around would assist in making classification far easier; in practice a library would help with enacting this theory. In the validation and test data, unknown objects appear. As part of the defined and allocated scope of this assignment, these are simply classed as unknown and may be erroneously classified as it is unrealistic to expect such a small dataset to be able to correctly classify these. In practice, with more time, it might be beneficial to further sub-classify these into “unknown-object name” for more analysis of the misidentification of these objects.

# Explanation of added files/folders

kinect-training-set-labels.txt - known labels of the order in which objects appear in the training MKV

kinect-validation-set-labels.txt  - known labels of the order in which objects appear in the validation MKV

extracted_depth.py - extracting solely depth data as part of 2.

extracted_data_all.py - extracting all frame data and saving it to a directory (depth, color, histogram, scale and shape) as part of 3.

extracted_features.py -  preprocessing data, saving features to a file to be used later in the main script

extracted_features_hog - used HOG with other features as explained above to see if this yielded better accuracy

extracted_features_reduced - used less features to see if there was too much noise (curse of dimensionality)

Rf_classifier - random forest code which trains and predicts on validation

Svm_classifier - SVM model which does the same as RF to see if any difference in model as to accuracy


# Notes during development

- The distance at which the objects are held are different in training and validation. This means it's quite difficult to choose a static range of min-max depth. A dynamic mask should be used for more accurate results; didn't have the time to develop that for the scope of this project, considering the timeframe. FUT
- The hand that is holding the objects is often taken as part of the mask due to the way and angle at which objects are moving in depth throughout being presented to the sensor. This might not a problem as we always expect a hand to the right of the object, but could be improved by clipping the hand in a more accurate mask with dynamic depth; didn't have the time to develop that for the scope of this project, considering the timeframe. FUT
- Too much movement of object which is probably why 3 samples didnt work well, 5 worked better but still too much movement for such a low sample rate. RESULTS
- Selected Shape Features: DONE
	- Area: Number of pixels in the object mask.
	- Aspect Ratio: Width divided by height of the bounding box.
	- Extent: Area divided by (width × height) of the bounding box.
	- Bounding Box: [x, y, width, height] of the object region.
	- Mean Depth: Average depth value of the object region.
	- Standard Deviation of Depth: Spread of depth values in the object region.
	- Colour Histogram: Normalized histograms for R, G, and B channels (e.g., 16 bins per channel, so 48 values total).
- This was unable to successfully detect baby (2/3 correct), koala (none found) and o2-ball (1/3 correct), with tennis-ball not present in validation. RESULTS
- Tried using HOG in addition to the above, this didnt make much change either. RESULTS
- Therefore, looked at reducing dimensionality; removed bounding box w/h, extent and absolute position of bounding box also, to stop overfitting and reduce noise. So new feature vector would be area, aspect_ratio, mean_depth, std_depth, colour_histogram. RESULTS
- This performs slightly worse, so the curse of dimensionality doesn't exist RESULTS
- Trying a different classifier now (SVM) RESULTS
- Performed worse, because RF can handle small datasets and mixed features better than SVM, and RF is less sensitive to noise, so RF is the right choice RESULTS
- Could the issue lie in the low amount of sampling for these objects... maybe…?
- Added 5 samples per class: worked better - still can’t recognise o2-ball, probably because the hand keeps rotating it, and thus RGB values are different RELATES BACK TO POINT ABOVE RESULTS

# On thresholding...
- Started with 500-2000 as rough mid point of Kinect range of 1.5-3.5m
- Adjusted min depth up to pick up objects like ball and especially wooden man (really difficult to isolate without affecting other objects) and account for change in validation depth when objects are presented. (LAST PARA OF 2.1)
- Adjusted max depth down to try to reduce amount of hand picked up- still picks it up but lesser so.
- Arrived at 550-1100



- Trying to crop arm out more...
- Reduced max depth by 100 to arrive at 1000, any less and we would lose salient information on certain objects as the depth they are held at is not constant.
- Arrived at 550-1000... sticking with this, albeit the o2-ball is not constantly detected across training and validation. Cannot change because this would negatively impact all other objects (refer to dynamic thresholding as aforementioned)



# Key points for report
- Unrealistic to hard code threshold per object "by-eye" (that is, find the right threshold per object to get the best frame visually and then hardcode these into mask extraction per object in the order they appear). In a real world scenario, for object recognition, this a priori knowledge would not exist. A single, static threshold makes more sense for this application for realism, albeit giving a less than ideal recognition result. DONE
- Realistically in future work, with the right timeframe and scope, dynamic thresholding would be coded. AS ABOVE
- Features used are robust, as we checked for curse of dimensionality and have a well-rounded range of colour based, depth based, and spatial-ratio data points. AS ABOVE
- The model chosen is robust, as we tested whether SVM would be better.  Random Forest (RF) performs better because it doesn’t require scaling and can handle small datasets and mixed feature types better than SVM. AS ABOVE
- RF is less sensitive to irrelevant or redundant features, which improves its robustness.
- RF works well with features on different scales, unlike SVM, which requires careful scaling.
- SVM can overfit or underfit more easily with high-dimensional or poorly separated data. ALL AS ABOVE x3 UP
- There are unknown objects that appear in validation and testing, these are classed all as unknown - might be beneficial in future work to further classify these into `unknown-objectname` for more analysis and future classification if so required. FUT
