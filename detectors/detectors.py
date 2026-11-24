import torch
import cv2
import numpy as np

def remove_outliers_ransac(keypoints1, keypoints2, matches, threshold=5.0):

    print(f"Removing outliers using RANSAC. Initial number of matches: {len(matches)}")
    print(f"Using threshold: {threshold}")
    if len(matches) < 8:
        return []
    try:
        pts1 = np.float32([keypoints1[m.queryIdx].pt for m in matches])
        pts2 = np.float32([keypoints2[m.trainIdx].pt for m in matches])
    except IndexError as e:
        print(f"IndexError: {e}. keypoints1 length: {len(keypoints1)}, keypoints2 length: {len(keypoints2)}")
        return []

    F, mask = cv2.findHomography(pts1, pts2, cv2.FM_RANSAC, threshold, 0.99)
    if F is None or mask is None:
        return []
    inliers = [m for m, ok in zip(matches, mask.ravel()) if ok]

    print(f"Number of matches after RANSAC: {len(inliers)}")
    return inliers
