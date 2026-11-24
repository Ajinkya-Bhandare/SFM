import cv2

class ORBDetector:
    def __init__(
            self,
            nfeatures=500,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=31,
            firstLevel=0,
            WTA_K=2,
            scoreType=cv2.ORB_HARRIS_SCORE,
            patchSize=31,
            fastThreshold=20
            ):
        self.orb = cv2.ORB_create(
            nfeatures,
            scaleFactor,
            nlevels,
            edgeThreshold,
            firstLevel,
            WTA_K,
            scoreType,
            patchSize,
            fastThreshold,
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True) 

    def detect_and_compute(self, image):
        if image is None:
            raise ValueError("Input image is None.")

        keypoints, descriptors = self.orb.detectAndCompute(image, None)

        return keypoints, descriptors

    def match_features(self, descriptors1, descriptors2):
        if descriptors1 is None or descriptors2 is None:
            return []

        if len(descriptors1) == 0 or len(descriptors2) == 0:
            return []

        # ORB descriptors are binary strings,
        # so NORM_HAMMING is the correct distance metric.
        matches = self.matcher.match(descriptors1, descriptors2)

        return sorted(matches, key=lambda match: match.distance)

    def match_images(self, image1, image2):
        keypoints1, descriptors1 = self.detect_and_compute(image1)
        keypoints2, descriptors2 = self.detect_and_compute(image2)

        matches = self.match_features(descriptors1, descriptors2)
        return keypoints1, keypoints2, descriptors1, descriptors2, matches
