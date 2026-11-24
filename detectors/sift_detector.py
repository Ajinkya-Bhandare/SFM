
import cv2
import hashlib
import numpy as np

class SIFTDetector:
    def __init__(
        self,
        nfeatures=500,
        nOctaveLayers=3,
        contrastThreshold=0.04,
        edgeThreshold=10,
        sigma=1.6,
        matcher_type="flann",
        matcher_params=None
    ):

        self.matcher_type = matcher_type
        self.base_params = {
            "nfeatures": nfeatures,
            "nOctaveLayers": nOctaveLayers,
            "contrastThreshold": contrastThreshold,
            "edgeThreshold": edgeThreshold,
            "sigma": sigma,
        }
        self.matcher_params = matcher_params

        self.cache = {}
        self.matcher = self._get_matcher()
        self.detector = self._get_sift(self.base_params)

    def _get_matcher(self):

        if self.matcher_type == "bf":
            return cv2.BFMatcher(
                self.matcher_params.get("normType", cv2.NORM_L2),
                crossCheck=self.matcher_params.get("crossCheck", False)
            )

        elif self.matcher_type == "flann":
            index_params = dict(
                algorithm=self.matcher_params.get("algorithm", 1),
                trees=self.matcher_params.get("trees", 5)
            )

            search_params = dict(checks=self.matcher_params.get("checks", 50))

            return cv2.FlannBasedMatcher(
                index_params,
                search_params
            )

        else:
            raise ValueError("Invalid matcher_type")

    def _image_hash(self, image):

        return hashlib.sha256(
            np.ascontiguousarray(image).tobytes()
        ).hexdigest()

    def _get_sift(self, params):

        return cv2.SIFT_create(
            nfeatures=params["nfeatures"],
            nOctaveLayers=params["nOctaveLayers"],
            contrastThreshold=params["contrastThreshold"],
            edgeThreshold=params["edgeThreshold"],
            sigma=params["sigma"]
        )

    def detect_and_compute(self, image):

        if image is None:
            raise ValueError("Input image is None")

        image_id = self._image_hash(image)

        # Return cached features if available
        if image_id in self.cache:
            return self.cache[image_id]

        keypoints, descriptors = self.detector.detectAndCompute(
            image, None
        )

        count = len(keypoints)
        result = {
            "keypoints": keypoints,
            "descriptors": descriptors,
            "n_keypoints": count,
        }

        self.cache[image_id] = result

        return result

    def match_features(self, descriptors1, descriptors2):

        if descriptors1 is None or descriptors2 is None:
            return []

        if len(descriptors1) == 0 or len(descriptors2) == 0:
            return []

        matches = self.matcher.match(
            descriptors1,
            descriptors2
        )

        return sorted(
            matches,
            key=lambda match: match.distance
        )

    def match_images(self, image1, image2):

        features1 = self.detect_and_compute(image1)
        features2 = self.detect_and_compute(image2)

        keypoints1 = features1["keypoints"]
        keypoints2 = features2["keypoints"]

        descriptors1 = features1["descriptors"]
        descriptors2 = features2["descriptors"]

        matches = self.match_features(
            descriptors1,
            descriptors2
        )

        return (
            keypoints1,
            keypoints2,
            descriptors1,
            descriptors2,
            matches
        )

    def clear_cache(self):
        self.cache.clear()
