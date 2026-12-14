import torch
import cv2
# Initialize SuperPoint model here
import kornia as K
import kornia.feature as KF
from transformers import AutoImageProcessor, SuperPointForKeypointDetection
MODEL_ID = "magic-leap-community/superpoint"

class SuperPointDetector:
    def __init__(self, max_keypoints=-1, keypoint_threshold=0.005):

        # 1. Select device (CUDA is strongly recommended for transformer-based inference)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
        # Load model and processor
        self.processor = AutoImageProcessor.from_pretrained(MODEL_ID)

        # max_keypoints=-1 keeps every keypoint above keypoint_threshold
        self.model = SuperPointForKeypointDetection.from_pretrained(
            MODEL_ID,
            max_keypoints=max_keypoints,
            keypoint_threshold=keypoint_threshold,
        ).to(self.device)

        self.model.eval()

        # 3. Set the matcher
        self.matcher = KF.LightGlue(pretrained="superpoint").to(self.device)

    def detect_and_compute(self, image):
        # Convert image to tensor and normalize
        inputs = self.processor(
                image,
                return_tensors="pt"
            ).to(self.device)
        
        with torch.inference_mode():
            outputs = self.model(**inputs)

        # Convert keypoints to original image coordinates
        height, width = image.shape[:2]
        results = self.processor.post_process_keypoint_detection(
            outputs,
            [(height, width)]
        )

        features = results[0]

        keypoints = features["keypoints"]
        descriptors = features["descriptors"]

        return keypoints, descriptors

    def match_features(self, img0, img1, keypoints0, keypoints1, descriptors0, descriptors1):
        """
        Args:
            feat0: dict containing keypoints and descriptors
            feat1: dict containing keypoints and descriptors

            img0: First image (H, W, C) or PIL image
            img1: Second image (H, W, C) or PIL image

        Returns:
            mkpts0: Matched keypoints in image0
            mkpts1: Matched keypoints in image1
            confidence: Matching confidence scores
        """

        # Get keypoints and descriptors
        kpts0 = keypoints0.to(self.device).float()
        kpts1 = keypoints1.to(self.device).float()

        desc0 = descriptors0.to(self.device).float()
        desc1 = descriptors1.to(self.device).float()

        # Add batch dimension if necessary
        if kpts0.ndim == 2:
            kpts0 = kpts0.unsqueeze(0)

        if kpts1.ndim == 2:
            kpts1 = kpts1.unsqueeze(0)

        if desc0.ndim == 2:
            desc0 = desc0.unsqueeze(0)

        if desc1.ndim == 2:
            desc1 = desc1.unsqueeze(0)

        # Image sizes: (width, height). img0/img1 may be images or (height, width) tuples.
        h0, w0 = img0.shape[:2] if hasattr(img0, "shape") else img0[:2]
        h1, w1 = img1.shape[:2] if hasattr(img1, "shape") else img1[:2]

        image_size0 = torch.tensor(
            [[w0, h0]],
            dtype=torch.float32,
            device=self.device
        )

        image_size1 = torch.tensor(
            [[w1, h1]],
            dtype=torch.float32,
            device=self.device
        )

        # Prepare LightGlue input
        data = {
            "image0": {
                "keypoints": kpts0,
                "descriptors": desc0,
                "image_size": image_size0,
            },
            "image1": {
                "keypoints": kpts1,
                "descriptors": desc1,
                "image_size": image_size1,
            },
        }

        # Match features
        output = self.matcher(data)

        # Extract matching indices and scores
        matches = output["matches"][0]
        confidence = output["scores"][0]

        # Convert to OpenCV DMatch objects
        cv_matches = []

        for idx, (i, j) in enumerate(matches.tolist()):
            score = confidence[idx].item()

            cv_matches.append(
                cv2.DMatch(
                    _queryIdx=int(i),
                    _trainIdx=int(j),
                    _imgIdx=0,
                    _distance=float(1.0 - score)
                )
            )

        return cv_matches

    def match_images(self, img1, img2):
        # 1. Detect keypoints and compute descriptors for both images
        keypoints1, descriptors1 = self.detect_and_compute(img1)
        keypoints2, descriptors2 = self.detect_and_compute(img2)

        # 2. Match features between the two images
        matches = self.match_features(
            img1, img2, keypoints1, keypoints2, descriptors1, descriptors2
        )
        keypoints1 = keypoints1.cpu().numpy()
        keypoints2 = keypoints2.cpu().numpy()

        keypoints1 = [cv2.KeyPoint(x=float(x1), y=float(y1), size=1.0) for x1, y1 in keypoints1]
        keypoints2 = [cv2.KeyPoint(x=float(x2), y=float(y2), size=1.0) for x2, y2 in keypoints2]
        
        descriptors1 = descriptors1.cpu().numpy()
        descriptors2 = descriptors2.cpu().numpy()
        return keypoints1, keypoints2, descriptors1, descriptors2, matches
