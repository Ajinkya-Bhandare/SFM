import torch 
import cv2
from matplotlib import pyplot as plt

class LOFTRDetector:
    def __init__(self, confidence_threshold=0.5, scale_factor=1.0):
        # Initialize LOFTR model here
        import kornia as K
        import kornia.feature as KF

        # 1. Select device (CUDA is strongly recommended for transformer-based inference)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 2. Initialize LoFTR with pretrained weights ('outdoor' or 'indoor')
        # 'outdoor' is trained on MegaDepth; 'indoor' is trained on ScanNet
        matcher = KF.LoFTR(pretrained="outdoor").to(device)
        matcher.eval()

        self.matcher = matcher
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.scale_factor = scale_factor

    def convert_loftr_to_cv2(self, mkpts0, mkpts1, confidence=None):
        """Converts LoFTR keypoints into native OpenCV KeyPoint and DMatch structures.

        Args:
            mkpts0 (np.ndarray): Nx2 array of points from image 0.
            mkpts1 (np.ndarray): Nx2 array of points from image 1.
            confidence (np.ndarray, optional): N-length array of match scores.

        Returns:
            tuple: (kp0_list, kp1_list, matches_list)
        """
        kp0_list = []
        kp1_list = []
        matches_list = []

        for i in range(len(mkpts0)):
            # 1. Unpack coordinates
            x0, y0 = mkpts0[i]
            x1, y1 = mkpts1[i]

            # 2. Instantiate cv2.KeyPoint objects
            # Arguments: x, y, size (diameter of meaningful neighborhood)
            kp0 = cv2.KeyPoint(x=float(x0), y=float(y0), size=1.0)
            kp1 = cv2.KeyPoint(x=float(x1), y=float(y1), size=1.0)

            kp0_list.append(kp0)
            kp1_list.append(kp1)

            # 3. Create a cv2.DMatch object
            # Arguments: _queryIdx, _trainIdx, _distance (lower is better, so invert confidence)
            if confidence is not None:
                # OpenCV treats match distance as error metric; lower is stronger.
                distance = float(1.0 - confidence[i])
            else:
                distance = 0.0

            # queryIdx maps to kp0, trainIdx maps to kp1
            match = cv2.DMatch(_queryIdx=i, _trainIdx=i, _distance=distance)
            matches_list.append(match)

        return kp0_list, kp1_list, matches_list

    def prepare(self, image):
        """Grayscale image resized to the network input (sides a multiple of 32), plus the x/y scale.

        The resize goes straight to the target size, and keypoints are mapped back with the exact
        per-axis scale, so the multiple-of-32 rounding does not distort coordinates.
        """
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        tw = max(32, int(round(w * self.scale_factor / 32)) * 32)
        th = max(32, int(round(h * self.scale_factor / 32)) * 32)
        resized = cv2.resize(gray, (tw, th), interpolation=cv2.INTER_AREA)
        return resized, (tw / w, th / h)

    def match_prepared(self, prep0, prep1):
        """Match two outputs of prepare(). Returns (pts0 (M,2), pts1 (M,2), confidence (M,)) in
        original-image pixels, already filtered by confidence_threshold."""
        (img0, (sx0, sy0)), (img1, (sx1, sy1)) = prep0, prep1
        tensor0 = torch.from_numpy(img0).float()[None, None, ...].to(self.device) / 255.0
        tensor1 = torch.from_numpy(img1).float()[None, None, ...].to(self.device) / 255.0
        with torch.inference_mode():
            out = self.matcher({"image0": tensor0, "image1": tensor1})
        mk0 = out["keypoints0"].cpu().numpy().astype("float32")
        mk1 = out["keypoints1"].cpu().numpy().astype("float32")
        conf = out["confidence"].cpu().numpy().astype("float32")
        keep = conf > self.confidence_threshold
        mk0, mk1, conf = mk0[keep], mk1[keep], conf[keep]
        mk0[:, 0] /= sx0
        mk0[:, 1] /= sy0
        mk1[:, 0] /= sx1
        mk1[:, 1] /= sy1
        return mk0, mk1, conf

    def match_arrays(self, img0, img1):
        return self.match_prepared(self.prepare(img0), self.prepare(img1))

    def match_images_legacy(self, img0_raw, img1_raw, plot_confidence_histogram=False):
        """Original implementation, kept for reference: it stretches each image to a multiple of 32
        and only undoes scale_factor, so coordinates are off by up to (31 / side) per axis."""
        return self._match_images_stretch(img0_raw, img1_raw, plot_confidence_histogram)

    def match_images(self, img0_raw, img1_raw, plot_confidence_histogram=False):
        mk0, mk1, conf = self.match_arrays(img0_raw, img1_raw)
        if plot_confidence_histogram:
            plt.hist(conf, bins=50)
            plt.title("Histogram of LoFTR Match Confidence Scores (above threshold)")
            plt.show()
        kp0_list, kp1_list, matches_list = self.convert_loftr_to_cv2(mk0, mk1, conf)
        return kp0_list, kp1_list, None, None, matches_list

    def _match_images_stretch(self, img0_raw, img1_raw, plot_confidence_histogram=False):
        # Standardize dimensions to be a multiple of 32
        h0, w0 = (img0_raw.shape[0] // 32) * 32, (img0_raw.shape[1] // 32) * 32
        h1, w1 = (img1_raw.shape[0] // 32) * 32, (img1_raw.shape[1] // 32) * 32

        img0_raw = img0_raw if img0_raw.ndim == 2 else cv2.cvtColor(img0_raw, cv2.COLOR_BGR2GRAY)
        img1_raw = img1_raw if img1_raw.ndim == 2 else cv2.cvtColor(img1_raw, cv2.COLOR_BGR2GRAY)

        img0_resized = cv2.resize(img0_raw, (w0, h0))
        img1_resized = cv2.resize(img1_raw, (w1, h1))

        img0_resized = cv2.resize(img0_resized, None, fx=self.scale_factor, fy=self.scale_factor)
        img1_resized = cv2.resize(img1_resized, None, fx=self.scale_factor, fy=self.scale_factor)

        # Convert numpy arrays to float tensors [Batch, Channel, Height, Width]
        tensor0 = torch.from_numpy(img0_resized).float()[None, None, ...].to(self.device) / 255.0
        tensor1 = torch.from_numpy(img1_resized).float()[None, None, ...].to(self.device) / 255.0
        # tensor0 = tensor0.permute(0, 3, 1, 2)  # NHWC to NCHW
        # tensor1 = tensor1.permute(0, 3, 1, 2)  # NHWC to NCHW
        
        input_dict = {"image0": tensor0, "image1": tensor1}

        # 4. Perform detector-free inference
        with torch.inference_mode():
            correspondences = self.matcher(input_dict)

        # 5. Extract matched keypoint coordinates and confidence metrics
        mkpts0 = correspondences["keypoints0"].cpu().numpy()  # Nx2 array (x, y) in image0
        mkpts1 = correspondences["keypoints1"].cpu().numpy()  # Nx2 array (x, y) in image1
        confidence = correspondences["confidence"].cpu().numpy() # N matching scores

        print
        # Scale the keypoint coordinates back to the original image size
        mkpts0[:, 0] *= 1/self.scale_factor
        mkpts0[:, 1] *= 1/self.scale_factor
        mkpts1[:, 0] *= 1/self.scale_factor
        mkpts1[:, 1] *= 1/self.scale_factor

        # Filter matches based on confidence threshold
        valid_matches_mask = confidence > self.confidence_threshold
        mkpts0_filtered = mkpts0[valid_matches_mask]
        mkpts1_filtered = mkpts1[valid_matches_mask]

        if plot_confidence_histogram:
            plt.hist(confidence, bins=50)
            plt.title("Histogram of LoFTR Match Confidence Scores")
            plt.xlabel("Confidence Score")
            plt.ylabel("Frequency")
            plt.axvline(x=self.confidence_threshold, color='r', linestyle='--', label=f'Threshold = {self.confidence_threshold}')
            plt.legend()
            plt.show()
        
        # Convert filtered keypoints to OpenCV format
        kp0_list, kp1_list, matches_list = self.convert_loftr_to_cv2(mkpts0_filtered, mkpts1_filtered, confidence[valid_matches_mask])

        # Kp1, KP2, Des1, Des2 are not available in LoFTR, so we return None for descriptors
        return kp0_list, kp1_list, None, None, matches_list  