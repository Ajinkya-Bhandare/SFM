import pandas as pd
import cv2
import numpy as np
import os
import glob

class DataLoader:
    def __init__(self, image_dir, sequence_name):
        image_dir = os.path.join(image_dir, sequence_name)
        self.valid_extensions = ('.jpg', '.png', '.tif')
        print(f"Loading images from directory: {image_dir}")

        image_files = glob.glob(os.path.join(image_dir, '**/*'), recursive=True)
        image_files = [f for f in image_files if os.path.isfile(f)]
        image_files.sort()

        self.image_files = [
            os.path.join(image_dir, f)
            for f in image_files 
            if f.lower().endswith(self.valid_extensions)]

        print(f"Found {len(self.image_files)} image files.")
        self.image_files.sort(key=lambda x: x[0])

    def load_data(self):
        images = []
        for image_path in self.image_files:
            image = cv2.imread(image_path)
            if image is not None:
                images.append(image)
            else:
                print(f"Warning: Could not read image {image_path}")
        return np.array(images)