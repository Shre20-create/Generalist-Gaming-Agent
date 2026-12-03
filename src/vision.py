import cv2
import numpy as np


class VisionProcessor:

    def __init__(self, image_size=(128, 128)):
        self.image_size = image_size

    def preprocess(self, image, input_format="BGR"):

        if image is None:
            raise ValueError("Input image cannot be None")

        if input_format == "RGB":
            image = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2BGR
            )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        resized = cv2.resize(
            gray,
            self.image_size
        )

        normalized = resized.astype(
            np.float32
        ) / 255.0

        return normalized

    def extract_features(self, image):

        processed = self.preprocess(image)

        features = np.array([
            processed.mean(),
            processed.std(),
            processed.min(),
            processed.max()
        ], dtype=np.float32)

        return features
