import unittest

import numpy as np

from facelib.S3FDExtractor import S3FDExtractor
from facelib import FaceType
from facelib.LandmarksProcessor import get_transform_mat


class S3FDCompatibilityTests(unittest.TestCase):
    def test_refine_returns_boxes_with_numpy_current(self):
        detector = S3FDExtractor.__new__(S3FDExtractor)
        classifications = np.zeros((1, 1, 2), dtype=np.float32)
        classifications[..., 1] = 0.9
        regressions = np.zeros((1, 1, 4), dtype=np.float32)

        detections = detector.refine([(classifications,), (regressions,)])

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].dtype, np.dtype(int))

    def test_landmark_transform_uses_opencv_compatible_point_type(self):
        landmarks = np.random.RandomState(0).rand(68, 2).astype(np.float32) * 100

        transform = get_transform_mat(landmarks, 256, FaceType.FULL)

        self.assertEqual(transform.shape, (2, 3))


if __name__ == "__main__":
    unittest.main()
