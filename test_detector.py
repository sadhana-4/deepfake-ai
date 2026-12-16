from io import BytesIO
import unittest

import numpy as np
from PIL import Image

from detector import MODEL, ROOT, analyze, assessment, face_crop, load_image


class DetectionTests(unittest.TestCase):
    def test_score_bands(self):
        self.assertEqual(assessment(0.35), "Possible face swap")
        self.assertEqual(assessment(0.50), "Inconclusive")
        self.assertEqual(assessment(0.65), "Leans toward unmanipulated")
        with self.assertRaises(ValueError):
            assessment(float("nan"))

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            load_image(b"NOT-AN-IMAGE")

    def test_blank_image_returns_no_score(self):
        stream = BytesIO()
        Image.new("RGB", (256, 256), "white").save(stream, format="PNG")
        crop, faces = face_crop(load_image(stream.getvalue()))
        result = analyze(crop, faces)
        self.assertEqual(result.faces_detected, 0)
        self.assertIsNone(result.model_score_real)

    def test_sample_face_detected(self):
        rgb = load_image((ROOT / "assets" / "astronaut.png").read_bytes())
        crop, faces = face_crop(rgb)
        self.assertGreaterEqual(faces, 1)
        self.assertEqual(crop.ndim, 3)

    @unittest.skipUnless(MODEL.is_file(), "Run detector.py --download for live inference test")
    def test_live_model_sample(self):
        rgb = load_image((ROOT / "assets" / "astronaut.png").read_bytes())
        result = analyze(*face_crop(rgb))
        self.assertIsNotNone(result.model_score_real)
        self.assertTrue(np.isclose(result.model_score_real + result.model_score_face_swap, 1))


if __name__ == "__main__":
    unittest.main()
