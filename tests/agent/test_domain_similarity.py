import tempfile
from pathlib import Path
import struct
from types import SimpleNamespace
import unittest
from zlib import crc32

import numpy as np
from PIL import Image

from agent_framework.domain_similarity import rank_features, read_rgb


class DomainSimilarityTests(unittest.TestCase):
    def test_rgb_input_rejects_resizing_transparency_and_other_formats(self):
        with tempfile.TemporaryDirectory() as temp:
            for name, mode, size, options in (
                ("native.png", "RGB", (256, 256), {}),
                ("large.png", "RGB", (512, 512), {}),
                ("alpha.png", "RGBA", (256, 256), {}),
                ("transparent.png", "RGB", (256, 256), {"transparency": (0, 0, 0)}),
                ("animated.png", "RGB", (256, 256),
                 {"save_all": True, "append_images": [Image.new("RGB", (256, 256), "red")]}),
                ("single-frame-apng.png", "RGB", (256, 256), {}),
                ("jpeg.jpg", "RGB", (256, 256), {}),
            ):
                with self.subTest(name=name):
                    path = Path(temp) / name
                    Image.new(mode, size).save(path, **options)
                    if name == "single-frame-apng.png":
                        original = path.read_bytes()
                        controls = b""
                        for kind, data in ((b"acTL", struct.pack(">II", 1, 0)),
                                           (b"fcTL", struct.pack(">IIIIIHHBB", 0, 256, 256, 0, 0, 1, 10, 0, 0))):
                            controls += struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc32(kind + data))
                        path.write_bytes(original[:33] + controls + original[33:])
                    if name == "native.png":
                        self.assertEqual(read_rgb(path).shape, (256, 256, 3))
                    else:
                        with self.assertRaises(ValueError):
                            read_rgb(path)

    def test_stats_uses_one_reference_fit_and_each_domains_nearest_joint_distance(self):
        def fit(rows):
            self.assertEqual([row["color"].item() for row in rows], [1, 9, 7])
            return 2

        def distances(query, ref, scale):
            return {"exp4": {"distance": abs(query["color"].item() - ref["color"].item()) / scale}}

        module = SimpleNamespace(fit=fit, distances=distances)
        result = rank_features("stats", module, {"color": np.array([9])},
                               {"color": np.array([[1], [7], [9]])}, ["A", "B", "A"])
        self.assertEqual(result, [{"dataset": "A", "distance": 0}, {"dataset": "B", "distance": 1}])

    def test_dino_uses_reference_distances_and_stable_domain_ties(self):
        def compute_distances(query, groups):
            self.assertEqual(query.tolist(), [1])
            self.assertEqual([ref.tolist() for ref in groups["B"]], [[2], [4]])
            return {domain: {"exp5": {"distance": 0.1}, "exp6": {"distance": 0.9}} for domain in groups}

        module = SimpleNamespace(compute_distances=compute_distances)
        result = rank_features("dino", module, {"vector": np.array([1])},
                               {"vector": np.array([[2], [3], [4]])}, ["B", "A", "B"])
        self.assertEqual(result, [{"dataset": "A", "distance": 0.1}, {"dataset": "B", "distance": 0.1}])


if __name__ == "__main__":
    unittest.main()
