"""Device and provenance adapter for existing, standalone building detectors."""
import os

from mcp_services.common import sha256


def select_device(value):
    import torch

    torch.set_num_threads(int(os.environ.get("RS_NUM_THREADS", "4")))
    if value == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if value.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return value


def verify_weight(path, expected_sha256):
    if sha256(path) != expected_sha256:
        raise ValueError(f"Unrecognized checkpoint bytes: {path}")


class DetectorAdapter:
    def __init__(self, detector, **details):
        self.detector = detector
        self.device = detector.device
        self.details = details

    def detect(self, before, after):
        return self.detector.detect(str(before), str(after))

    def provenance(self):
        return self.details
