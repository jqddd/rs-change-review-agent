"""Optional evidence on top of the original CPU detector pass. No new MCP tools."""
from __future__ import annotations

import logging
import os

from agent_framework.alert_evidence import FOREST_SHA256, ROAD_SHA256, VERSION
from mcp_services.common import InferenceService, sha256

_LOG = logging.getLogger(__name__)


class AlertService(InferenceService):
    """Only used by the forest-cover and road detection services."""

    @property
    def capture_inputs(self):
        return self.task == "forest_change" and os.environ.get("RS_ALERT_EVIDENCE") == "1"

    def predict_with_diagnostics(self, before, after, frames):
        if (os.environ.get("RS_ALERT_EVIDENCE") != "1" or str(self.backend.device) != "cpu"
                or self.input_size != (256, 256)):
            return super().predict_with_diagnostics(before, after, frames)
        if self.task == "forest_change":
            from algorithms.forest_change.inference import binary_mask_from_logits as decode
            expected = FOREST_SHA256
        elif self.task == "road_change":
            from mcp_services.mci_road.backend import road_mask_from_logits as decode
            expected = ROAD_SHA256
        else:
            return super().predict_with_diagnostics(before, after, frames)

        # These two operations exactly mirror the official detect() methods. Inference
        # and decoding errors remain detector errors, never converted into a success.
        logits = self.backend.predict_logits(before, after)
        mask = decode(logits)
        if self.weight_digest is None:
            self.weight_digest = sha256(self.weight_path)
        if self.weight_digest != expected or not mask.any() or mask.all():
            return mask, {}
        try:
            from mcp_services.cross_scene.alert_rules import assess
            flag = assess(self.task, logits, frames)
            if flag is None:
                return mask, {}
            if flag not in ("weak", "uncertain", "unassessed"):
                raise ValueError("Invalid alert evidence")
        except Exception:
            # Avoid logging paths, image contents or intermediate tensor values.
            _LOG.warning("Optional candidate evidence unavailable. Original mask kept.")
            flag = "unassessed"
        return mask, {"alert_policy": VERSION, "alert_evidence": flag}
