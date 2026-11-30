"""T03 mixed land-cover change; start in this algorithm's independent uv project."""
from pathlib import Path
import sys
from contextlib import redirect_stdout

# On native Windows/SciPy 1.11, loading scipy.io's compiled _iterative
# dependency after stdio/AnyIO reader threads start can deadlock the DLL
# loader. Initialize this library on the main thread before FastMCP starts.
# This does not construct a model, load a checkpoint or run inference.
with redirect_stdout(sys.stderr):
    import scipy.io

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcp_services.common import InferenceService, build_server, resolve_weight


def backend_factory(weight_path, device):
    from mcp_services.changeformer_dsifn.backend import MixedChangeDetector
    return MixedChangeDetector(weight_path, device)


service = InferenceService(
    algorithm="ChangeFormer-DSIFN", task="mixed_landcover_change", training_dataset="DSIFN",
    weight_path=resolve_weight("changeformer_dsifn", "best_ckpt.pt", ROOT / "RS-Weight/changeformer_dsifn/best_ckpt.pt"),
    backend_factory=backend_factory,
    capability_overrides={"task_id": "T03", "scope": "Binary change following DSIFN annotations; no semantic land-cover transitions",
                          "reports_semantic_transitions": False, "independent_domain_accuracy_validated": False})
mcp = build_server(service, "rs_changeformer_dsifn_mcp", "rs_changeformer_detect_mixed_changes",
    "Detect mixed land-cover binary changes using ChangeFormerV6 with verified official DSIFN-CD task weights. "
    "Inputs must be aligned RGB optical PNG/JPEG, native 256x256. Returns a 0/1 label mask, separate preview and provenance. "
    "Class 1 means DSIFN-defined change, not a named land-cover class. No semantic transitions, cause, calibrated confidence or automatic resizing. Creates new local files.")

if __name__ == "__main__":
    mcp.run(transport="stdio")
