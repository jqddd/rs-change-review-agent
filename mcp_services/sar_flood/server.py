"""T08 local geospatial flood-change service; no training or raw SAR calibration."""
from contextlib import redirect_stdout
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# Initialize compiled geospatial/scientific dependencies before stdio reader threads.
with redirect_stdout(sys.stderr):
    from algorithms.sar_flood.inference import analyze
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from mcp_services.common import InferenceResult

mcp = FastMCP("rs_sentinel1_flood_mcp", instructions="Local CPU inference on prepared georeferenced Sentinel-1 sigma0 data. Requires matching grids and water/terrain auxiliary rasters. Experimental flood candidates only; no raw calibration, training, online GEE access or confirmed flood claims.")


@mcp.tool(name="rs_sentinel1_detect_new_flood", annotations=ToolAnnotations(
    title="Detect open-water flood-change candidates", readOnlyHint=False, destructiveHint=False,
    idempotentHint=False, openWorldHint=False))
def detect(analysis_manifest: str = Field(description="Absolute path of T08 JSON manifest with calibrated before/after Sentinel-1 GeoTIFFs, compatible dates/orbit/polarization, pre-event water, permanent water, slope and an unvalidated named policy profile."),
           output_dir: str = Field(description="Absolute local output directory; a new unique child directory is created.")) -> InferenceResult:
    """Compute after/before LINEAR power-ratio flood candidates and explicit water/terrain/component filters. Outputs continuous ratio/dB change, candidate GeoTIFFs, validity mask and provenance. Not a dB-value ratio, raw SAR processor or confirmed/vegetation-covered/urban flood detector."""
    try:
        with redirect_stdout(sys.stderr):
            return InferenceResult(**analyze(analysis_manifest, output_dir))
    except Exception as exc:
        raise ToolError(f"T08 analysis failed ({type(exc).__name__}): {exc}") from exc


@mcp.resource("rs://capabilities/sar_flood")
def capability_profile() -> str:
    import json
    return json.dumps({"schema_version": "0.1", "task_id": "T08", "algorithm": "UN-SPIDER-inspired local linear-power ratio baseline",
        "input_kind": "sar_geotiff_manifest", "training_tool_exposed": False, "gpu_applicable": False,
        "tool_name": "rs_sentinel1_detect_new_flood", "input_modality": "calibrated terrain-corrected Sentinel-1 IW sigma0 GeoTIFF",
        "supported_devices": ["cpu"], "requires_model_weights": False, "automatic_resampling": False,
        "max_raster_pixels": 4194304,
        "required_auxiliaries": ["pre_event_water", "permanent_water", "slope_degrees"],
        "outputs": ["power_ratio_after_before", "backscatter_change_db", "raw_flood_candidate", "new_flood_candidate", "valid_mask", "run_record"],
        "area_unit": "pixel", "policy_calibrated": False, "scope": "open-water backscatter decrease; not urban/vegetation flood validation",
        "online_data_access": False, "independent_event_accuracy_validated": False,
        "original_gee_script_equivalence": False})


if __name__ == "__main__":
    mcp.run(transport="stdio")
