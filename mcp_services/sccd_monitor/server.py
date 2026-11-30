"""Official CPU S-CCD historical initialization and online state updates."""
from contextlib import redirect_stdout
from pathlib import Path
import sys

# Import compiled scientific dependencies before stdio reader threads start.
# This initializes libraries only; no observations are fitted at startup.
with redirect_stdout(sys.stderr):
    import pyxccd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from mcp_services.common import InferenceResult
from algorithms.sccd_monitor.inference import process

mcp = FastMCP('rs_sccd_monitor_mcp', instructions='Official CPU S-CCD point time-series monitoring. Requires dated scaled six-band reflectance and canonical quality flags. No neural checkpoint, training, crop classification or automatic causal diagnosis.')
ANNOTATIONS = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)


def execute(analysis_manifest, output_dir, state_path=None):
    try:
        return InferenceResult(**process(analysis_manifest, output_dir, state_path))
    except Exception as exc:
        raise ToolError(f'S-CCD {type(exc).__name__}: {exc}') from exc


@mcp.tool(name='rs_sccd_initialize_monitor', annotations=ANNOTATIONS)
def initialize(
    analysis_manifest: str = Field(description='Absolute local JSON manifest referencing dated six-band integer reflectance NPZ, pixel/sensor/grid identity, as_of, and uncalibrated frozen policy.'),
    output_dir: str = Field(description='Absolute output directory; creates unique state NPZ/JSON, historical seasonal states CSV and result files.'),
) -> InferenceResult:
    """Fit official S-CCD historical states for one pixel using sufficient dated observations. Returns native monitor/queue mode and safe state files; no crop type or anomaly cause is inferred."""
    return execute(analysis_manifest, output_dir)


@mcp.tool(name='rs_sccd_update_monitor', annotations=ANNOTATIONS)
def update(
    analysis_manifest: str = Field(description='Absolute JSON manifest containing strictly newer observations with the same identity, units, bands and frozen policy as saved state.'),
    state_path: str = Field(description='Absolute monitor_state JSON returned by initialization or the previous update; its paired NPZ is checked and loaded without pickle.'),
    output_dir: str = Field(description='Absolute output directory for a new immutable state version and result record.'),
) -> InferenceResult:
    """Update official S-CCD recursively with new observations. Rejects state mismatches, duplicate/replayed dates and future leakage. Returns spectral monitoring state, not agricultural causation."""
    return execute(analysis_manifest, output_dir, state_path)


@mcp.resource('rs://capabilities/sccd_monitor')
def capabilities() -> str:
    import json
    return json.dumps({'schema_version': '0.1', 'task_id': 'T07', 'algorithm': 'S-CCD', 'package': 'pyxccd==1.1.1',
        'tools': ['rs_sccd_initialize_monitor', 'rs_sccd_update_monitor'], 'device': 'cpu',
        'input': 'Single-point dated six-band blue/green/red/nir/swir1/swir2 reflectance scaled10000, QA, identity and as_of',
        'state_format': 'identity-bound JSON + SHA256 checked NPZ; allow_pickle=False',
        'outputs': ['monitor_state','monitor_arrays','seasonal_states','current_model','run_record'],
        'supported_devices': ['cpu'], 'gpu_applicable': False, 'input_kind': 'point_time_series_manifest',
        'training_tool_exposed': False,
        'policy_calibrated': False, 'independent_agricultural_accuracy_validated': False,
        'limitations': ['not RGB-pair change detection','not full-field raster inference','no crop type or anomaly cause','historical states do not prove past online warning']})

if __name__ == '__main__':
    mcp.run(transport='stdio')
