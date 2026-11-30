"""MambaSCD-Tiny SECOND semantic-change stdio service."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcp_services.common import InferenceService, build_server, resolve_weight

LABELS = {"0": "background_or_unassigned", "1": "low_vegetation", "2": "non_vegetated_surface",
          "3": "tree", "4": "water", "5": "building", "6": "playground"}


def backend_factory(weight_path, device):
    from mcp_services.mambascd_second.backend import SemanticChangeDetector
    return SemanticChangeDetector(weight_path, device)


service = InferenceService(algorithm='MambaSCD', task='semantic_land_cover_change',
    weight_path=resolve_weight('mambascd_second', 'MambaSCD_Tiny_SECOND_SeK_0.2208.pth',
        ROOT / 'RS-Weight/mambascd_second/MambaSCD_Tiny_SECOND_SeK_0.2208.pth'),
    backend_factory=backend_factory, input_size=(512, 512), training_dataset='SECOND',
    semantic_labels=LABELS, capability_overrides={
        'task_id': 'T04', 'independent_domain_accuracy_validated': False,
        'semantic_output_scope': 'change-gated predictions; unchanged pixels unassigned, not full-scene land-cover truth',
        'original_semantic_head_channels': 7, 'training_semantic_ignore': 'official semantic label0 maps to255 ignore in CE/Lovasz',
        'native_cuda_kernel': False, 'portable_scan_backend': 'pure PyTorch affine prefix, reference-checked',
        'label_limitations': 'SECOND taxonomy only; no crop species, damage level, or causation',
    })
mcp = build_server(service, 'rs_mambascd_second_mcp', 'rs_mambascd_detect_semantic_changes',
    'Detect semantic land-cover changes with MambaSCD-Tiny SECOND weights. Requires aligned native RGB 512x512 PNG/JPEG. '
    'Returns binary change mask, T1/T2 change-gated 0..6 semantics and transition statistics. Class0 is background/unassigned; '
    'do not invent classes outside SECOND taxonomy. Uses portable PyTorch scan; creates new local files, no training.')

if __name__ == '__main__':
    mcp.run(transport='stdio')
