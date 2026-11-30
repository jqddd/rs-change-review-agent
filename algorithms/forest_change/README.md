# Forest-Chat / Forest-Change supervised inference

This integration exposes the official Forest-Change task checkpoint as a binary forest-cover change detector. It vendors only the original numerical model definitions, not the LLM, training, AnyChange, plotting or data-management applications.

Source revision and file hashes: `UPSTREAM.json`. The actual upstream root LICENSE is retained verbatim as `LICENSE.upstream`. That file is Apache-2.0; upstream README separately describes MIT / academic-only use. This integration does not resolve that inconsistent description or assert broader permissions.

## Task boundary

- Two aligned RGB PNG/JPEG images, exactly 256×256. No automatic resizing, conversion or registration at inference.
- Binary uint8 label mask: 0 no change, 1 forest-cover change. The source data primarily labels tropical/subtropical forest loss.
- Original imagery is approximately 30 m/pixel at source; publisher crops are 480×480 and the model workflow downsamples them to 256×256. No single-tree, species, cause, recovery or arbitrary land-cover-transition claim is made.
- Output area is in pixels. Do not apply a hardcoded 30-m pixel size to a resized PNG or arbitrary user input.

## Implementation

`inference.py` loads the three complete task state dictionaries into the original Encoder, AttentiveEncoder and DecoderTransformer. The encoder's redundant ImageNet initialization is skipped; all current parameters must be replaced by shape-matching task checkpoint tensors. Decoder is retained solely for strict checkpoint validation/residency; caption generation is not exposed and no unpublished word-index mapping is invented.

Two unused mmcv/mmseg ImageNet-initialization imports are removed only in the loaded SegFormer AST. Their helper names raise if invoked; no fake OpenMMLab package is installed. Source numerical modules remain unchanged. Positional embedding indices are bound to the actual input device on this neck instance; original arithmetic is preserved.

The official full checkpoint contains pickled Adam, StepLR and NumPy metric objects, so torch 2.1's weights-only unpickler cannot load it. Full checkpoint deserialization is permitted **only after matching the exact official SHA256** `15e9b59706654d93990479078f5a1f2243617efa8891022643436856814c849c`. Optimizer/scheduler/metric objects are never used or exposed. Arbitrary checkpoints are rejected by this profile.

## Service and resources

- Independent uv service: `mcp_services/forest_change` (Python 3.11, torch 2.1.2+cu121).
- Tool: `rs_forestchat_detect_forest_changes`.
- Capability resource: `rs://capabilities/forestchat`.
- Central checkpoint: `RS-Weight/forest_change/Forest-Change_model.pth` (1,070,220,142 bytes).
- Weight revision: `JimmyBrocko/Forest-Change@073e430c5a39482c0e92cefff7023ee286820d2b`.
- Published raw test split: `RS-Dataset/Forest-Change/official-test`, with source manifest.
- Prepared test images and labels: `RS-Dataset/Forest-Change/prepared-test`, with preparation record.
- MCP smoke pair: `RS-Dataset/mcp-smoke/t05/A.png`, `B.png`; resizing is explicit offline preparation.

These local environment/data/weight paths are not redistributable runtime bundles and are excluded from Git. Verification evidence is under `reports/mcp-t03-t05-20261128/t05`.
