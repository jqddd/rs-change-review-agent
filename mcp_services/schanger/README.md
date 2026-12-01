# SChanger-small MCP

The detection tools run fixed S2Looking and LEVIR-CD+ checkpoints with each dataset's published training normalization. Inputs are chronological, fully valid, aligned 256 × 256 RGB PNG/JPEG files. The output is a 0/1 label PNG and its foreground pixel count. CPU inference uses the upstream probability threshold of 0.5.

## Windows setup

From the project root, in an environment with Git and Python 3.11 or 3.12:

```powershell
git clone https://github.com/zhouziyu-cn/SChanger.git work/schanger/upstream
git -C work/schanger/upstream checkout 8ba2784c8570ddd4f1cebc1cfd9bb1bc2ed7acc8
curl.exe -fL https://huggingface.co/Zy-Zhou/schanger/resolve/main/schanger_small_s2looking.pth -o work/schanger/schanger_small_s2looking.pth
curl.exe -fL https://huggingface.co/Zy-Zhou/schanger/resolve/main/schanger_small_levir_plus.pth -o work/schanger/schanger_small_levir_plus.pth
python -m venv mcp_services/schanger/.venv
& mcp_services/schanger/.venv/Scripts/python.exe -m pip install torch==2.7.1 torchvision==0.22.1 timm==1.0.29 mcp==1.30.0 pillow numpy
```

Combine the normal client configuration with `--extra-config configs/agent/schanger.example.json`. Include `schanger` in the service selection. The server verifies the checkpoint SHA-256 before loading it. Set `SCHANGER_HOME` and `SCHANGER_OUTPUT` in a separate local config to use another operator-managed location. The service runs locally once the code and checkpoint have been installed.

## LEVIR-CD+ native overlap review

The single-window Agent can call `schanger_levirplus_review_overlap` in module six when the user authorizes a same-model correction and the configured native-grid verifier binds the ordered inputs to published LEVIR-CD+ parent rasters. The tool checks the bound files and crops native 256 × 256 windows with offsets of −128, 0 and +128 along each axis. Each target pixel takes the prediction from the containing window with the nearest center, with ties resolved by the original window and then by row and column. The original window must reproduce the module-five mask before the Agent can select the candidate.

The handoff archives the crop positions, input and prediction SHA-256 digests, 0-based window ownership map, candidate mask and module-six decision. Module seven measures the selected mask. Missing context or a competing position sensitivity review leaves the initial result in use.

[Official evaluation and normalization](https://github.com/zhouziyu-cn/SChanger/tree/8ba2784c8570ddd4f1cebc1cfd9bb1bc2ed7acc8/evaluation)
