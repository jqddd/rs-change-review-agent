# Scene C 权重交接

七套检测权重按固定源码 examples/scene_c/experts/deployment.template.json 的相对目录放置。下列 SHA-256 同时标识版本。权重网盘链接和提取码待回填。外部源码和启动器见[七后端部署说明](../DEPLOYMENT.md)。请使用已获授权的本地副本，服务不自动下载。DINOv2-S 取自 [固定版本](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056)。

默认根目录是本目录，可用 RSPI_MCP_WEIGHTS_DIR 指向仓库外的资产根目录。DINO 两文件可单独用 SCENE_DINO_DIR 指向所在目录。相对路径均相对根目录。使用默认布局时，在根目录执行 `sha256sum -c /absolute/path/to/SHA256SUMS.txt`。初始化脚本也逐项校验哈希。SChanger 的 upstream 等配套代码仍须按 [部署说明](../README.md) 准备。

| 模型 | 相对路径 | 字节 | SHA-256 |
|---|---|---:|---|
| tinycd | `week4/peer-eval-1214/src/RS-Weight/tinycd/levir_best.pth` | 1276499 | `743645b87199c96bd0c3271ae5df6f0918b3f1d84618dfb9396843ca08ee4a3e` |
| schanger | `week2/交付复验/盲验/batches/v2-f0db028-static/detectors/schanger/schanger_small_s2looking.pth` | 2721974 | `70fe41a9c0c58ac447cd69dfd863c48ae5902186bffc39ab96f99093057b184c` |
| fotbcd_hybridsiam | `week2/交付复验/盲验/batches/v2-f0db028-static/detectors/french/best.pth` | 1317507030 | `01fde316902691e7c97dfb468570611870f916de6e1e70aaf671caea10610eed` |
| schanger_plus | `week2/交付复验/盲验/batches/v2-f0db028-static/detectors/schanger/schanger_small_levir_plus.pth` | 2721974 | `5a8e7bfa3222354d12a55e1f205c86f2e4199384be7e7b91aefbc07ca8408530` |
| bandon_tinycd | `week3/M3M5联合实测/BANDON模型备选/bandon-tinycd.pth.tar` | 3743011 | `bc9aadb02b165fa842b2e98f30ea6684ef924529ddd2557eaf8677c15ff1cea0` |
| gz_dminet | `week4/数据域匹配1215/dev/F/incoming/BANDON/checkpoints/DMINet-GZ/best_ckpt.pt` | 54207041 | `bd66ea4ab8a1c733b4598721128ceeb2c567299fda302d87984f91ec0ca222f8` |
| mci | `mcp-guide/Multi_change/models_ckpt/MCI_model.pth` | 913762855 | `34c6926342c40fdd6d50b43d50257cb46cb6b61763448de9ee551828a64b3eb9` |
| DINOv2-S | `dinov2-small/model.safetensors` | 88249960 | `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` |
| DINOv2-S | `dinov2-small/config.json` | 547 | `1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d` |

## 可选权重

TinyCD-WHU 启用时才校验这一项。核验命令使用独立的 [SHA256SUMS.optional.txt](SHA256SUMS.optional.txt)。

| 模型 | 相对路径 | 字节 | SHA-256 |
|---|---|---:|---|
| tinycd_whu | `RS-Weight/tinycd_whu/whu_best.pth` | 1276627 | `13759cd8ccaa1397ad086a848f6d306ccc51df1ae468aecdfc2a7722fc5a8fb4` |
