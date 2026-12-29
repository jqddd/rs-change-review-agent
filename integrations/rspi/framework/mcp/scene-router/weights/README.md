# scene-router 权重清单

版本和校验值来自外部源码 `06ef4b05eec1023a373424852a7c8086d009af0c` 的 `configs/registry/models.json`。本目录不分发模型。统一网盘地址和提取码待维护方回填，当前须自行取得合法授权的匹配文件。表中路径相对于本目录或外部 `RSPI_MCP_WEIGHTS_DIR`，后者应指向包含 `RS-Weight/` 或 `Multi_change/` 的父目录。

| 版本 | 放置路径 | 字节 | SHA-256 | 网盘 | 提取码 |
| --- | --- | ---: | --- | --- | --- |
| R031 | `Multi_change/models_ckpt/MCI_model.pth` | 913762855 | `34c6926342c40fdd6d50b43d50257cb46cb6b61763448de9ee551828a64b3eb9` | 待回填 | 待回填 |
| R022 | `RS-Weight/bifa/SYSU.pth` | 62804667 | `eebc9903582f8b02afe0464a875ae5dcf1c8ae01a1def7696d647d9635e534c9` | 待回填 | 待回填 |
| R007 | `RS-Weight/changeformer_dsifn/best_ckpt.pt` | 492671152 | `df2bc1e3e48980c6d6f5dfd226eaea38a0a950f62f117b0a0f903f2c9b491330` | 待回填 | 待回填 |
| R023 | `RS-Weight/bifa/DSIFN.pth` | 62804667 | `bb9ee161fa5aae3e47cc505aa6eed197f077ad040a033e3e9675b709698f3034` | 待回填 | 待回填 |
| R032 | `RS-Weight/mambascd_second/MambaSCD_Tiny_SECOND_SeK_0.2208.pth` | 148843974 | `836065516ceef09689fd3180d7aba8b8777523cb9c41b4e7ff982551d989ee4a` | 待回填 | 待回填 |
| R040 | `RS-Weight/forest_change/Forest-Change_model.pth` | 1070220142 | `15e9b59706654d93990479078f5a1f2243617efa8891022643436856814c849c` | 待回填 | 待回填 |
| R024 | `RS-Weight/bifa/CLCD.pth` | 62804667 | `33e7ef9b34c1a437b58de2fdce8cf4610cda59fd79c6f8177ec37f452a7b1ae3` | 待回填 | 待回填 |
| R063 | `RS-Weight/bbunet/bbunet_r18_state_dict.pt` | 140927146 | `c59a3902b021ba66470fc046868790fa9a377201fa7222767fd5bd65415911a6` | 待回填 | 待回填 |
| R065 | `RS-Weight/changeos/changeos_r18.pt` | 101533784 | `bc7154bc630b18a1995a28a5c4778279cb4e0088195ae403cab6285047a85752` | 待回填 | 待回填 |
| R076 | `RS-Weight/fc_siam_diff/net_final.pth.tar` | 5461513 | `bae5c55b7c6c9cfd979538dc10930f5cf28d0a8825812d8e398487ab30bde96b` | 待回填 | 待回填 |
| R090 | `RS-Weight/anychange/sam_vit_b_01ec64.pth` | 375042383 | `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912` | 待回填 | 待回填 |
| R052 | `RS-Weight/floodvit/floodvit_state_dict.pt` | 822270610 | `75772dc4d5308c43f8db8f86fb6e80b1032d5444f9933195992a3cc3bedbbf19` | 待回填 | 待回填 |
| R056 | `RS-Weight/worldfloods/model.pt` | 31140105 | `f2ffb06e3d2ed71501267492e2b253548ddc113e95f40f19367e97734689f5b8` | 待回填 | 待回填 |
| R061 | `RS-Weight/prithvi_burn/Prithvi_EO_V2_300M_BurnScars.pt` | 1297798380 | `0c5f9334be9a75c9006387ab8f3dc05a55ea7fb5ef7956717316be57c62954d3` | 待回填 | 待回填 |

按任务准备即可。T02 使用 R031，T03 256 使用 R022 和 R007，T03 512 使用 R023，T04 使用 R032，T05 使用 R040，T06 使用 R024。宿主 `bind.py` 会在准备任务时校验所需文件，缺失或不匹配直接停止。不会自动下载。已备齐全部十四个文件时，可在权重根目录执行 `sha256sum -c /abs/path/to/scene-router/weights/SHA256SUMS.txt`。

新增 T08 的 R052、R056 与 T09 的 R061 使用 [special.py](../special.py) 对应的[专用配置](../DEPLOYMENT.md)。原专用任务 T10、T11、T14、T18 分别使用 R063、R065、R076、R090。请同时按[专用任务配置](../README.md#专用任务的权重与配置)提供源码相对路径并设置检测器环境。仅使用 RGB 时只核对前七项。
