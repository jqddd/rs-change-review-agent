# Scene C 53 项交付权重

`SceneC-53-weights.zip` 包含正式交付 53 项范围对应的 22 份运行权重，共 7,951,260,581 字节。文件路径、字节数和 SHA-256 与上游提交 `06ef4b05eec1023a373424852a7c8086d009af0c` 的 `configs/registry/models.json` 一致。下载地址和提取码待维护方登记。

## 安装与校验

1. 取得权重包与同目录的 `SceneC-53-weights.zip.sha256` 后，在两文件所在目录执行 `sha256sum -c SceneC-53-weights.zip.sha256`。
2. 将 ZIP 完整解压到专用目录，保留 `algorithms/`、`RS-Weight/` 和 `Multi_change/` 三个子目录。
3. 进入解压目录，执行 `sha256sum -c SHA256SUMS.txt`。使用 PowerShell 时，可以通过 `Get-FileHash -Algorithm SHA256` 分别核对 ZIP 和 [SHA256SUMS.txt](SHA256SUMS.txt) 中的文件。
4. 将解压目录设为部署配置的 `checkpoint_root`，或为绑定入口设置 `RSPI_MCP_WEIGHTS_DIR`。配置示例见[部署指南](../DEPLOYMENT.md)及[服务配置](../SERVICES.md)。

[放置清单](../placement.csv)中的 `archive_path` 相对于 ZIP 根，`checkpoint_path` 相对于 `checkpoint_root`。R012 使用两份检查点，R028 使用转换后的运行权重。独立建筑入口及其专有权重不在本次交付范围。

| 交付原表编号 | 登记号 | 相对路径 | 字节数 | SHA-256 |
| ---: | --- | --- | ---: | --- |
| 1 | R001 | `RS-Weight/tinycd/levir_best.pth` | 1276499 | `743645b87199c96bd0c3271ae5df6f0918b3f1d84618dfb9396843ca08ee4a3e` |
| 1 | R002 | `RS-Weight/tinycd_whu/whu_best.pth` | 1276627 | `13759cd8ccaa1397ad086a848f6d306ccc51df1ae468aecdfc2a7722fc5a8fb4` |
| 2 | R003 | `algorithms/bit/checkpoints/best_ckpt.pt` | 60048699 | `c159ba76143447f58c9f367ce8126a0014f2e4ba218cdb97cca173952c38cb3b` |
| 3 | R006 | `algorithms/changeformer/checkpoints/best_ckpt.pt` | 492671152 | `db0dd783c3c3f27d02f55f24fa8199d2b2b47c422c7f7bd2e4d96e2fa65d69f2` |
| 3 | R007 | `RS-Weight/changeformer_dsifn/best_ckpt.pt` | 492671152 | `df2bc1e3e48980c6d6f5dfd226eaea38a0a950f62f117b0a0f903f2c9b491330` |
| 4 | R009 | `algorithms/snunet/checkpoints/snunet_levir_c16.pth` | 12143386 | `314d74b0b16261e6d0917b995673de660c7b13e02e475aeec019dca9e98ef671` |
| 5 | R012 | `algorithms/ddpm_cd/checkpoints/diffusion-model-I190000_E97_gen.pth` | 1564451029 | `fbc657dad536ec4ee7a43599d9d6f497d68dda7ebff49fa6d3af66f3432d56df` |
| 5 | R012 | `algorithms/ddpm_cd/checkpoints/cd-levir-50-100-400-best_cd_model_gen.pth` | 185642343 | `ed871000590ca88986b33b568705782643f4e972cb3374a28c35cb120e55197c` |
| 6 | R028 | `RS-Weight/changer_s2looking/changer_r18_s2looking_state_dict.pt` | 45664801 | `cd61dfdec9c5511bb21de781325ccf2522b26ab5da69f1b72dd17c89e37d8022` |
| 7 | R031 | `Multi_change/models_ckpt/MCI_model.pth` | 913762855 | `34c6926342c40fdd6d50b43d50257cb46cb6b61763448de9ee551828a64b3eb9` |
| 11 | R022 | `RS-Weight/bifa/SYSU.pth` | 62804667 | `eebc9903582f8b02afe0464a875ae5dcf1c8ae01a1def7696d647d9635e534c9` |
| 11 | R023 | `RS-Weight/bifa/DSIFN.pth` | 62804667 | `bb9ee161fa5aae3e47cc505aa6eed197f077ad040a033e3e9675b709698f3034` |
| 11 | R024 | `RS-Weight/bifa/CLCD.pth` | 62804667 | `33e7ef9b34c1a437b58de2fdce8cf4610cda59fd79c6f8177ec37f452a7b1ae3` |
| 13 | R032 | `RS-Weight/mambascd_second/MambaSCD_Tiny_SECOND_SeK_0.2208.pth` | 148843974 | `836065516ceef09689fd3180d7aba8b8777523cb9c41b4e7ff982551d989ee4a` |
| 14 | R040 | `RS-Weight/forest_change/Forest-Change_model.pth` | 1070220142 | `15e9b59706654d93990479078f5a1f2243617efa8891022643436856814c849c` |
| 17 | R052 | `RS-Weight/floodvit/floodvit_state_dict.pt` | 822270610 | `75772dc4d5308c43f8db8f86fb6e80b1032d5444f9933195992a3cc3bedbbf19` |
| 19 | R056 | `RS-Weight/worldfloods/model.pt` | 31140105 | `f2ffb06e3d2ed71501267492e2b253548ddc113e95f40f19367e97734689f5b8` |
| 21 | R061 | `RS-Weight/prithvi_burn/Prithvi_EO_V2_300M_BurnScars.pt` | 1297798380 | `0c5f9334be9a75c9006387ab8f3dc05a55ea7fb5ef7956717316be57c62954d3` |
| 22 | R063 | `RS-Weight/bbunet/bbunet_r18_state_dict.pt` | 140927146 | `c59a3902b021ba66470fc046868790fa9a377201fa7222767fd5bd65415911a6` |
| 24 | R065 | `RS-Weight/changeos/changeos_r18.pt` | 101533784 | `bc7154bc630b18a1995a28a5c4778279cb4e0088195ae403cab6285047a85752` |
| 28 | R076 | `RS-Weight/fc_siam_diff/net_final.pth.tar` | 5461513 | `bae5c55b7c6c9cfd979538dc10930f5cf28d0a8825812d8e398487ab30bde96b` |
| 33 | R090 | `RS-Weight/anychange/sam_vit_b_01ec64.pth` | 375042383 | `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912` |
