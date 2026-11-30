# T11 ChangeOS-r18 本机验证

2026-11-29。已实现官方ChangeOS-r18的离线建筑定位与损毁等级推理，独立uv环境和MCP封装。工具为 `rs_changeos_assess_building_damage`，资源 `rs://capabilities/changeos`。

`tests.log`：22项输入、有效区、对象投票与文件契约检查通过；显式fake-backend输出检查不冒充真实权重验证。

`native_cpu.json`、`native_cuda.json`：官方完整TorchScript（25,247,350参数）在CPU/GPU各实际执行两次；推理期间网络连接被禁止。12组随机定位/损毁标签与锁定版本作者 `_object_vote` 输出逐值完全一致。

本合成1024×1024栅格共128个无效像素。CPU/GPU各次均定位25,118个建筑候选像素，投票为class1未损；这是合成输入产生的模型输出，没有灾害GT，不构成场景精度或可信度。

CPU约7.13/6.74秒，GPU约0.88/0.97秒，为本机样例含首次加载/IO的本次直接运行记录，不含LLM、完整数据预处理或真实场景成本。实际MCP验收另外由root统一执行与保存，不能用本直接调用报告替代协议证据。

权重源自作者GitHub v0.2 Release，文件大小与Release元数据一致，SHA256固定；Release未提供publisher digest。源码树未见LICENSE，setup分类器提到Apache但license字段为空，许可证据如实记录在 `algorithms/changeos/UPSTREAM.json`。未复制官方整段模块，也未将权重加入Git。

当前仅RGB ChangeOS分支，没有光学-SAR MMBDA备用分支、自动配准、切块、实例计数或真实灾害事件精度验收。输入/输出和复跑命令见 `algorithms/changeos/README.md`。
