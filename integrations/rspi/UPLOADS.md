# Scene C 上传和取件

网页只有用户问题和附件 ID 时，优先使用[从附件到分析的服务端入口](ATTACHMENTS.md)。下文说明已明确文件角色时的底层接口及各产品的详细输入条件。

RSPi 日常会话使用一个请求专属的 `scene_router`。宿主把用户原话、文件角色和可信观测信息交给 `prepare_upload`，拿到专用的 `mcp.json` 后再连接 Pi。系统核对用户要的产品、观测条件、候选工具和权重。完成后由宿主调用 `collect_delivery`，把核验通过的文件登记到本用户的资产库。

本入口覆盖 T01 至 T12、T14 至 T18 共 17 类任务。每个产品有自己的输入条件。任务目录、模型、处理方法与 MCP 动作是四种不同的统计口径。T13 识别后停止，不需要部署 MATLAB。无需恢复实验工作台或使用斜杠命令。

## 最小接入

- **网页**收集原问题、文件和对应的时相或角色，展示补件需求。点选坐标需从画布反算到原图。无法可靠确认的信息交由用户或数据提供者补充。
- **宿主**执行账户鉴权、文件授权、上传大小与资源限制，保管独立私有目录。策略、解释器、权重、服务命令、对齐确认和允许估计的授权都由宿主核准，拒绝浏览器或模型传来的服务器路径和命令。
- **本仓库**负责核对任务、组装输入、登记摘要、筛选候选、执行和复核产物。模型只接触允许的动作、短状态和计数。后端无需付费语言模型。Pi 使用何种模型由部署方决定。

在仓库根目录使用 [scene_review 环境](../../mcp_services/scene_review/pyproject.toml)。选择器使用 [domain_review 环境](../../mcp_services/domain_review/pyproject.toml)。各算法沿用独立环境。宿主需能导入这两个入口。

```python
from mcp_services.cross_scene.uploads import prepare_upload
from mcp_services.cross_scene.delivery import collect_delivery
from mcp_services.cross_scene.prepare import bundled_policies

# 由宿主生成。用户原话例如“请标出两期影像中的森林变化，并给我前后对比图”。
prepared = prepare_upload(
    question_file=original_utf8_file,
    files={"before": earlier_path, "after": later_path},
    work_root=private_directory,       # 已存在，位于上传区之外
    config=operator_services_json,     # 宿主信任的 mcpServers
    selector_python=domain_review_python,
    checkpoint_root=detector_project_root,
    confirm_alignment=aligned_and_estimate_permitted,
    policy_by_profile=approved_policies,
)
```

1. 仅在 `prepared["status"] == "ready"` 时继续。保管完整的 `prepared`，包括配置绝对路径 `mcp_config` 和 `mcp_sha256`。加载前核对摘要。准备成功只代表生成了配置，实际可用性以运行时的工具发现、权重和输入校验为准。
2. 以本次目录作为 Pi 的独立配置目录，加载其中的 `mcp.json`。向 Pi 传入同一段原话。用同一条 stdio 连接先调用 `route({"task_id": ...})`。Pi 可根据任务说明提出任务，服务端会复核。宿主有初步判断时可给 `prepare_upload` 传 `proposed_task_id`，它不能覆盖用户原意。
3. 仅当 `status=routed` 时继续。`route=scene_c` 执行 `inspect → detect({"backend": ...}) → review → statistics`，只从 `inspect.backends` 里选。统计已配置辅助参数，可传 `{}`。`route=legacy` 执行 `run_legacy({})`，可传 `priority` 为 `balanced`、`precision`、`recall` 或 `speed`。同一请求不重复执行，不切换操作或输入。
4. 保存最终 MCP 回执的 `structuredContent`，关闭连接。建筑任务须为 `outcome=estimate`、`reason=delivered` 且 `public_delivery=true`，其他任务须为 `status=delivered`。由宿主调用下方接口。务必使用本次受信对象，勿采用模型转述或浏览器回传的 JSON。

```python
package = collect_delivery(prepared, final_structured_content)
if package["status"] == "verified":
    for step in package["deliveries"]:
        files_for_this_step = step["files"]      # 各产物的 path、sha256、size_bytes
        state_for_next_request = step["host_state"]  # 仅由宿主保管的监测状态
```

`files` 供宿主按权限选取。通过受控文件接口把获准的产物发给用户，发布前再次核验摘要。`host_state`、路径、服务配置、调用记录和原始日志都留在私有区。更新监测时取最后一步的状态对。完成持久化后，按平台保留策略释放本次临时目录。

非 Python 宿主可通过本地命令行桥接。参数 JSON 对应函数同名参数，文件名均为绝对路径。命令成功退出码为 0，停止为 2，标准输出为一份 JSON。以下文件都由宿主创建和保管。

```sh
python -B -m mcp_services.cross_scene.uploads --host-request "$HOST_REQUEST" > "$PREPARED"
# 宿主检查 ready、运行 Pi 并保存实际回执，关闭本次连接后执行下一条。
python -B -m mcp_services.cross_scene.delivery --prepared "$PREPARED" --receipt "$RECEIPT"
```

### 需要停下时

| 回执 | 网页处理 |
| --- | --- |
| `needs_clarification` | 追问一个明确目标、输出类型或操作。两个独立任务分两次提交。 |
| `needs_input` | 按 `reason_code` 和 `fields` 追问缺失文件、日期、有效区或坐标等。例如 `point_not_resolved` 需请用户重新选点。 |
| `unsupported`、`unavailable` | 告知产品范围或交给部署方核对环境、策略、授权。遇到严格测量或网格冲突，不降级估计。 |
| `needs_review`、`diagnosis`、`failed`、`withheld` 及其他未完成状态 | 不发布。保留私有记录，复核或修正后以新请求重试。未交付不能解释为零变化。 |

## 原网格处理

T01 至 T06 的 `rgb` 产品接受有序的 `before` 和 `after`。支持同大小、同 CRS 和同仿射网格的 8 位三通道 RGB PNG、JPEG 或 GeoTIFF。普通 PNG、JPEG 的像素对齐需由宿主另行确认。若存在未登记的地理参考或掩膜伴随文件、旋转歧义、网格冲突或未确认对齐，先整理数据。此入口没有恢复旧 M3 准入模块，不会自动配准、重投影或缩放。结果按原网格估计。

| 任务 | 单窗口边长 | 默认处理 |
| --- | --- | --- |
| T01 建筑 | 256 或 1024 | 依源域、注册信息和获准模型筛选。1024 仅供 ChangerEx-R18。 |
| T02 道路、T05 森林 | 256 | 分别使用 MCI-Road、ForestChat。 |
| T03 综合地物二值 | 256 或 512 | 原图正好 512×512 时用 512，其他情况默认 256。可显式给 `tile_size`。256 的两候选历史排序条件见[选模说明](README.md#两种调用方式与历史成绩)。 |
| T04 语义地类、T06 耕地范围 | 512 | 分别使用 MambaSCD、BiFA-CLCD。T04 同时保存前后语义层和 16 位转移码。 |

每边至少一个原生窗口。每次最多 256 窗、总像素不超过 4096²。大图按窗口串行执行。右侧和底部不足整窗时向图内取足上下文，回填时只取该窗负责的像素。全图回填后统一做连通区域统计。无支持的部分保留 NoData，覆盖不全时不自动交付。非建筑任务遇到退化预测或不同窗口使用了不同检测器，也会停下复核。子窗口和 `pending-products` 中的文件都不能直接发布。

在 `products` 里声明需要的参数。提问中明确点名的输出也会触发检查。示例为 `products={"metrics": ["area_m2", "vectors", "comparison"], "roi": {"bbox": [20, 15, 180, 210]}}`。

| 产物 | 触发和解释 |
| --- | --- |
| 变化面积 `area_m2` | 从投影网格仿射行列式及单位换算。没有可用尺度时需宿主提供可信的每像素平方米数 `pixel_area_m2`。不把经纬度直接当米。 |
| 指定区域 `roi` | 原图左上为原点，`bbox=[左, 上, 右, 下]`，右、下边界不含。也可提供 `{"geometry": 像素坐标多边形}`。和面积一起请求时同时返回区域内变化面积。 |
| 分区统计 `zones` | 在 `files["zones"]` 传授权的 WGS84 GeoJSON FeatureCollection，每个面有唯一 `properties.name`。需要投影网格。报告列出每区变化和有效覆盖面积。重叠分区独立计量。 |
| 矢量 `vectors` | 有地理参考时给 WGS84 GeoJSON，否则为原图像素坐标 JSON。按八邻域统计至少 6 像素的区域，保留掩膜中的零散像素。 |
| 前后对比 `comparison` | 从大到小按区域编号。`region_id` 默认 1。三幅依次为前期、后期、后期边界。缺少对应区域时不生成虚假对比图。 |

有明确二值候选图和有效区的专业产品也可请求面积、选区、分区和矢量。支持 IR-MAD、Dynamic World 转换、三种洪水或水体产品、两种火烧产品、滑坡、一般 SAR、城市变化、CVA 和开放类别候选。额外的前后对比图只对具有原始双期 RGB 的 T18 开放。

专业产品按最终标签为 1 的有效像素统计。新增洪水用最终筛过的候选，光学水体用新增水体，单期火烧用烧迹候选。统计不改变源掩膜。T14 只统计 96×96 输出窗，ROI 坐标相对于该窗。报告中的 `candidate_only=true` 表示候选范围，不能解释成已确认的灾损。T11 只给出有效区内的分级像素数，不能据此推断建筑栋数。建筑毁损、时序及三维点云不套用二值候选面积公式。

## 建筑模型怎么启用

T01 通过 `building_registration`、`building_backends` 生成专用 Job。宿主应记录原数据来源、同一覆盖范围和时相证据，不可让模型自行填写布尔值。以下仅展示字段。

```python
registration = {
    "source": verified_source,  # levir、whu、s2looking，或新来源 user_upload
    "same_parent": same_coverage_confirmed,
    "temporal_pair": earlier_then_later_confirmed,
    "source_conflict": conflicting_provenance,
    "published_grid_comparable": grid_comparable,
    "allow_cross_domain_estimate": cross_domain_consent,
}
# 将 building_registration=registration 和 building_backends=approved_names 传给 prepare_upload。
```

有来源证据时只保留同域、同原生尺寸的获准后端。普通新图使用 `source="user_upload"`，必须单独授权跨域估计，回执 `same_domain=false`。不得把新图登记成训练集数据。`source_conflict` 必须为假，其余覆盖、时相和网格证据必须为真。已有的建筑网页、专家 Job 和模型列表继续沿用原配置。

新增的候选按部署方白名单开启，不会自动改变现有服务。新建 Job 可用下列五个名字以及 `tinycd`、`tinycd_whu`。在已核准的 `config` 中同时提供 `scene_review` 和对应服务。`building_deployment(config, checkpoint_root, approved)` 也可单独构造服务与后端配置，入口见 [buildings.py](../../mcp_services/cross_scene/buildings.py)。

| 服务名 | 来源、边长 | 权重相对 `checkpoint_root` 的位置 |
| --- | --- | --- |
| `bit` | LEVIR，256 | `algorithms/bit/checkpoints/best_ckpt.pt` |
| `changeformer_levir` | LEVIR，256 | `algorithms/changeformer/checkpoints/best_ckpt.pt` |
| `snunet` | LEVIR C16，256 | `algorithms/snunet/checkpoints/snunet_levir_c16.pth` |
| `ddpm_cd` | LEVIR，256 | `algorithms/ddpm_cd/checkpoints/` 下的 `cd-levir-50-100-400-best_cd_model_gen.pth` 及 `diffusion-model-I190000_E97_gen.pth` |
| `changer_s2looking` | S2Looking，1024 | `RS-Weight/changer_s2looking/changer_r18_s2looking_state_dict.pt` |

用 [building_specs()](../../agent_framework/domain_registry.py) 和[模型登记表](../../configs/registry/models.json) 核对文件与 SHA-256。DDPM-CD 须同时核对扩散模型和检测头，两份文件相邻。若设置 `RS_DIFFUSION_PATH`，须指向同一份扩散权重。ChangerEx 用 16 个子窗检查输入质量，检测仍使用原始 1024 窗口。对于无登记来源的 1024 图像需要显式 `products={"tile_size": 1024}` 才走该规格。DDPM-CD 资源开销较大，按设备能力选择是否启用。

T03 仍保留原来两候选的历史排序条件，不将建筑用 SNUNet 权重混入。T04 使用具备两期语义图和转移码的模型。MCI 道路或建筑掩膜不能补齐这三个产物。T10 继续使用 BBUnet，T11 继续使用 ChangeOS。R064 缺匹配的原版权重，R066 的公开结构和权重不匹配，都不在正式候选里。

[建筑扩展说明](BUILDING_EXPERTS.md)列出 SChanger-small、HybridSiam-CD 和三项参考信息的部署条件。现有模型优先级保持不变。

## 专业输入

`files` 是宿主授权的文件角色到绝对路径的映射。`facts` 只放观测信息。`facts.common` 可提供双期共享属性，分期属性写在对应角色下。日期用 `YYYY-MM-DD`，可从 GeoTIFF 的 `DATE_ACQUIRED`、`ACQUISITION_DATE`、`SENSING_TIME`、`DATE_OBS` 读取，冲突即停止。不得用文件修改时间猜摄像日期。

- 专业栅格要求 GeoTIFF 自带 CRS 和可逆仿射网格。声明同网格不代表完成配准。多时相及点云比较必须由宿主确认对齐。单期烧迹和单点时序无需强行确认双图对齐。
- `before`、`after` 等影像的有效区一般分别传 `before_valid`、`after_valid`，其他时相同理。有效区为同网格单波段 uint8，1 有效、0 无效。只有具备证据时才为相应角色设置 `fully_valid=true`，或明确授权读取已有内部掩膜 `use_dataset_mask=true`。缺少 NoData 不代表无云。多个分文件波段需要联合有效区。
- `bands` 的文件波段号从 1 开始。`band_ids` 为实体波段名。波段顺序只能取自明确的波段描述或可信元数据。`scale`、`offset`、`unit`、轨道和传感器不能靠文件名猜测。分文件输入的 `file_role` 指向 `files` 内相应时相的角色，如 `before_nir`。`file_role` 并非路径。
- 可以省略 `profile` 和 `operation` 让系统从单一意图、文件角色及元数据判断。选择器仍会复核登记的输入契约。一个场景有多种输出时，网页可让用户先确认明确的产品和操作。不要把用户的文件名、标签、样本编号或评测得分作为选模依据。

| 任务与 `profile` | 文件和必要信息 | 结果含义 |
| --- | --- | --- |
| T03、T06、T15 · `spectral` | `before/after` 光学反射率及有效区。同传感器、同单位、2 至 32 个对应波段。填 `date, sensor, unit, modality, band_ids, bands, scale, offset`。 | IR-MAD 光谱变化，不据此认定转为建设用地。 |
| T06 · `crop_probabilities` | `obs_0, obs_0_valid, obs_1, obs_1_valid` 等同地点多期九类概率图。`dataset=GOOGLE/DYNAMICWORLD/V1`、`probability_band_order`、`windows.before/after.start/end`、`source.kind/description` 和 `observations` 的 `id, period, date`。 | 耕地转建设候选。需要真实产品和可比季节，普通双图不能替代。 |
| T07 · `online` | 单点六波段 `series`。操作 `initialize`、`update` 或 `chain`。更新需要宿主保存的 `state` 与 `state_arrays`，连续两步使用 `update_series` 和 `update_as_of`。 | S-CCD 监测状态与异常证据。 |
| T08 · `new_flood` | `before, after, permanent_water, pre_event_water, slope, valid_mask`。两期 Sentinel-1、`event_date`、轨道与辐射标定证据。补充水体参照日期、来源、坡度单位。 | 双期 SAR 功率比的新增淹没候选。 |
| T08 · `sar_triplet` | `pre_event_1, pre_event_2, post_event` 和各自有效区。224×224、同轨 Sentinel-1 GRD，VV/VH 线性功率。填 `product, preprocessing_profile, orbit_direction, relative_orbit, geometry_id`。 | FloodViT 洪水与永久水体。 |
| T08 · `optical_water` | 双期 Sentinel-2 L1C，B02、B03、B04、B08，大气顶反射率及有效区。宽高 64 到 512 且能被 8 整除。 | WorldFloods 光学水体变化。 |
| T09 · `dnbr` | 火前后近红外和短波红外 2，各期 `nir, swir2` 需 `band, band_name, scale, offset`，支持 `file_role`。同一传感器与反射率处理级别，需有效区。 | 双期 dNBR 和阈值候选。 |
| T09 · `hls_burn` | `observation` 及有效区。512×512 HLS 六波段地表反射率，`processing_profile=HLS_BurnScars` 和波段信息。 | Prithvi 单期烧迹分割。 |
| T10 · `landslide` | 双期 256×256 Sentinel-2 L2A 十二波段、`event_date`、`terrain` 的高程、坡度、坡向与 `aspect_encoding`，各自有效区。 | BBUnet 滑坡候选。 |
| T11 · `damage` | 双期 1024×1024 光学 RGB、有效区和 `event_date`。`sensor_type=optical`，`unit=digital_number_0_255`。 | ChangeOS 建筑掩膜与目标投票后的毁损等级图。 |
| T12 · `sar_pair` | 双期单波段 SAR 和有效区。除基础 SAR 字段外还要 `band, scale, offset, frequency_band, geometry_id, calibration`。 | 对数功率变化幅度、方向和候选。 |
| T14 · `urban` | Sentinel-2 双期 13 波段、有效区、`normalization_context.method/scene_id` 和 `window.row_off/col_off/height/width`。提供完整归一化上下文及其中一个 96×96 窗口。 | FC-Siam-diff 城市变化概率与标签。 |
| T15 · `hyperspectral` | 双期光谱数据和有效区。每波段声明 `band_id, wavelength_nm, fwhm_nm, good_band` 和定标参数。注明传感器、`sensor_type, radiometric_harmonization_id, band_policy, normalization`。 | CVA 变化幅度与候选。 |
| T16 · `historical` | 单点历史 `series`、身份和分析截止日。需要满足 COLD 的清晰观测数量和历史跨度。 | 回顾性断点、分段和轨迹。 |
| T17 · `distance` 或 `significance` | 双期同一米制坐标系的 `x,y,z` CSV。`format=xyz_csv`，`coordinate_system` 含 `type, id, unit, vertical_reference`。 | C2C 给出后期到前期的无符号距离。显著性产品只能走 M3C2。 |
| T18 · `open` | 双期 256×256 光学 RGB、原图全有效、地理参考和日期。`automatic` 不带点，`point` 需要原图坐标和所属时相。 | AnyChange + SAM 输出候选掩膜集合，不作语义分类。 |

### 表单字段与策略

- **有效观测**。`facts.common` 可填 `sensor, processing_level, unit, scale, offset` 等确实相同的属性。不同日期请分别填在 `facts.before.date`、`facts.after.date` 等位置。T08 三期 SAR、光学水体、T09 单期、IR-MAD 使用 `band_ids` 和 `bands`。T10 和 T14 的整栈数据可用 `band_order` 或明确的波段描述加统一校准信息。分波段时 `bands` 的每项填 `band, band_name, scale, offset, unit`，T14 的原生分辨率按[模型配置](../../algorithms/fc_siam_diff/checkpoint.json)核对。T15 的 `band_id` 替代 `band_name`。
- **双期 SAR**。T08 新增洪水和 T12 均使用 `sensor, source_id, date, instrument_mode, polarization, orbit_direction, relative_orbit, units, radiometric_calibrated, terrain_corrected`。新增洪水还要 `permanent_water.reference_end_date`、`pre_event_water.reference_date`、`slope.units` 及三者各自的 `source_id`。轨道或极化不一致时补充可比观测。
- **时序**。`facts.identity` 包括 `pixel_id, sensor, processing_level, bands, units, spatial_reference`，另填 `facts.as_of`。CSV 表头必须为 `date,blue,green,red,nir,swir1,swir2,qa`，日期严格递增。反射率为缩放到 10000 的整数，单位 `reflectance_scaled_10000`。QA 使用 cfmask 的 0 晴、1 水、2 阴影、3 雪、4 云、255 填充，传感器位码需先转换。也接受整数 NPZ，键为 `dates, values, qa`，分别为公历序号、N×6 观测值、质量标记。状态必须和本次身份及策略完全一致。`chain` 依次返回初始化和更新两组结果。
- **点云**。C2C 要求 `common_coverage_verified=true`、`registration_error_m` 和大于该误差的距离阈值。M3C2 要求 `registration.aligned, error_m, error_source`。Mac 需已核验的原生 CloudCompare 应用和 M3C2 插件，运行环境需能连接图形服务。`RS_CLOUDCOMPARE_BIN` 指向应用内 `Contents/MacOS` 下的可执行文件。`RS_M3C2_MAC_VERIFICATION` 指向部署方完成原生试运行后生成的记录，包含 `platform`（`Darwin-` 加本机架构）、`native_smoke_passed`、`executable_sha256` 和 `plugin_sha256`。Windows 保留原核验方式。M3C2 是点云算法，与已移除的 M3 配准准入环节无关。
- **耕地概率**。`probability_band_order` 固定为 `water, trees, grass, flooded_vegetation, crops, shrub_and_scrub, built, bare, snow_and_ice`。每期有效观测需要满足[策略文件](../../algorithms/dynamicworld_transition/policies/experimental_v1.json)的数量、时间跨度和质量要求。上线前要用同一地点的真实多期产品做网页验收。

`policy` 与 `policy_by_profile` 二选一，均为部署方私有配置。按照 `profile` 选择时，宿主可先用 `bundled_policies()` 取得仓库已有的研究配置路径，逐项审核后只保留批准的键。它不会自动启用任何配置或模型。切勿把研究阈值解释为业务精度保证。

| 产品 | 如何提供策略 |
| --- | --- |
| `online, historical, dnbr, landslide, urban, hyperspectral, sar_pair, significance, open, damage, crop_probabilities` | `bundled_policies()` 中的相应 JSON 路径。T07 的 `sccd_research_v1.json` 沿用原项目 S-CCD 配置。更新时使用原状态对应的文件和摘要。 |
| `spectral` | 批准的策略对象或其 JSON 绝对路径。复测可用 [IR-MAD 研究参数](../../configs/policies/irmad_research_v1.json)，需由宿主显式绑定。 |
| `optical_water` | 策略对象，含 `calibration_status, water_probability_threshold, cloud_probability_threshold`。 |
| `distance` | 策略对象，含 `calibration_status, distance_threshold_m`。以上三项只支持 `experimental`。 |
| `new_flood` | 由宿主提供[功率比策略](../../algorithms/sar_flood/inference.py) JSON 绝对路径。当前算法只接受 `unvalidated_research`。需要核定比值阈值、水面后向散射上限、坡度、平滑、连通区域及参照时效，不自动采用合成样例阈值。 |
| `sar_triplet, hls_burn` | 无需额外策略文件。 |

服务对应关系见 [profiles.py](../../mcp_services/cross_scene/profiles.py) 和[模型登记表](../../configs/registry/models.json)。专业任务还要满足[逐产品契约](../../configs/registry/selection-contracts.json)。已核验的服务与权重由部署方组包，路径和依赖不会从用户上传的 JSON 中加载。

### IR-MAD 和 AnyChange 的复测配置

两项均沿用研究参数。部署方核准后可单独指定相应条目，放在服务端的 `policy_by_profile`，不要作为用户附件发送。

```python
from pathlib import Path

# 从交付仓库根目录运行。仅保留已核准的条目。
policy_dir = Path("configs/policies").resolve()
approved_policies = {
    "spectral": str(policy_dir / "irmad_research_v1.json"),
    "open": str(policy_dir / "anychange_research_v1.json"),
}
```

IR-MAD 的四项数值与[原验证脚本](../../scripts/prepare_multidomain_fixtures.py)一致。请使用同传感器、同单位、相同波段顺序的光学反射率和真实有效区。核对尺度、偏移、云影和时相差异。算法逐像素判断 `unchanged_tail < 0.01`，不限制变化面积占比。输出为光谱变化候选，不能直接作为某类地物的变化标注。

### T18 大图裁片

已经满足 T18 输入要求时可直接上传。对已配准、同网格的光学 RGB 或 RGBA GeoTIFF，可在上传前用[裁片脚本](../../scripts/prepare_anychange_window.py)读取相同的原生窗口。以下参数为用法示例，请替换成实际文件、日期和位置。

```sh
python scripts/prepare_anychange_window.py \
  --before pre.tif --after post.tif --dates 2023-07-01 2024-07-01 \
  --valid-masks pre_qa.tif post_qa.tif --row-col 384 384 --output t18-window
```

- `--row-col` 按从零开始的左上角行、列取 256×256 像素。也可用 `--center-lonlat 经度 纬度`，使 WGS84 指定点落在窗口的第 `(128, 128)` 号像素。脚本不配准、不缩放，不为普通 PNG 补造坐标。
- 输入须有明确的 uint8 RGB 顺序。有效区为同网格的单波段 uint8，1 有效、0 无效。仅在另有依据确认两期选区完整、无云且有效时，才可用 `--confirm-fully-observed` 代替两张质量图。脚本拒绝缺测、透明、半透明或全黑像素，不自动判断云影。已有采集日期必须与输入日期一致。
- 核对真实日期后，上传输出目录中的 `before.tif`、`after.tif`、`before_valid.tif` 和 `after_valid.tif`，按同名角色绑定。部署端沿用 [AnyChange 研究参数](../../configs/policies/anychange_research_v1.json) 和 SAM ViT-B。自动模式候选为空只表示本次未检出候选。

### T18 两种问法

“自动提取全图开放类别变化候选”使用 `operation="automatic"`，不传 `point`。下面给出自动模式下的附加参数，日期和有效区取自实际观测。把这些键传给 `prepare_upload`，并提供前文的私有工作目录、服务配置、选择器、权重根目录与对齐授权。

```python
open_input = {
    "files": {"before": image_a, "after": image_b,
              "before_valid": valid_a, "after_valid": valid_b},
    "facts": {
        "common": {"sensor_type": "optical", "unit": "digital_number_0_255",
                   "band_order": ["R", "G", "B"]},
        "before": {"date": earlier_iso_date}, "after": {"date": later_iso_date},
    },
    "operation": "automatic",
    "policy": approved_policies["open"],
}
```

“查询后期影像点击位置的开放类别变化候选”使用新请求，操作改为 `point`，并传入 `facts["point"] = {"x": x, "y": y, "temporal": "after", "coordinate_system": "pixel_xy_zero_based"}`。前期用 `before`。点坐标相对于原始 256 图像，原点为左上角。候选为空时不得挪动用户点击位置或擅自改成自动模式。

### 已有专业清单如何迁移

宿主先核准清单及其所有引用文件。传 `files={}`、明确的 `profile` 和操作，以 `approved_manifests={"manifest": pin}`、`approved_assets=[pin, ...]` 指定资源。每个 `pin` 形如 `{"path": 绝对本地路径, "sha256": 小写摘要}`。在线更新还要传 `state` 清单，其数组文件列入资产。连续两步则传 `manifest` 和 `update` 两份清单。已核准清单沿用内部策略，不混传原始文件、`facts` 或单独的 `policy`。

适配器只复制白名单中的资产并重新绑定清单路径。旧目录之外的文件也须逐一授权。裸清单不能授予任何路径权限。手动维护 `request.json` 的部署还要将 `policy_profile`、`arrays_path` 和其他实际引用纳入 `assets`。正式发布只读经过本次回执与 SHA-256 核验的结果。

## 处理方法的交付范围

原清单中需要核对的 21 项有 7 项进入本次原网格流程，包括分块、回填及上表 5 种统计与展示。其余 14 项保持条件受限。

- 网格重投影需要独立授权和空间质量验证。已知网格不一致时本入口直接要求补件。
- 直方图匹配、非局部均值、双边、中值、高斯滤波和反遮罩锐化会改变模型输入，保留为独立处理能力。
- 多模型一致性、像素熵、翻转稳定性依赖合适的模型组合、概率或额外推理。连通区域筛滤、小斑点去除、孔洞填补会修改原始掩膜。保留已有模型的原生处理，不新增全局过滤规则。像素标签评分需要独立真值，仅用于离线评估。

本次不恢复近邻实验选模、批量评分或自动改写结果的实验工作台。区域计数和小斑块提示不会删除原始变化像素。
