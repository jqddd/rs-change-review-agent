# T17：原生M3C2显著几何变化

使用CloudCompare官方2.13.2便携版中的原M3C2插件，Python只负责输入检查、点云通信、参数导出及结果追溯，没有替代M3C2的距离算法。**当前仅部分覆盖T17：输出点级距离、不确定性和显著几何变化，不提供语义类别、对象类别或可靠体积。**

官方方法说明：[M3C2 plugin](https://www.cloudcompare.org/doc/wiki/index.php/M3C2_(plugin))；[官方命令行](https://www.cloudcompare.org/doc/wiki/index.php/Command_line_mode)；[固定版本源码](https://github.com/CloudCompare/CloudCompare/tree/v2.13.2/plugins/core/Standard/qM3C2)。来源与字段审计见 `UPSTREAM.json`。

## 原生环境

官方便携包 `CloudCompare_v2.13.2_bin_x64.7z`，75,979,509字节，发布页MD5 `55F90E46BD9565907E50B49A2F5F9490`，本地SHA256 `b5c534443eb58a80b54cef23c525d1c92534400e76fe068bb45ad13cb0a1ff29`。包内部目录沿用 `CloudCompare_v2.13.2.preview_bin_x64` 名称，文件与官网稳定版发布MD5一致。

完整官方程序和license.txt保留在 `work/t17-implementation/CloudCompare`，不安装到系统目录。`runtime_package.json`记录相对程序路径、EXE和插件hash；`runtime_verified.json`记录实际原生运行验证。服务只接受hash与已验证二进制一致的程序。`RS_CLOUDCOMPARE_BIN`可指定同一程序的绝对路径，其旁必须有原插件；环境缺失或hash不符直接报错，不产生伪结果。

独立Python3.11/MCP1.30.0/NumPy1.26.4/Pillow10.0.1环境在 `mcp_services/m3c2`，仅桥接依赖。CPU计算，不需要GPU或神经网络权重。Windows包只有qwindows平台插件，使用 `QT_QPA_PLATFORM=windows`、`-SILENT`、`CREATE_NO_WINDOW` 执行CLI，不打开交互模型窗口。

迁移时从[官方发布页](https://www.cloudcompare.org/release/)取得相同便携包，放到 `work/t17-implementation/CloudCompare_v2.13.2_bin_x64.7z`。在已有受信7-Zip CLI的情况下运行：

```powershell
.\mcp_services\m3c2\.venv\Scripts\python.exe -B .\algorithms\m3c2\prepare_runtime.py
```

准备脚本先核官方MD5，检查解压路径，再解压到本项目work，保留原许可，并真实执行构造点云的M3C2验证。没有系统安装或自动接受许可。运行时不会联网取得程序。

## 输入契约

工具 `rs_m3c2_detect_geometric_changes(analysis_manifest,output_dir)`，能力资源 `rs://capabilities/m3c2`。顶层路径必须绝对；清单内文件可相对清单目录。样例为 `RS-Dataset/mcp-smoke/t17/analysis_manifest.json`。

- schema_version=`0.1`，task=`pointcloud_m3c2`。
- before/after分别有ISO日期、path、format=`xyz_csv`。CSV必须是精确 `x,y,z` 表头和三列坐标，20至200,000个有限点；不接受NaN坐标、重复点或额外隐含属性，PLY/LAS等应先明确转换为该协议。
- 两期相同的coordinate_system：type为projected或local_cartesian，id为显式参考系标识，unit=`metre`，vertical_reference为显式高程参考。单位、参考系和已经配准是声明的前提，包装器不独立核验实际配准或执行坐标变换。
- registration包含aligned=`true`、显式error_m与error_source。误差用于原生LOD计算；不能把未知配准误差静默填0。
- policy_path为有名称的experimental策略，method=`native_cloudcompare_m3c2`；明确法向直径normal_diameter_m、投影圆柱直径projection_diameter_m、双向搜索半长search_half_length_m、min_points（至少5）与线程预算。
- normal_mode支持vertical_positive_z和estimated_preferred_positive_z。后者以第一期点云估计法向，偏向+Z定向；前者为固定+Z，**仅代表垂直分量，不是任意方向的完整位移矢量**。默认垂直方式下normal_diameter参数被记录，但原插件不执行局部法向估计。

包装器先减去第一期坐标均值向下取整得到的固定origin，再向原程序传局部XYZ，限制两期局部坐标绝对值≤10km以控制原生单精度坐标误差。原M3C2在第一期全部点上计算，不抽样、不把结果投影到第二期；解析器验证点数、行序及局部坐标，输出CSV恢复**原第一期双精度XYZ和原点行索引**。

## 输出及无效处理

`point_changes.csv` 字段：

```text
point_index,x,y,z,m3c2_distance_m,lod95_m,native_significant_change,valid,change_label,npoints_before,npoints_after
```

distance正值表示第二期减第一期在定向法向上的正向差异。lod95_m直接保留原插件的distance uncertainty，不是分类概率或语义置信度。原插件significant change为0/1；在无对应点时距离是NaN，原显著性字段也可能留0。因此包装器用有限距离/LOD和两期邻域支持共同确定valid：**change_label=0非显著、1显著几何变化、255无效/支持不足**。无效点不能当作稳定点或变化点，CSV保留NaN原字段。

另保留原生ASCII、实际参数INI、原生日志和公共result.json。所有路径绝对，每次唯一run目录。坐标参考、原点平移、原生浮点容差、策略、配准误差来源、原程序hash及输入hash均记录。

## 验证范围

21项输入/解析契约检查已通过。官方原生验证包括默认垂直方式重复两次、估计法向方式一次；默认重复距离（含NaN）、标签及输入hash一致。构造平面局部上移0.3m、下移0.2m、缺失对应块，已检查距离符号/数值、显著性和无效区域。

默认样例1681参考点，1630有效、51无效、194显著；估计法向样例210显著。上述为合成计算证据，没有真实点云事件GT，不说明真实场景精度、类别或精确体积。SiameseKPConv语义增强路线仍待任务权重/训练和新环境验证。

原生证据见 `reports/mcp-t15-t18-20261129/t17`，真实MCP协议由公共客户端另外记录。
