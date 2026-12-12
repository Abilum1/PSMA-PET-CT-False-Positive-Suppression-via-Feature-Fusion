# 肿瘤阅片源码 2026-12-13

仅含源码和说明。GPU 推理需另备权重及原 GPU 环境。正式后处理需要已有上游实例掩膜及对应输入。定量使用 quantitative_roi.py。quantitative_roi_v2.py 的 trial 字段仅用于对照。

在解压目录用 Python 3.12 执行以下命令，再在 work 目录运行下文示例。

    python -m pip install -r requirements.txt
    cd work
    python check_latest_smoke.py
    python check_quantitative_roi.py

# 肿瘤阅片正式源码

本包包含 CT/PET 配准检查、三项上游候选生成工具、结节低分补检及肿瘤实例保护。模型筛选阈值、筛选顺序和实例 ID 分配沿用已交付版本。

| 文件 | 用途 |
| --- | --- |
| tumor_reading_core.py | 候选体素化、低分候选筛选、解剖证据提取和实例保护 |
| apply_latest_tumor_reading.py | 肺结节和肺肿瘤的冻结后处理入口 |
| generate_tumor_reading_inputs.py | 热图、MONAI 检测框及 Dataset117 解剖掩膜生成 |
| bamf_registration.py | DICOM 配对、CT 到 PET 网格重采样、配准质量记录及独立命令行入口 |
| run_bamf_pet_native.py | 原 GPU 交付的 BAMF-PETCT 批处理替换文件 |
| cohort_paths.py | 批次输入清单校验、处理状态和退出码 |
| run_bamf_ct_native.py、stage1_thin_inference.py | 原 BAMF-CT 与薄层 CT 的批处理替换入口 |
| run_nnunet.py | 原 CLN 等 nnU-Net v2 分支的批处理替换入口 |
| check_latest_smoke.py | 验证后处理、配准、输出回滚、并发锁、缓存与批次异常 |
| requirements.txt | CPU 后处理依赖 |

正式入口只读取影像、上游掩膜和候选。权重和 GPU 环境可继续使用此前交付的相应文件。

## 安装与检查

使用 Python 3.12。仅运行后处理可在 CPU 上执行。

    python -m pip install -r ../requirements.txt
    python check_latest_smoke.py

运行热图需要 PyTorch。运行 MONAI 或 Dataset117 需要此前交付的 GPU Docker 环境及对应权重；MONAI 运行时沿用环境说明中的 linux_packages 挂载和 PYTHONPATH。

## 应用固定规则

输入 CT 为 HU NIfTI，实例掩膜为 3D 非负整数 NIfTI，背景为 0。Dataset117 解剖类别为 1 气道腔、2 气道壁、3 肺动脉、4 肺静脉。

肺结节入口输入完成上游肺缘与轮廓修正的实例掩膜。标准、增强和热图候选使用物理 LPS 坐标。

    python apply_latest_tumor_reading.py --cohort nodule --ct ct.nii.gz --instances round2_instances.nii.gz --anatomy anatomy.nii.gz --lung lung.nii.gz --standard monai.json --alternate monai_alt.json --heatmap heatmap.json --out latest_nodule.nii.gz

肺肿瘤入口输入应用保护规则之前的 V18 实例掩膜。

    python apply_latest_tumor_reading.py --cohort tumor --ct ct.nii.gz --instances tumor_v18.nii.gz --anatomy anatomy.nii.gz --out latest_tumor.nii.gz

输出包含实例 NIfTI、原格式的审计 JSON 和 `*.complete.json` 完成凭证。可加 `--geometry-report geometry.json` 保存各影像的采样覆盖率和插值方式。无物理重叠、肺区投影后为空、非法实例标签和候选框都会报错。CT 为线性插值，视野外填 -1024 HU，结构掩膜使用最近邻插值。Dataset117 输入允许合法肺周裁剪。对已经转换的 CT、实例和解剖 NIfTI，应由上游清单确保属于同一病例和同一物理空间。网格校验只能发现部分串例错误。

## 错误状态与重试

- 正式入口及批处理出错时返回非零退出码。批处理会继续处理其余有效病例，并在数据目录的 `inference_reports/` 写出本次清单。状态包括成功、命中有效缓存、失败、清单无效、空批次和中断。设置 `TUMOR_READING_DEBUG=1` 可查看调用栈。
- 使用 `BENCHMARK_WAIT=1` 等待上游准备时，默认最多空等 1800 秒。用 `BENCHMARK_WAIT_TIMEOUT` 调整；等待期间收到新病例并处理后，空等计时重新开始。
- 掩膜、审计及可选报告先分别写临时文件。发布时排他锁阻止并发覆盖，处理到的写出异常会恢复先前文件。下游应读取最后写入的完成凭证并核验 SHA-256 后再消费输出，特别是进程被强制终止或机器断电之后。PET/CT 的注册审计也包含配准影像的 SHA-256。
- 已有分折和最终掩膜只有在输入、模型指纹及文件校验和匹配时才会复用。输入和大权重的指纹基于路径、文件大小及修改时间。旧版无凭证的文件会重新生成。修复缺失输入后可运行同一条命令，校验通过的分折结果可继续使用。

## CT 与 PET 对齐

从原始 DICOM 目录运行时，每个目录只放所选的一套序列。程序核对病例标识、序列模态、逐层坐标、方向、间距和配对的 Frame of Reference UID。曾在 Linux GPU 镜像中复现降序 CT 切片被赋予上升 Z 轴的问题。新版用已加载切片的 DICOM 坐标重建 Z 轴方向，必要时独立复读首、中、末三张图像核对像素。切片间距或位置偏离规则网格超限时会中止。

    python bamf_registration.py --ct CT_DICOM --pet PET_DICOM --out ct_on_pet.nii.gz

PET 是固定网格。SimpleITK 重采样所需变换方向为 PET 物理 LPS 坐标到原始 CT 物理 LPS 坐标。PET 强度不经过此命令的重采样。默认在共同 DICOM 坐标的基础上尝试有固定随机种子的平移细化。CT 必须覆盖至少 80% 的采样 PET 网格中心。只有平移不超过 15 mm、覆盖率下降不超过 3 个百分点、同一有效区域的互信息增量至少为 0.001 时才采用新平移。配准报告记录建议位移、互信息、采用的方式与变换方向。上述阈值是工程门限，互信息和视野覆盖率无法验证肺部局部的解剖一致性。

优化器异常会中止。已核对共同 DICOM 坐标且希望直接使用头信息时，可显式加 `--frame-only`。不同 DICOM 坐标系，或仅有两份 NIfTI 时，提供已核实的 SimpleITK 变换文件。

    python bamf_registration.py --ct ct.nii.gz --pet pet.nii.gz --pet-to-ct-transform pet_to_ct.tfm --out ct_on_pet.nii.gz

在此前完整交付的 `work` 目录中覆盖同名源码，即可沿用之前的 GPU 环境、启动脚本和权重。可用原交付的 `运行GPU分支.ps1 -Branch PETCT -DataRoot <数据目录>` 装载离线 OpenCV 依赖。PET/CT 分折目录为 `bamf_pet_folds_verified`，预测目录为 `predictions/BAMF-PETCT-verified`。接入既有融合入口时需明确使用这个预测目录。PET/CT 最终预测以 `*.registration.json` 作为完成凭证，记录输入和权重指纹，以及最终掩膜的 SHA-256。

## 生成候选

以下参数路径为对应运行环境中的文件路径。MONAI 需要先把肺区 CT 放到 数据根/images/病例ID/ct_lung_input.nii.gz。

    python generate_tumor_reading_inputs.py monai --root 数据根 --weights MONAI模型文件 --case 病例ID --out standard
    python generate_tumor_reading_inputs.py monai --root 数据根 --weights MONAI模型文件 --case 病例ID --out alternate --spacing .82 .82 1.0 --flip-lr
    python generate_tumor_reading_inputs.py heatmap --ct ct_lung_input.nii.gz --lung lung.nii.gz --weights 热图模型文件 --out heatmap.json
    python generate_tumor_reading_inputs.py anatomy --ct ct_lung_input.nii.gz --lung lung.nii.gz --model Dataset117模型目录 --out anatomy.nii.gz

DICOM 准备、BAMF-CT、CLN 和既有融合批处理沿用原交付包，可从其输出取得实例掩膜和肺区掩膜。


# SUV 与 HU 定量模块

从同一病灶实例掩膜输出原始 ROI 和优化 ROI 的 HUmean、SUVmean 与 SUVmax。实例编号、检测输出及正式分割掩膜沿用上游结果。定量步骤使用原始 CT 和 PET 强度，输入中无需人工标注。

## 运行

    python -m pip install -r ../requirements.txt
    python check_quantitative_roi.py

仅量化 CT 时，可以输入原始 HU NIfTI 或单套 CT DICOM。

    python quantitative_roi.py --cohort nodule --ct ct_native.nii.gz --instances instances.nii.gz --out quant.json

联合量化时，每个目录放一套原始 DICOM。CT 和 PET 必须属于同一病例且使用已核验的 DICOM 参考坐标系。实例掩膜应由该病例同一物理空间的上游流程生成。

    python quantitative_roi.py --cohort tumor --ct CT_DICOM --pet-dicom PET_DICOM --instances instances.nii.gz --out quant.json

## 计量口径

- 结节使用局部内外强度差约束定量轮廓的外扩，保护相邻实例。在 native PET 网格读取扩展后的 ROI。
- 肿瘤 HU 优先去掉明显低于内部密度的外围体素。若需移除超过 10%，则不采用该策略。此时小候选采用边界约束，大候选采用轻微内缩，中间大小保留原定量轮廓。
- 肿瘤中等效直径小于 6 mm 的候选使用有限 PET 定量外扩。SUVmean 根据 CT ROI 对 native PET 体素的估计覆盖加权，SUVmax 仍读取该 ROI 的单体素最大值。
- PET 使用体重归一化 SUVbw。支持 GML/BW 和通过标签及扫描时间核对的 BQML/START。检查首、中、末片的缩放因子一致性，并独立核对中央 PET 片的 DICOM 像素缩放。当数据缺少可信单位、时间或坐标关系时会报错。
- JSON 中保留 `*_original` 与 `*_optimized`，并记录规则名、参与测量的体素数及 PET 换算因子。PET 定量 ROI 无可用采样点时对应字段为 null。

规则在现有开发集病例上比较后确定。验收软件一致性应在同原始序列、同人工 ROI 上核对，然后评估自动 ROI 造成的额外差异。

参考资料。[QIBA SUV 计算](https://qibawiki.rsna.org/images/8/86/SUV_vendorneutral_pseudocode_20180626_DAC.pdf) · [肺部 FDG PET/CT 定量共识](https://pmc.ncbi.nlm.nih.gov/articles/PMC9364897/)



# SUV 与 HU 二轮定量试验

使用已生成的病灶实例掩膜。在原来的 `*_optimized` 定量值之外输出候选 `hu_mean_trial` 和 `suv_mean_trial`。未达到采用条件的病灶沿用相应的原计算值。

    python -m pip install -r ../requirements.txt
    python check_quantitative_roi.py
    python quantitative_roi_v2.py --cohort nodule --ct ct_native.nii.gz --instances instances.nii.gz --out quant.json

PET 量化需要属于同一病例、共同 DICOM 参考坐标系的原始 CT 和 PET。

    python quantitative_roi_v2.py --cohort tumor --ct CT_DICOM --pet-dicom PET_DICOM --instances instances.nii.gz --out quant.json

结节 HU 候选只用于等效直径小于 8 mm 的实例。它在 1.35 mm 内寻找具备灰度支持且与种子连通的边缘，并避开其他实例。肿瘤 SUVmean 候选只用于小于 6 mm 的实例，以 1:7 混合原始 ROI 和上一版的扩展 ROI 估计。SUVmax、SUVbw 换算和正式实例掩膜沿用上一版。

现有 24 例属于开发集。结节 HU 在全量样本上有改善，留出病例选择策略后收益未稳定复现。肿瘤 SUVmean 的 ±5% 内数量持平。候选字段为对照使用，`*_optimized` 仍提供上一版结果。独立病例验证和同 ROI 的阅片软件验收为后续独立环节。

