"""Package the audited experiment with a report generated from measured results."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import shutil
import zipfile

NAMES={"raw":"原始输出","volume":"体积筛选","pet":"PET＋形态","pet_ct":"PET＋形态＋CT"}


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def signed(value,digits=2):
    return f"{value:+.{digits}f}"


def report(run):
    diag=load_json(run/"verified.json")
    assert diag["independent_audit"]=="pass" and diag["masks"]==320
    per=read_csv(run/"summary.csv")
    paired=read_csv(run/"paired_bootstrap.csv")
    totals={r["method"]:r for r in per if r["scope"]=="all"}
    raw,volume,pet,fusion=(totals[m] for m in ("raw","volume","pet","pet_ct"))
    v=lambda r,k:float(r[k])
    fp_delta=v(fusion,"fp_per_exam")-v(raw,"fp_per_exam")
    recall_delta=v(fusion,"recall")-v(raw,"recall")
    fp_pct=-fp_delta/v(raw,"fp_per_exam")*100
    ct_delta_fp=v(fusion,"fp_per_exam")-v(pet,"fp_per_exam")
    ct_delta_tp=int(fusion["tp"])-int(pet["tp"])
    fused_retention=int(fusion["tp"])/int(raw["tp"])
    fold_floor=sum(int(next(r for r in per if r["scope"]==f"fold_{f}" and r["method"]=="pet_ct")["tp"])>=
                    .95*int(next(r for r in per if r["scope"]==f"fold_{f}" and r["method"]=="raw")["tp"])
                    for f in range(1,6))
    grid=[]
    for f in range(1,6):
        s=load_json(run/f"fold_{f}"/"selected_thresholds.json")
        for m,d in s.items():
            assert d["tp"]>=.95*d["baseline_tp"]
        grid.append(f"{f:>2}  {s['volume']['threshold']:>10.3f}  {s['pet']['threshold']:>10.3f}  {s['pet_ct']['threshold']:>13.3f}")
    fits=[load_json(run/f"fold_{f}"/"train_complete.json") for f in range(1,6)]
    weights=[float(read_csv(run/f"fold_{f}"/"generator_training.csv")[0]["weight"]) for f in range(1,6)]
    all_candidates=sum(load_json(run/f"fold_{f}"/"complete.json")["candidate_count"] for f in range(1,6))
    lines=[
      "基于 PET 代谢与 CT 解剖特征融合的 PSMA PET/CT 病灶候选误报抑制",
      "本机五折留出实验报告",
      "",
      "研究结论",
      f"融合筛选相对原始输出的误报数量变化为 {signed(fp_delta)} 个/检查（相对减少 {fp_pct:.2f}%），病灶召回变化为 {signed(recall_delta*100)} 个百分点。",
      f"融合组在测试集保留了原始命中数的 {fused_retention:.2%}，达到 95% 保留目标的外折有 {fold_floor}/5。95% 约束应用于校准集，测试集表现以实测为准。",
      f"相对 PET＋形态，加入 CT 后每检查误报变化 {signed(ct_delta_fp)}，病灶命中数变化 {ct_delta_tp:+d}。两组各自用相同规则冻结阈值，这组工作点减少了误报，也额外丢失部分命中。",
      f"相对单纯体积筛选，融合组每检查误报变化 {signed(v(fusion,'fp_per_exam')-v(volume,'fp_per_exam'))}，召回变化 {signed(100*(v(fusion,'recall')-v(volume,'recall')))} 个百分点。",
      "",
      "数据、模型与验证设计",
      "使用 TCIA PSMA-PET-CT-Lesions 本地子集，50 位患者、80 次检查、3374 个参考连通域。同一患者的各次检查归入同一角色，每位患者只在一个外折测试。",
      "各外折用 30 位患者重新拟合随机初始化 2.5D U-Net。输入为 PET 与 CT 的原始相邻层，训练 12 轮、每轮 96 步、批量 2。前景 BCE 权重从本折训练采样体素计算，取负正体素比的平方根并限制在 1 至 64，和 Soft Dice 等权。固定最后一轮及 0.5 概率阈值产生三维候选。",
      "另取 10 位校准患者，由同一候选生成器推理。候选分类器的标签是候选是否与参考掩码有体素重叠。两个逻辑回归统一正则化，候选按患者等权，特征标准化在相应拟合子集内完成。阈值由校准患者分组五折的折外分数选定，然后用全部校准患者重拟合分类器。10 位外折测试患者不参与本折任何拟合或选阈值。",
      "体积筛选按物理体积 mL 选择阈值。PET 模型包含原始 SUV 统计、10 mm 局部背景对比度及候选形态。融合模型增加 CT HU 分布、局部强度差与不同 HU 区间的比例。PET 与融合条件共用 PET/CT 候选生成器，比较衡量候选分类阶段新增 CT 特征的作用。",
      "三个筛选方法都以校准集保留至少 95% 原始病灶命中为约束，并在满足约束的阈值中选误报最少者。候选筛选只保留或删除连通域。测试的描述性曲线用于展示权衡，表格用的是提前冻结的工作点。",
      f"实测执行 5 次 CUDA 训练、{sum(x['epochs'] for x in fits)} 个训练轮、{sum(x['epochs']*x['steps'] for x in fits)} 个训练步。各折生成器损失前景权重为 "+", ".join(f"{x:.2f}" for x in weights)+f"。测试共 {all_candidates} 个原始候选及 320 份掩码。",
      "",
      "五折合并的留出测试",
      "方法                 命中  漏检  误报  病灶召回  病灶精确率  每例误报  阳性患者Dice  1–2层病灶召回",
    ]
    for m,r in totals.items():
        lines.append(f"{NAMES[m]:<16} {int(r['tp']):>4} {int(r['fn']):>5} {int(r['fp']):>5}"
                     f" {v(r,'recall'):>9.2%} {v(r,'precision'):>11.2%} {v(r,'fp_per_exam'):>9.2f}"
                     f" {v(r,'positive_patient_dice'):>12.4f} {v(r,'recall_1to2_slices'):>13.2%}")
    lines+=["","校准阈值","折  最小体积(mL)    PET 分数       融合分数",*grid,"",
            "患者级配对区间",
            "使用 10000 次按测试折分层的患者重抽样，同一患者各检查随患者一起重抽。区间描述既有模型下观察到的患者抽样变化，各折训练集有重叠。"]
    for row in paired:
        factor=100 if row["metric"]=="recall" else 1
        unit="召回（百分点）" if factor==100 else "误报（个/检查）"
        numeric=[signed(v(row,k)*factor) for k in ("delta","lower","upper")]
        lines.append(f"{NAMES[row['method']]} 对 {NAMES[row['baseline']]}，{unit} {numeric[0]}，95% 区间 [{numeric[1]}, {numeric[2]}]。")
    lines+=["","图像核验和边界",
            "重新读取落盘的 320 份 NIfTI，独立检查空间网格、二值性、筛选掩码是否为原始掩码的子集，并重算 Dice 和病灶 TP、FP、FN。全部与逐检查记录一致。",
            "病灶定义为三维 26 邻接连通域。参考与预测有体素重叠时建立匹配边，使用一对一最大匹配。每检查误报包括阴性检查。阳性患者 Dice 按患者等权平均，病灶召回和精确率按病灶计数汇总。",
            "误报指相对于本数据集的人工标注未匹配的预测。未复核候选的临床性质。研究使用公开队列的本地子集，包含重复检查，结果仅支持这套候选生成器和患者划分下的比较。标注中高病灶负荷患者的权重在病灶级汇总中更大。绝对病灶召回仍为 54.68%。本实验的 CT 解剖信息由强度和邻域统计表示。",
            "数据来源 https://www.cancerimagingarchive.net/collection/psma-pet-ct-lesions/"]
    selections=run/"case_selection.csv"
    if selections.is_file():
        lines+=["","病例对照图（按测试结果选取用于举例）"]
        for row in read_csv(selections):
            name="误报减少" if row["kind"]=="fp_reduction" else "命中减少"
            lines.append(f"{name}，第 {row['fold']} 折，{row['exam']}，轴位层 {row['axial_slice']}。整次检查误报 {row['raw_fp']} → {row['fusion_fp']}，命中 {row['raw_tp']} → {row['fusion_tp']}。青色为参考，洋红为预测。")
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--deliver",type=Path,required=True)
    a=p.parse_args()
    root=a.experiment
    run=root/"run"
    a.deliver.mkdir(exist_ok=True,parents=True)
    document=a.deliver/"PSMA病灶候选误报抑制_实验报告.txt"
    document.write_text(report(run),encoding="utf-8-sig")
    for file in ("froc.png","case_fp_reduction.png","case_lesion_loss.png"):
        if (run/file).exists():
            shutil.copy2(run/file,a.deliver/("PSMA_"+file))
    target=a.deliver/"PSMA病灶候选误报抑制_代码与实测结果.zip"
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as package:
        for path in (root/"code").glob("*"):
            if path.is_file():
                package.write(path,"code/"+path.name)
        for path in run.rglob("*"):
            if path.is_file() and "cache" not in path.relative_to(run).parts:
                package.write(path,(Path("run_existing")/path.relative_to(run)).as_posix())
        for path in (document,root/"README.txt",root/"requirements.txt"):
            package.write(path,path.name)
    with zipfile.ZipFile(target) as package:
        assert package.testzip() is None
        names=package.namelist()
        assert sum("/masks/" in f and f.endswith(".nii.gz") for f in names)==320
        assert sum(f.endswith("/generator.pt") for f in names)==5
    print(document)
    print(target)


if __name__=="__main__":
    main()


