PSMA PET/CT 病灶候选误报抑制

环境
Python 3.12.10，CUDA 版 PyTorch 2.5.1+cu124。实验使用 RTX 3050 Laptop GPU。其余运行依赖见 requirements.txt。请使用安装好 CUDA 版 PyTorch 的解释器，或在 Python 3.12 环境执行下面两条命令。

python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt

复现
从解压目录运行。manifest.csv 指向本机已对齐的 TCIA PET、CT 和参考标签。数据迁移后更新其中的绝对路径。run_existing 是实测结果，推荐用空目录 reproduce 重新运行。

python -I -u code/train_generator.py --out reproduce
python -I -u code/run_filter.py --out reproduce
python -I -u code/analyze_filter.py --out reproduce

train_generator.py 根据每折训练患者构建独立切片缓存，从随机初始化拟合候选生成器。
run_filter.py 使用外折隔离的校准患者产生候选，做患者分组交叉验证和阈值选择，随后评估外折测试患者。
analyze_filter.py 从存盘 NIfTI 独立复算配对指标、生成分层汇总和曲线。若重算现有结果，将命令中的输出目录改为 run_existing。
本实验的 run_existing 未打包中间图像缓存。压缩包包含生成各折候选所需的代码、权重和患者划分，还包含校准候选特征及测试掩码。
可用 python -I -u code/plot_examples.py --out reproduce 生成病例对照图。
