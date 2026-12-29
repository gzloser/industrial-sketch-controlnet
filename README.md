# 工业零件线稿的可控生成与结构保真度

以 Stable Diffusion 1.5 纯文本生成为基线，比较加入 ControlNet-Canny 后的结构变化。项目复现预训练推理，未重新训练。论文 [Zhang 等，ICCV 2023](https://arxiv.org/abs/2302.05543)。

## 数据与结果

data/Industrial_Sketch_Dataset 含 12 张程序绘制的 512×512 工业线稿、12 张 Canny 条件图、提示词与编号。简单、中等、复杂各 4 张，全部用于测试。生成脚本 data/make_dataset.py 适用于 Windows，在副本中运行会重建数据。src/Generated/512_s12 内为本地模型生成的 24 张配对输出。results/metrics.csv 保留逐图指标和原始耗时。

|方法|平均 Edge IoU@4|平均 F1@4|
|---|---:|---:|
|SD 1.5|0.2481|0.3846|
|SD 1.5 + ControlNet，强度 1.0|0.7757|0.9310|

IoU@4 对生成边缘与参考边缘分别用 9×9 方形核膨胀，再算交并比。该指标不能代替孔位公差或装配检查。

## 复核核心实验

使用 Python 3.12，在项目根目录执行。分析不需要模型权重。

    python -m pip install -r requirements.txt
    python -B verify.py

脚本逐行对照 results/metrics.csv 的 24 组记录，检查编号、模型及边缘指标。结果写入 src/Comparison/512_s12。未附机器日志，复算表中的运行耗时可为空。

## 可选的本地生成

Windows CPU 环境另需 torch、diffusers、transformers、accelerate、safetensors。使用自备的合法 Diffusers 格式权重，默认从项目根目录的 models/stable-diffusion-v1-5 和 models/controlnet-canny 加载完整模型。也可用环境变量 SD_DIR 和 CN_DIR 分别指定目录。分辨率 512，步数 12，引导系数 7.5，Canny 阈值 50 和 150。输出使用新目录，避免覆盖存档。

    python -m pip install -r requirements-inference.txt
    python src/run_stage3.py --model A --seed 42 --output-dir Generated/repeat
    python src/run_stage3.py --model B --seed 42 --control-scale 1.0 --output-dir Generated/repeat
    python src/analyze_stage3.py --generated-dir Generated/repeat --skip-figures

本仓库仅提供主实验，不含模型权重、课程报告、第三方论文文件或个人评分原表。
