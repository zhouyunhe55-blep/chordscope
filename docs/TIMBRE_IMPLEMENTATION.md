# 第二阶段音色适应与 SheetSage2 对照使用说明

本阶段已接入固定版本 SheetSage2 的离线和弦推理，并实现 ChordFormer 编码器末层训练与音色条件模块。两条路径都可以实际运行，默认网页仍使用原五折 ChordFormer。以下说明当前实现，不代表已经解决失真或现场录音问题。

## 1 SheetSage2 环境与固定来源

模型代码与适配权重固定到 `b83c3d79a6d98bcffaf8f9ed112c90aa887887bc`，基础 MERT 模型固定到其配置要求的 `d8ba1c745e733b3908ce6ad16ebeb17ac7600a42`。下载工具校验公开的 LFS SHA-256，并记录所有下载文件的本地 SHA-256；推理前再检查文件未被改动。基础代码还经过上游加载器自身的哈希检查。

公开权重约 2.76 GB，保存在 `cache/sheetsage2/`，不提交 Git。模型卡标注 CC BY-NC 4.0；本阶段为本地研究比较，未部署为对外商业服务。自有适配器不修改上游代码，也不执行渲染器或安装外部音源。

当前验证的是 Python 3.12、PyTorch 2.6.0+cu124 的本地兼容环境，使用 `.envs/sheetsage2` 继承现有 CUDA 库，独立安装 Transformers 4.45.2、NumPy 1.26.4、SciPy 1.13.1 等依赖。它不同于上游推荐的 Python 3.10/3.11、PyTorch 2.8.0，不能称为严格复现论文。原网页 `.venv` 未因此升级或降级。

```powershell
cd G:\project\music\aimusic
.\scripts\setup_sheetsage2.ps1
# 需要代理时使用 -Proxy 参数
.\.envs\sheetsage2\Scripts\python.exe -m training.sheetsage2 `
  --audio C:\path\to\recording.wav `
  --output runs/robustness/sheetsage2-result.json
```

推理使用 30 秒窗口、零设定重叠、BF16 和 `timestamp/key/chord_full` 任务提示，不是官方完整任务与 300 秒窗口配置。长音频由上游窗口拼接逻辑处理，末尾窗口可能实际重叠；本地输出保留配置和版本，不能将这些结果直接引用为上游论文成绩。

音频用 SoundFile 读取后以数组传入，避免依赖上游文件解码路径要求的共享 FFmpeg 6.1。输入必须是 SoundFile 支持的格式；不支持时先转成 WAV。没有预测的时间区间填充 `X`，无法解析的标签保留原文并标为 `X`，不会猜测为无和弦。评测会把已知参考区间上的未知预测算错，而非删除后提高分数。

## 2 编码器音色适应

新增 `training/robustness/tone.py`、`tone_cache.py`、`tone_train.py` 和 `tone_predict.py`。前三个原生 Conformer 层冻结，保存其输出；末层接收音色条件调制后的输入。使用原生 CQT 的粗频带均值、标准差等 16 个统计量，经 32 维小网络生成有界的缩放和偏移。调制初始为零，未训练时与原生模型一致。

这些统计量可能携带音区和演奏内容，当前只称为音色代理，不是严格解耦的音色向量。该实现借鉴音色条件思路，不是 Ti-hFT 官方模型复现。

| 组别 | 可训练参数 | 用途 |
| --- | ---: | --- |
| C0 | 0 | 原生末层与输出层重建对照 |
| C1 | 1,548,644 | 仅训练末层和输出层 |
| C2 | 1,567,140 | 训练音色条件、末层和输出层 |
| C3 | 18,496 | 原生层冻结，仅训练音色条件 |

训练包含干净与增强音频的结构监督、干净教师 KL 约束，以及可信区域的一致性损失。每次抽取 192 帧主体和两侧至多各 64 帧上下文，推理使用固定的有界原生窗口。验证损失选择参数，包含未更新的初始状态作为候选；测试集不用于选择轮次。

```powershell
.\.venv\python.exe scripts/verify_tone_native.py
.\.venv\python.exe -m training.robustness.tone_cache `
  --manifest runs/robustness/expanded-data/manifest.jsonl `
  --output runs/robustness/tone-cache
foreach ($method in @('C1','C2','C3')) {
  .\.venv\python.exe -m training.robustness.tone_train `
    --manifest runs/robustness/tone-cache/manifest.jsonl `
    --output runs/robustness/tone-models --method $method --epochs 6 --steps 30
}
.\.venv\python.exe -m evaluation.robustness.tone_run `
  --manifest runs/robustness/tone-cache/manifest.jsonl `
  --models runs/robustness/tone-models --output runs/robustness/tone-report.json
```

前缀缓存限定训练片段不超过 1200 帧，约 27.8 秒。长曲推理按 1200 帧主体、两侧各 100 帧上下文提取前缀并运行末层，不把任意长曲直接送入训练缓存。

```powershell
.\.venv\python.exe -m training.robustness.tone_predict `
  --audio C:\path\to\recording.wav `
  --checkpoint runs/robustness/tone-models/C2.pt `
  --output runs/robustness/tone-result.json
```

## 3 相同输入上的独立对照

继续使用上一阶段固定的 30 段 GuitarSet 衍生数据和分组划分。测试包含四段 24 秒录音、四个声音条件，共 16 个文件；同一参考时间网格和指标用于所有系统，不搜索对齐偏移。比较包含未修改的产品五折引擎，不仅比较较小的单折基线。

```powershell
.\.venv\python.exe -m evaluation.robustness.product_baseline `
  --manifest runs/robustness/expanded-data/manifest.jsonl `
  --output runs/robustness/fivefold-report.json
.\.envs\sheetsage2\Scripts\python.exe -m evaluation.robustness.sheetsage_run `
  --manifest runs/robustness/expanded-data/manifest.jsonl `
  --output runs/robustness/sheetsage2-report.json
```

其中完整结构匹配仍使用项目的六分量表示；无法表示的标签不算正确，也不把不同的未知结构当作同一个和弦。另报告 mir_eval 的根音、大小三和弦、七和弦、转位等指标及有效时长。每种指标词表不同，不能混称为完整和弦准确率。

这些曲目已经用于开发诊断，且只有两个测试曲目组、模拟失真和模拟环境；performed 标注不是本项目新做的独立人工真值，预训练重叠未知。结果可用于选择下一步实验，不能证明真实电吉他或现场性能。推理耗时包含的初始化范围也不同，不直接据此作速度排名。
