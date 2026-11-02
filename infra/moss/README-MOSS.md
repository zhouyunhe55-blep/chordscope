# ChordScope：MOSS-Music 推理环境

本目录是和弦分析项目的模型服务基础。业务 API 和前端将在下一阶段独立建设；当前提供单 GPU 推理服务、调用脚本、版本清单和冒烟测试材料。

## 目录与环境

- 根目录：`/root/autodl-tmp/chordscope`
- 上游源码：`MOSS-Music/`，保留原样，使用固定提交。
- 权重：`models/MOSS-Music-8B-Instruct/`，只安装 Instruct。
- Conda：`moss-music`（Python 3.12）。
- 日志：`logs/`；版本、校验、测试结果：`reports/`。
- 样本：`samples/`，合成测试与上游样本的短片段。
- 下载镜像：GitHub 使用 ghfast.top；HF 使用 hf-mirror.com。

详细版本以 `reports/runtime.json`、`reports/model-manifest.json` 和 `reports/requirements.freeze.txt` 为准。SGLang 采用上游仓库自带的兼容实现；安装其基础服务依赖，不安装与本项目无关的扩散模型 extra。Gradio 固定为 6.9.0，以兼容 Transformers 4.57.1 所需的 Hugging Face Hub 0.x。TorchCodec 遵循这份 SGLang 的 0.8.0 约束。

## 首次安装

将本目录中的 `scripts/` 放到服务器的项目根目录后执行：

```bash
mkdir -p /root/autodl-tmp/chordscope/{models,logs,reports,samples,cache}
cd /root/autodl-tmp/chordscope
git clone https://ghfast.top/https://github.com/OpenMOSS/MOSS-Music.git
git -C MOSS-Music checkout ad107c7ddaa06de168a0dfbc18d3e1e6a40c0e5e
bash scripts/setup-moss.sh
source scripts/runtime-env.sh
# 已安装 aria2 时可加 --aria2；不加则使用 Hugging Face 客户端。
python scripts/download-model.py --aria2
```

## 启动与停止

```bash
cd /root/autodl-tmp/chordscope
bash scripts/service-control.sh start
bash scripts/service-control.sh status
tail -f logs/moss-service.log
# 使用完毕后释放 GPU：
bash scripts/service-control.sh stop
```

服务监听 `127.0.0.1:30000`，通过 `/generate` 和 `/v1/chat/completions` 调用。启动参数为 BF16、上下文 4096、单请求并发、80% 静态显存预算、KV 缓存上限 8192 token。关闭 Radix 前缀缓存，避免在初始音频实验中混入跨请求缓存状态。初始禁用 CUDA Graph，使用 Triton attention，后续根据真实音频时长与显存实测调整。这里的配置不是长音频或准确率承诺。

本地开发时，另开一个终端建立 SSH 隧道：

```bash
ssh -p 19222 -N -L 30000:127.0.0.1:30000 root@connect.nmb1.seetacloud.com
```

此时本地后端可访问 `http://127.0.0.1:30000`。音频路径必须存在于推理服务器；本地音频文件路径不能直接作为远程服务输入。

## 分析音频

```bash
cd /root/autodl-tmp/chordscope
source scripts/runtime-env.sh
python scripts/infer-chords.py samples/synthetic-C-Am-F-G.wav \
  --output reports/synthetic-chords.json
```

脚本默认请求模型原生的 `[秒数s] 和弦名` 文本，再转换为结构化区间；保留完整原始响应和 `parse_status`。相邻起点推导区间结束时间，最后一段延伸到音频末尾，并在 `end_source` 和 warnings 中说明这不是模型显式预测的结束时间。首个起点前的区域标为 X，所有预测均标记需要复核。仅规范化常见和弦；无法规范化的标签保留 raw_label 并标 X。

`--format json` 保留直接请求 JSON 的实验入口。首轮测试发现模型经常省略 label，相关失败结果保存在 `reports/*-chords.json`，不会作为成功返回。目前分词器不支持 XGrammar，无法使用服务端 JSON 语法强制约束。解析器测试覆盖字段缺失、时间越界、非单调、未知前缀和不支持的标签。

结构解析成功不代表识别正确。合成 C–Am–F–G 和真实录音仅用于部署冒烟检查；识别质量仍需摇滚与爵士的标注音频分别验证，数据路线见[当前数据集选型](../../摇滚与爵士数据集选型及实验方案.md)。

## 复现与检查

```bash
bash scripts/setup-moss.sh
source scripts/runtime-env.sh
python scripts/verify-model.py
python scripts/check-runtime.py
python -m unittest discover -s tests -v
python -m pip check
```

按上游指南安装 CuDNN 9.16.0.29；它与 torch 2.9.1 的包元数据固定版本不同，因此 `pip check` 可能报告该项冲突。保留安装前后检查结果，必须结合 GPU 计算及实际推理验证，不能声称依赖检查全部通过。

部署时未保存 SSH 密码。`logs/`、`models/`、缓存和用户音频不应提交 Git。上游测试歌曲仅用于本机验证，不作为可自由再分发的作品集音频。

参考：[官方仓库](https://github.com/OpenMOSS/MOSS-Music)、[官方 SGLang 指南](https://github.com/OpenMOSS/MOSS-Music/blob/main/moss_music_usage_guide.md)。
