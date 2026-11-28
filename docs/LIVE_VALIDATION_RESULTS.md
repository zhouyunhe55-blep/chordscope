# 真实现场验证：三首知名翻唱歌曲

日期：2026-11-28。

后续已完成更大规模训练与四场演出的扩展对照，见 [2026-11-29 扩展实验结果](LARGER_TIMBRE_RESULTS.md)。本页保留首轮协议和成绩。

**完成了三首真实现场片段、四种模型配置的本地实测，但尚未完成“无错音现场 + 人工逐秒真值”的准确率验证。下列百分比只能叫弱参考一致率，不能称为真实准确率，也不能作为鲁棒改进成功的证据。**

## 样本和曲谱

选用 Grateful Dead 于 1977-05-08 在 Cornell University / Barton Hall 演出的观众录音。录音者 Jeff Stevenson，页面标注 Handheld Shure 57's、距舞台约 10 feet、DFC。它是实际演出的观众录音，包含真实录音环境；不是给干净音频人工添加混响的样本。

- [现场录音及分轨下载来源](https://archive.org/details/gd1977-05-08.shure57.stevenson.29303.flac16)
- [JDarks 人工曲谱目录](https://jdarks.com/grateful-dead)

| 歌曲 | 常见原唱/创作者 | 本次演奏者 | 参考谱调性 | 源音轨 | 测试范围 |
| --- | --- | --- | --- | --- | --- |
| Mama Tried | Merle Haggard | Grateful Dead | D | d01t10 | 00:00–02:00 |
| El Paso | Marty Robbins | Grateful Dead | D | d01t04 | 00:00–02:00 |
| Not Fade Away | Buddy Holly / The Crickets | Grateful Dead | E | d03t02 | 00:00–02:00 |

曲谱作者的公开 PDF：

- [Mama Tried](https://img1.wsimg.com/blobby/go/d1ef9b66-7764-42bb-89ef-b2ce80022f37/downloads/MamaTried.pdf)
- [El Paso](https://img1.wsimg.com/blobby/go/d1ef9b66-7764-42bb-89ef-b2ce80022f37/downloads/ElPaso.pdf)
- [Not Fade Away](https://img1.wsimg.com/blobby/go/d1ef9b66-7764-42bb-89ef-b2ce80022f37/downloads/NotFadeAway.pdf)

已查看 PDF 页面，核对乐队版本的和弦词表。曲谱并非专门针对 1977-05-08 这场演出的逐秒转录。例如 El Paso 的其他通用谱会写 Em，而此处乐队改编谱写 G；不能直接套用原唱谱。Mama Tried 的乐队谱还包括副歌的 C、Bm 和 D7，不能只用 D/G/A 三个和弦概括。Not Fade Away 的源音轨与前一首 St Stephen 连奏，开头不是独立录音室版的标准起点。

三段各 120 秒，共 **360 秒**；只评估这些片段，没有把结果说成整首歌或整场演出的成绩。源 MP3 均与 Internet Archive 元数据中的 MD5 匹配，另保存音频、曲谱、参考与模型输入的 SHA-256。

**“专业、知名演出”不能等价于“没有错音”。本次未由乐手逐音复核，不能确认三段完全没有演奏错音。** 官方视频下载遇到平台登录/机器人验证后，没有绕过限制；改用公开提供下载的观众录音。

## 对照方法与可信度

处理顺序是：选定歌曲和固定片段 → 核对人工谱词表 → 建立并冻结弱参考 → 运行候选模型。模型输出没有参与参考生成或评分片段选择。

弱参考使用独立的传统声学前端：22,050 Hz、8192 点 STFT、HPSS 谐波分量、100 ms 色度网格、0.5 秒中值平滑，以及曲谱和弦词表约束的 Viterbi 解码。它没有采用 ChordFormer 或 SheetSage2 的识别结果，也没有针对某个候选模型调整参数。

但是，**独立算法生成的标签仍然不是人工真值**：这里仅约束和弦词表，没有强制核验谱面的完整和弦顺序。即兴演奏、转位、七和弦、省略音、旋律和贝斯运动都会影响色度；即使谱面词表本身正确，算法也可能选错和弦或切换时刻。不能用模型彼此一致来证明正确。

固定排除规则：模板余弦相似度第一、第二名差值不足 0.08；相对峰值低于 -40 dB；少于 0.8 秒的参考片段；距离参考边界不超过 0.3 秒。排除不确定区域后：

| 歌曲 | 输入时长 | 进入对照的时长 | 覆盖率 |
| --- | ---: | ---: | ---: |
| Mama Tried | 120 s | 52.5 s | 43.8% |
| El Paso | 120 s | 68.2 s | 56.8% |
| Not Fade Away | 120 s | 58.8 s | 49.0% |
| 合计 | 360 s | **179.5 s** | **49.9%** |

这是对较清晰区域的选择性对照，其余 180.5 秒是**未评价**，不能算正确，也不能外推同样成绩。转调声学检查在三个样本上均以不移调的词表得分最高，但部分其他移调的得分相近，不能用这项检查独立证明现场调性。

## 实测结果

下表按进入对照区域的时长加权，采用 `mir_eval.chord.majmin` 的三和弦约化口径。它不评价七、九、十一、十三和弦、低音转位和实际演奏音符。**表中所有百分比都是弱参考一致率。**

| 歌曲 | ChordFormer 五折 | C0 原始单折 | C2 音色适配单折 | SheetSage2 本地配置 |
| --- | ---: | ---: | ---: | ---: |
| Mama Tried | 82.3% | 85.0% | 85.3% | 79.6% |
| El Paso | 94.4% | 94.3% | 95.2% | 93.8% |
| Not Fade Away | 93.4% | 93.5% | 93.5% | 93.7% |
| 时长加权合计 | **90.5%** | **91.3%** | **91.8%** | **89.6%** |

根音口径合计分别是 90.5%、91.3%、91.8%、89.9%；与三和弦口径的差异很小。这不代表复杂和弦同样准确。

### 改进版是否有效

公平的局部对照是 C2 对 C0：它们使用相同原始单折编码器及相同解码流程。C2 比 C0 多匹配约 **0.8 秒 / 179.5 秒**，即约 **0.45 个百分点**；Mama Tried 多约 0.2 秒，El Paso 多约 0.6 秒，Not Fade Away 相同。

这个差异远不足以排除弱参考误差、时间对齐误差和小样本波动；不能宣称音色适配显著改善了真实现场识别。五折与单折的差异也不能单独归因于音色适配。没有根据本批结果修改权重、挑选新检查点、调整排除规则或替换生产模型。

### 高分是否被简单片段抬高

增加预先按谱调性设置的恒定主和弦对照：整段始终输出 D、D、E。

| 歌曲 | 恒定主和弦的一致率 |
| --- | ---: |
| Mama Tried | 54.3% |
| El Paso | 52.6% |
| Not Fade Away | **88.6%** |

Not Fade Away 前两分钟大部分是 E 上的循环/即兴。五折模型在其中约 3.6–89.6 秒一直输出 E:maj。因此这首片段上的 93% 左右成绩，对“复杂和弦识别能力”几乎没有说服力，不能拿来作为主要宣传成绩。

另外，SheetSage2 在三段分别产生 93、87、82 个区间，五折 ChordFormer 为 71、39、8 个。这是区间数量差异，不能只凭数量断定哪一个更正确，七和弦细分也会增加区间数。

## 可定位检查的分歧

以下时间相对各测试音轨起点。这里只能称为模型与弱参考的分歧，尚不能据此判定演奏者或模型错了：

| 歌曲 | 时间 | 弱参考 | 五折 ChordFormer |
| --- | --- | --- | --- |
| Mama Tried | 01:58.1–01:59.2 | A:maj | D:maj |
| Mama Tried | 01:03.1–01:03.9 | D:maj | G:maj |
| El Paso | 00:08.7–00:10.1 | A:maj | D:maj |
| El Paso | 00:55.6–00:56.8 | A:maj | D:maj |
| Not Fade Away | 01:55.3–01:56.0 | A:maj | E:maj |

本地生成 `runs/robustness/live-audit/review.html`，含三段音频、曲谱链接、全部候选模型时间轴、评分区域和可点击的分歧时间点。默认音量 25%。已验证三段均可加载 120 秒音频、点击可定位播放、窗口可切换，桌面和手机宽度没有页面横向溢出，也没有页面运行错误。测试脚本检查了全部 12 份预测的连续覆盖，且参考冻结早于候选输出。

## 已知边界与下一步判断

- 三首歌来自**同一场、同一观众录音**，不是三个独立现场环境；没有覆盖现代高增益失真、不同场馆或爵士密集扩展和弦。
- 本次输入是现场混音，没有检验分离后音轨、分离音质或人声四部和声。
- 没有本地训练使用这些片段，但无法确认上游预训练数据是否出现过相关歌曲。
- SheetSage2 仍是已记录的 30 秒窗口、本地兼容环境配置，不是论文官方成绩复现。其权重许可仍为 CC BY-NC 4.0。
- 若要报告可信的真实准确率，还需要熟悉这些乐队编配的乐手核验逐秒标签、现场移调、即兴替代和弦及演奏瑕疵，再用其他场馆的歌曲做独立测试。当前尚未完成这一项。

**本轮判断：真实观众录音下，主要和声轮廓能运行并与参考大体一致；没有足够证据证明当前音色适配已解决现场/失真问题。保留现有生产模型。**

## 本地复现与公开材料

代码：`evaluation/robustness/live_audit.py`；可复听页面生成器：`scripts/render_live_audit.py`。

```powershell
# 在项目目录执行。prepare 要求源音频、三个曲谱 PDF 和源元数据已经在本地。
# 已有 manifest 时拒绝覆盖参考；重新试验应使用新的实验输出目录。
.\.venv\python.exe -m evaluation.robustness.live_audit prepare
.\.venv\python.exe -m evaluation.robustness.live_audit chordformer
.\.venv\python.exe -m evaluation.robustness.live_audit C0
.\.venv\python.exe -m evaluation.robustness.live_audit C2
.\.envs\sheetsage2\Scripts\python.exe -m evaluation.robustness.live_audit sheetsage2
.\.venv\python.exe -m evaluation.robustness.live_audit score
.\.venv\python.exe -m scripts.render_live_audit
.\.venv\python.exe -m pytest tests/test_live_audit.py tests/test_tone_and_sheetsage.py tests/test_robustness.py -q
```

本轮相关测试 **25 passed**。公开材料位于 `model_artifacts/live-validation/`：来源、哈希、冻结协议、弱参考和结果；不包含音频、外部 PDF 曲谱、歌词或模型权重。带音频的可复听页面仅在本地保留。
