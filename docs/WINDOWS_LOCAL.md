# Windows 本地运行（当前默认 ChordFormer）

项目目录：G:\project\music\aimusic。Conda 环境 .venv，Python 3.12，PyTorch 2.6.0+cu124，RTX 4070 12GB。

```powershell
cd G:\project\music\aimusic
.\start.ps1
```

前端 http://127.0.0.1:3000 ，API文档 http://127.0.0.1:18000/docs。Ctrl+C停止服务。日志 logs，本地音频/数据库 data，分离权重 cache/torch。

## 当前完整流程

1. 上传原录音，Analyze chords 使用 ChordFormer 五折集成 + full词表HMM解码，CUDA GPU 0。
2. Separate & analyze on GPU：Demucs分离保留时长的立体声vocals/instrumental，两轨随后分别使用ChordFormer分析。可试听、下载WAV、取消、重试。
3. 构成音谱显示和弦符号、音符、升降号和准确时间，连续自动换行；这是生成配音参考，不是实际音符/节奏/SATB转录。
4. 原曲/两轨可独立编辑和弦、拆分合并、保存修订并导出JSON/CSV/LAB；原始预测保持不变。复杂Harte标签（如C:7(b9,#11)/b7）也可保存、显示与导出。
5. 节拍估计只提供速度候选。听辨确认四分音符BPM、拍号和首个强拍后保存，各轨共享网格，可切换小节和弦谱或节拍斜线谱。目前网格仅支持固定速度。

## 模型与复现

ChordFormer源码位于vendor/ChordFormer。来源与固定提交、五折权重SHA-256见model_artifacts/chordformer/manifest.json；本机兼容修改见scripts/chordformer-compat.patch。vendor目录不提交到主项目。

运行 `.\.venv\python.exe scripts/setup_chordformer.py` 自动检出固定源码、应用兼容补丁并下载校验权重。下载使用系统/环境代理配置。完整依赖锁定：backend/requirements.gpu.lock.txt，已包含CUDA索引。

```powershell
.\.venv\python.exe -m pip install -r backend/requirements.gpu.lock.txt
.\.venv\python.exe -m training.chordformer --check
```

官方代码原指定GPU5，现改为GPU0。仅对经过SHA-256校验的官方checkpoint使用兼容加载方式。推理先计算全局CQT，再按1200帧主窗口+两侧各100帧上下文运行网络，最后全曲HMM解码。此显存有界适配不同于整首自注意力，尚未量化其准确率影响；没有对用户录音声称准确率。

## 已完成验证

2026-11-10：用户的152.00654秒MP3，通过实际前端代理上传、默认ChordFormer原曲分析、GPU分离、两轨ChordFormer分析、WAV下载、复杂和弦人工修订、三种格式导出、原始版本不可变全部通过。原曲模型计算约5.19秒；分离及两轨分析工作约12.58秒（不含HTTP轮询等开销）。两轨均152.00653秒。

24项后端测试、前端TypeScript、pip check通过。桌面1440px与窄屏600px浏览器确认音符头存在；复杂修订切换与谱面检查通过。验证文件verification/chordformer/end-to-end.json及complex-revision.png。

历史分析记录仍保留原引擎来源。新建任务默认仅使用ChordFormer，无自动降级到旧模型。风格标签用于记录分类，不会自动改变模型权重。

## 按音轨展示乐器谱

伴奏及原曲默认使用吉他六弦指板图（标准调弦E A D G B E），显示和弦名、空弦○、不弹×、指法1–4、横按和高把位品数。常用开放和弦及可移动封闭指型由和弦标签生成；未覆盖的复杂指型明确显示Fingering not available，不伪造图形。伴奏是混合乐器分轨，不代表独立吉他分离。

人声默认SATB风格大谱表，高音谱表S符干向上/A向下，低音谱表T向上/B向下。生成器约束B40–60、T48–67、A55–74、S60–81（MIDI），声部不交叉，上三声部相邻间距至多八度，并惩罚平行五/八度以改善连接。扩展和弦超过四个音时进行四音简化。该功能为建议配音，非录音中四个声部的转录，也非保证全部规则的严格四部和声；示意二分音符不表示真实演唱时值。

浏览器已验证双谱表、两种谱号、音符与定位；验证文件verification/instrument-scores.json及guitar-diagram.png、vocal-satb.png。构成音集合验证60个常用吉他指型与9个四声部示例（七和弦指型允许省略五音）；尚无人工吉他演奏/合唱编配质量评测。

上传流程改进：网页默认勾选Separate vocal & instrumental tracks on GPU，点击Analyze & separate后自动串联原曲分析、Demucs分离和两轨ChordFormer分析；取消勾选可只分析原曲。分离面板位于原曲谱面上方，任务结束自动更新历史分组。API /analyses新增separate_tracks布尔参数，默认false以兼容调用方；网页默认发送true。后台在原曲分析结束时把单一GPU任务槽交给分离任务，页面关闭不会中断后台串联；启动分离失败时保留原曲结果并提示重试。
