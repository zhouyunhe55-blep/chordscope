# SheetSage2 Lead sheet 预览

本地网页已经接入 SheetSage2 音频转谱，不再提供四部和声视图。吉他指法图保留。

## 使用

1. 打开分析记录，在谱面视图选择 `Lead sheet / melody & chords`。原曲和人声记录默认使用此视图。
2. 点击 `Generate lead sheet`，在本地 GPU 上处理完整录音。离开页面后任务继续；成功结果保存在本地，返回时直接读取。
3. 默认显示单行人声旋律与和弦；可以切换为人声和器乐两条旋律。器乐前奏在人声视图中是休止符，`First melody` 可跳至模型检测到的首个人声音符。
4. 点击谱面定位到对应小节；也可通过小节下拉框跳转。播放时可跟随高亮。手动滚动、触摸、拖动或键盘操作会暂停自动跟随，约五秒无操作后恢复；按住拖动时持续暂停，松开后再计时。取消 `Follow playback` 后不会自动恢复。
5. 下载 ABC（人声旋律与和弦）、MIDI（完整转录）或 JSON（时间事件及元数据）。

## 已完成的真实音频检查

- 使用历史中的 `monume-song-2-576958.mp3` 完整 152.0065 秒音频，不截取前几秒。
- SheetSage2 输出 357 个旋律事件：人声 120、器乐 237；谱面因跨小节连音拆分，绘制音符数量可能更多。
- 直接调用转谱约 22.75 秒；经网页 API 独立发起的第二次完整转谱约 18.19 秒。时间包含本机加载与推理，仅为本机测量。
- 首个人声音符约 29.85 秒；首段无人声时显示休止符。
- 已验证人声/器乐视图、谱面小节点击、刷新缓存、ABC/MIDI/JSON 下载，以及手机端横向滚动。
- 后端 28 项测试通过；新增的单声部 ABC 导出测试通过；前端 TypeScript 检查及真实浏览器验证通过。

这些检查确认功能链路，不是人工标注的转谱准确率评测。

## 实现边界

- 原有和弦分析继续使用 ChordFormer；Lead sheet 内的旋律、和弦、节拍和调性统一来自 SheetSage2，避免混合两套时序结果。
- 从人声/伴奏历史进入时，读取所属原曲进行 Lead sheet 转谱，并共享缓存。不会把分离人声中的和弦预测当作整首歌曲的伴奏和弦。
- 使用已固定版本、校验文件哈希的本地模型及独立兼容环境。30 秒推理窗口、5 秒重叠、2 秒前视，覆盖完整录音；这是本机配置，不是论文默认评测设置。
- 完整原生 ABC、MIDI、LAB 与事件保存在 `data/lead-sheets/<原曲 asset_id>/`，不修改原分析结果。
- GPU 任务与现有分析、分离共用忙碌状态；繁忙时提示稍后重试。工作进程退出释放显存，失败可重试。
- 前端使用 abcjs 6.6.3 直接绘制模型原生 ABC，保留时值、休止、连音、调号与拍号；不从和弦标签伪造旋律。
- 自动节拍、音高与和弦可能有误，应试听检查；不保证对现场、失真或复杂和弦准确。

模型权重为 CC BY-NC 4.0，见 [SheetSage2 模型说明](https://huggingface.co/m-a-p/SheetSage2)。现有安装脚本：`scripts/setup_sheetsage2.ps1`；本地启动继续使用 `start.ps1`。

## 接口与复核

`GET /api/assets/{id}/lead-sheet` 查询；`POST` 同一路径启动完整转谱；`GET /api/assets/{id}/lead-sheet/export/{abc|mid|json}` 下载。

```powershell
node scripts/verify_lead_sheet.cjs
node scripts/verify_recordings_navigation.cjs
node scripts/verify_score_follow.cjs
node frontend/node_modules/typescript/bin/tsc --project frontend/tsconfig.json --noEmit
```

浏览器验证脚本使用本地示例历史记录；其他电脑需替换脚本中的示例 asset_id。测试前设置 `PYTHONPATH=backend`，并将 `FFMPEG_BIN` 指向本机 FFmpeg，再运行后端测试。
