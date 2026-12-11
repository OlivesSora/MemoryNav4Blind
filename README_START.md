# MemoryNav 快速启动

记忆路线时录下 GPS、IMU 和连续图像，跟随时从起点沿录制方向走，听语音提示。详见 [项目介绍](MemoryNav.md)。

在 `blind-nav` 根目录操作。接好 N100 IMU，用 RTK 或手机提供定位，连接 Rokid 眼镜并授权 USB 调试和开启推流。两条脚本都用 tmux 启动服务，并自动激活 `blind` Conda 环境。

## 1. 记录路线

```bash
bash memory_nav/scripts/quick_start_recording.sh --route-id b7_b8 --attach

bash memory_nav/scripts/quick_start_recording.sh --route-id b7_baiweiji --attach

bash memory_nav/scripts/quick_start_recording.sh --route-id cunweihui_market --attach

bash memory_nav/scripts/quick_start_recording.sh --route-id huarun_SubwayC --attach

tmux kill-session -t =memory-nav-record
```

看到「开始记录路线」后出发。到终点在录制窗格按 **Ctrl+C**，脚本会自动生成参考路线。看到「参考路线已就绪」后，按 **Ctrl+B** 再按 **D** 返回原终端。默认保存到 `memory_nav/routes/b7_b8/`，连续图像保存在其中的 `images/` 目录。重录时换一个路线 ID。

图像推流中断或写入失败时，录制会等待恢复，GPS 和 IMU 继续记录。中断期间未收到或队列丢失的图像无法补录，请留意录制窗格中的告警。

## 2. 跟随路线

回到起点，用 USB 连接 Rokid 眼镜并授权调试。确认同级目录有 `blind-nav-server`，且 ROS 2 Humble 和 CAT-Seg TensorRT 已部署。用同一个路线 ID 启动语音跟随。

```bash
bash memory_nav/scripts/quick_start_seg.sh --gps_follower --route-id b7_b8 --attach

tmux kill-session -t memory-nav-record
```

结束时按 **Ctrl+B** 再按 **D**，执行 `tmux kill-session -t memory-nav-seg` 停止服务。录制和跟随如需自定义配置，两条命令都加上 `--config FILE`。

也可以使用 LoTIS 图像路线跟随，使用已经录制的图像目录，并填写相机实际水平视场角（度）。

```bash
bash memory_nav/scripts/quick_start_seg.sh \
  --lotis \
  --trajectory memory_nav/routes/b7_b8/images \
  --hfov-deg 109 \
  --config memory_nav/config/lotis_slow.yaml \
  --attach
```

示例中的 109 度需要替换为实际标定值。两种跟随方法均启用 CAT-Seg 避障。

LoTIS 连续三次将路线最后一张参考图识别为当前位置时，会播报“已到达目的地”并结束跟随。

LoTIS 启动后会显示日志目录，`run.log` 记录导航状态、图像和推理耗时，`catseg.log` 记录分割进程错误。每次启动使用新的日志目录。

LoTIS 每个处理帧都请求播报当前指令。普通方向需连续两帧确认后才切换钟点，CAT-Seg 避障改向、停步及状态提示立即生效。首次定位、证据不足及偏离确认前沿用原 LoTIS 方向，并经过同帧 CAT-Seg。建立跟随和恢复均需连续 3 个有效帧支持同一路段，两点归一化距离均小于 0.82、参考关键帧索引差不超过 3。跟随时在上次可信位置前后 3 个关键帧内找两点，距离阈值放宽到 0.90。全局最近点距离达到 0.95 或出现窗口外两点强匹配时计入强失配。连续 3 个有效帧确认偏离后，不可信帧每帧播报“偏离记忆路线，请缓慢向左转动”。恢复确认期间，有本地匹配的帧沿用原方向。缺少有效画面或同帧分割时播报停步指令。设备播放队列会丢弃过期指令。阈值在 `replay/lotis_route_reliability.py` 中。

该提醒表示视觉匹配持续不支持原路线。向左转动是固定的重新搜索动作。
