# MemoryNav 快速启动

记忆路线时录下 GPS 和 IMU，跟随时从起点沿录制方向走，听语音提示。详见 [项目介绍](MemoryNav.md)。

在 `blind-nav` 根目录操作。接好 N100 IMU，并用 RTK 或手机提供定位。两条脚本都用 tmux 启动服务，并自动激活 `blind` Conda 环境。

## 1. 记录路线

```bash
bash memory_nav/scripts/quick_start_recording.sh --route-id demo-01 --attach
```

看到「开始记录路线」后出发。到终点在录制窗格按 **Ctrl+C**，脚本会自动生成参考路线。看到「参考路线已就绪」后，按 **Ctrl+B** 再按 **D** 返回原终端。默认保存到 `memory_nav/routes/demo-01/`。重录时换一个路线 ID。

## 2. 跟随路线

回到起点，用 USB 连接 Rokid 眼镜并授权调试。确认同级目录有 `blind-nav-server`，且 ROS 2 Humble 和 CAT-Seg TensorRT 已部署。用同一个路线 ID 启动语音跟随。

```bash
bash memory_nav/scripts/quick_start_seg.sh --route-id demo-01 --attach
```

结束时按 **Ctrl+B** 再按 **D**，执行 `tmux kill-session -t memory-nav-seg` 停止服务。录制和跟随如需自定义配置，两条命令都加上 `--config FILE`。
