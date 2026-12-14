# SO-101 机械臂 VLA Sim-to-Real 从零到一实战全指南（V1 → V5 完整工程复盘）

> **适用读者**：完全没有机器人仿真或 VLA（Vision-Language-Action）经验的工程师/开发者。只要照着本文档的目录结构、核心原理、代码片段、命令和避坑清单操作，就能从零搭建起一套「MuJoCo 物理仿真采集 → 云端 GPU 离线训练 SmolVLA → Apple Silicon MLX 30Hz 真机推理」的完整 Sim-to-Real 闭环系统。
>
> **项目根目录**：`/Users/dawn/so101_sim2real`（本地 Mac mini 4） / `~/so101_sim2real`（远端 V100 `g1`）

---

## 目录

1. [项目全貌与软硬件架构](#1-项目全貌与软硬件架构)
2. [V1 → V5 演进全景表（数据、成功率、核心改动与血泪教训）](#2-v1--v5-演进全景表)
3. [第一步：从零搭建高精度 MuJoCo 仿真环境（彻底对齐真机运动学与相机）](#3-第一步从零搭建高精度-mujoco-仿真环境)
4. [第二步：域随机化专家数据采集（`collect_sim_lerobot.py` 与 6 大算法坑）](#4-第二步域随机化专家数据采集)
5. [第三步：V100（Volta SM 7.0）离线训练 SmolVLA（`train_v100.py`）](#5-第三步v100-离线训练-smolvla)
6. [第四步：模型评估门禁（`eval_openloop.py` + `eval_sim.py` + 真机静态门禁）](#6-第四步模型评估门禁)
7. [第五步：导出 Apple Silicon MLX 与 30Hz 异步真机控制（`export_to_mlx.py` + `infer_mac_mlx.py`）](#7-第五步导出-mlx-与-30hz-异步真机控制)
8. [附：为什么后来放弃了纯仿真 Residual SAC（`train_residual_sac.py`）？](#8-附为什么放弃了纯仿真-residual-sac)
9. [真机排障速查清单（12 个必踩深坑与一键解决方案）](#9-真机排障速查清单)
10. [附：可直接用于求职的简历项目经验模板](#10-附可直接用于求职的简历项目经验模板)

---

## 1. 项目全貌与软硬件架构

### 1.1 硬件清单与物理参数
- **机械臂**：SO-101 Follower 6-DoF（5 个臂关节：`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll` + 1 个单动夹爪 `gripper`），使用 Feetech STS3215 串口总线舵机（`/dev/tty.usbmodem5B910294151`）。
- **真机标定基准**（`calib/dawn_so101_follower.json`）：
  - 夹爪实测物理极限：全关 `-62.0°`（原始 `range_min=2007` 约 `-66.5°`），全开 `+68.0°`；
  - 5 个关节使用半圈中位标定（`raw_to_deg = (raw - midpoint) * 360 / 4095`），符号全为 `+1`。
- **双相机观测**：
  - `front`（环境相机，`--env-cam 0`）：置于机械臂正前方桌面外侧，离桌面约 48–50 cm，俯视约 67°，1080p 采集后以 `INTER_AREA` 缩放到 `640×360`（16:9）；
  - `wrist`（腕部相机，`--wrist-cam 1`）：安装在官方 3D 打印相机支架（`wrist_roll_follower_so101_camera_mount.stl`）上，位于夹爪侧上方约 `(-0.1, 5.9, -4.5) cm`，`fovy=62°`。
- **双算力分工**：
  - **训练端（`g1`）**：NVIDIA Tesla V100-SXM2-32GB（Volta `sm_70`），Conda 环境 `~/miniconda3/envs/mjx_cuda12/bin/python`（`lerobot 0.4.4`, `transformers 4.57.6`, `torch 2.10.0+cu128`, `cudnn 91002`）。
  - **推理端（本地）**：Mac mini 4（Apple Silicon），Conda 环境 `/Users/dawn/miniconda3/envs/edp/bin/python`（PyTorch + MLX 混精度推理）。
- **核心任务**：
  - 桌面任意摆放易碎扁平零食（威化卷，高约 `1.2 cm`）和深口纸盒（约 `14 cm` 开口，高 `13 cm`）；
  - 统一语言指令：`"pick up the snack and place it in the box"`（同时通过 `--mode mixed/multi` 支持多物体颜色/形状语言泛化）。

### 1.2 项目代码文件地图

```text
/Users/dawn/so101_sim2real/
├── assets/                     # 官方 SO-101 19 个 CAD STL 网格文件
├── calib/                      # 真机标定 json 及各版本真机/仿真对比截图 (live_check_v2..v5_b)
├── mlx_runtime/                # 轻量级 Apple Silicon MLX 推理核心 (smolvla_mlx.py + tokenizer)
├── pretrained/
│   ├── smolvla_base/           # 本地离线 SmolVLA 基座权重 (~1.8GB)
│   └── smolvlm2_500m_meta/     # 仅 VLM config & tokenizer JSON (~5MB，避免下载 2GB VLM 重复权重)
├── so101_scene.xml             # 官方 CAD + 单动爪 + 双相机 + 牛顿接触求解器 MuJoCo 场景
├── so101_adapter.py            # 真机 <-> 仿真单位映射、跨机离线加载、transformers 4.57.6 位置编码补丁、pysoarm 封装
├── goto_pregrasp.py            # 基于 MuJoCo 双指尖中点的 L-BFGS-B 5-DoF 数值逆运动学 (IK)
├── check_sim2real_views.py     # 生成真机 vs 仿真 2x2 对比拼图 (calib/sim_vs_real_grid.png)
├── collect_sim_lerobot.py      # 域随机化专家轨迹采集器 -> 直接内存 H.264 流式写入 LeRobot v3
├── train_v100.py               # 适配 V100 的全离线 fp16 AMP 训练脚本（含状态噪声/Dropout 与 Top-K 解冻）
├── eval_openloop.py            # 开环 Flow Loss、50 步 MAE 及“黑图盲测 (visual_sensitivity)”门禁
├── eval_sim.py                 # MuJoCo 闭环物理评测（同时支持 PyTorch 与 MLX）
├── export_to_mlx.py            # 将 V100 模型导出为 906MB 混合精度 MLX 包并做余弦相似度 >0.999 校验
├── infer_mac_mlx.py            # Mac mini 4 30Hz 异步真机控制主程序（含安全限位、温控与防堵转保压）
├── residual_rl_env.py / train_residual_sac.py  # 可选的仿真 Residual SAC 残差强化学习实验代码
└── run_v4.sh / run_v5.sh / scripts/run_v100_pipeline.sh  # 端到端一键采-训-评脚本
```

---

## 2. V1 → V5 演进全景表

下面这张表记录了从最初原型到真机稳定落盒的每一次迭代、指标变化、真实问题及破局手段：

| 版本 | 数据规模 & 核心配置 | 仿真闭环成功率 | 真机实测表现 | 暴露出的致命问题（为什么失败） | 核心解决措施（如何推进到下一版） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **V0 (旧项目)** | 自编胶囊连杆 + 对称滑动爪 + `wrist_roll -90°` 偏移 | 不匹配 | 无法对齐 | 运动学、零点、夹爪运动方式与真机完全不同；腕摄视角也对不上 | 废除自编 XML，换用官方 `robotstudio_so101` STL 网格与 `moving_jaw` 单动爪，标定对齐 `z_table = +0.024 m` |
| **V1** | 固定 `pre_grasp`（零食正上方 5cm）起点 + 窄范围（±2cm）+ 开启 `RandomAffine` | **100%** (10/10) | **0/10 (0%)** | **1. 本体感觉捷径（背轨迹）**：第 0 帧关节角泄露零食坐标，`visual_sensitivity` 仅 `1.04°`（涂黑相机照样走）；<br>**2. `RandomAffine` 破坏坐标映射**：像素平移旋转但关节标签没动；<br>**3. 下压悬空 & 盒子错位**：真机桌面低约 2cm，盒子远 8–10cm | 彻底废除对象相关起点，改用全桌面独立随机摆放 + 固定中立待命位 `NEUTRAL_HOME`；删掉 `RandomAffine`；训练时给状态加噪声和 20% Dropout；解冻顶层 VLM |
| **V2** | 2000 局全桌面随机 + 30% 偏离纠偏 + 80/20 右左盒 + `train_expert_only=False` + 100k 步 | **80%** (24/30 PT)<br>**55%→40%** (MLX 20ep) | `0/10` | **1. 运行时截断**：`horizon=15` 造成半空悬停震荡；<br>**2. 跨 `transformers` 版本视觉偏移**：V100 用 `4.57.6`，Mac 用 `5.20.2` / `mlx-vlm`，patch `position_ids` 偏移 +1 导致 MLX 掉点；<br>**3. 真机悬空 `2.8cm`**：采样未校准 `z_table` 前的老权重残留及前摄俯仰角不够贴近真机 | `collect_sim_lerobot.py` 写入真实标定高度差 `base z=+0.024m`；生成程序化包装纸/纸盒/桌面纹理替代纯色块；增加顶层 3 层 SigLIP 视觉编码器解冻 |
| **V3** | 3000 局（程序化纹理 + 30% `miss_recovery`）+ Top-3 Vision 解冻 + 60k 步 | **40%→88%→95%** (调 `horizon=35/45` 与 `hook`) | **2/5 (40%)**（叠加 Residual SAC v2 反而降至 **1/5 = 20%**） | **1. 桌面抓点前倾 +24°**：`fixed_jaw` 比 `moving_jaw` 低 `2.4cm`，真机下压只碰零食中段往前推；<br>**2. 异步提前拍照 Bug**：`buffer_low=12` 导致用“未闭合”旧帧重规划，把刚抓起的零食松开；<br>**3. `atan2(-by, bx)` 符号反了**：左边放盒腕部顺时针拧 +90°；<br>**4. 缺少 `±90°` 竖放零食**且 80/20 右左盒不对称；<br>**5. 4 号/6 号舵机过热与假高温毛刺**：无 `wrist_flex <= 88°` 保护撞硬限位；高频读温度偶发 122/150°C 毛刺；`rg - 10°` 死区节流让爪夹不紧 | 在 `infer_mac_mlx.py` 做“先止血”补丁（`buffer_low=0`、`--blend-steps` 余弦平滑、`--hook-tilt -0.08`、`--min-place-z-cm 18.6`、`wrist_flex <= 88°`、双次温度确认、盒侧 `[Auto Stop]`），同时修复 `so101_adapter.py` 与 `smolvla_mlx.py` 的 `4.57.6` 位置编码一致；决定不再在旧分布上打补丁，启动重采重训 V4 |
| **V4** | 2500 局（50/50 盒、`±90°` 朝向、扁平威化 `half_h 6-12mm`、`grasp_tilt<=9°`、8% 侧偏重抓）+ 50k 步 | **95%** (19/20)<br>**82%** (41/50) | **0/10 (0%)** | **1. 参数错位**：V4 原生已垂直抓平，但运行时残留了 V3 默认的 `--hook-tilt -0.08 --grasp-radial-trim-cm -0.8`，强行拉偏 `-0.8cm`；加之 `--chunk-steps 50` 执行了末尾重抓段；<br>**2. 8% `recover_reopen` 毒丸效应（核心死因）**：交叉换图实证确认——真机有高光褶皱的腕摄和仿真纯色块存在像素差，只要数据里存在哪怕 8% 的“抓空重开”样本，V4 闭爪后就会把真机腕摄误判为“抓空”，10 局里有 7 局在 `step=76` 抬爪瞬间把零食张爪扔掉！ | 1. 更新 `infer_mac_mlx.py` 默认值适配水平抓（关 hook/trim，`chunk_steps=38`，收紧 `[Auto Stop]`）；<br>2. 在技能和流程里立下 **真机多阶段离线门禁**；<br>3. 从数据源彻底将 `miss_recovery` 归零（`0%`）启动 V5 |
| **V5** | 2000 局（**0% `recover_reopen`** + `±5mm/±3.5°` 腕摄抖动 + 40% 软阴影）+ 从零重训 40k 步 | **85%** (17/20 PT)<br>**80%** (8/10 MLX) | 抓取并稳定抬起，**暴露 6 号舵机堵转掉线**（已修复，待 5 局复测） | **1. 抓后掉线 (`step=100..107`)**：V5 终于不再松爪，成功捏住 `1.2cm` 零食（`rg=-52°`）并抬升至 `10cm`；但持续下发 `-58°/-60°` 导致 `6°+` 误差持续 1.35 秒触发 STS3215 内部过载保护（`status=0x20`），`pysoarm` 将其误报为 `No reply from motor(s) [6]` 并全局断电 | 在 `infer_mac_mlx.py` 新增 **“闭合瞬间全速夹紧 + 贴合停稳后 `rg - 2.5°` 柔性保压”** 与真实 `status` 报错输出；在 `so101_adapter.py` 将 `max_consecutive_failures` 放宽到 `6` |

---

## 3. 第一步：从零搭建高精度 MuJoCo 仿真环境

### 3.1 为什么不能自己用胶囊/几何体“拼”机械臂？
初学者最容易踩的坑，就是用圆柱和盒子估算连杆长度来写 MJCF XML。真实低成本机械臂（如 SO-101）存在三大非理想结构：
1. 关节并非共面，连杆有复杂的偏置；
2. 夹爪是**单动爪（`moving_jaw` 绕铰链旋转 + `fixed_jaw` 固定）**，张开越大，抓握中心越往一侧偏移；
3. 舵机零点采用半圈中位标定（2048 对应 0°）。

**正确做法**：直接从 `mujoco_menagerie` 的官方 `robotstudio_so101` 复制全套 19 个 STL 网格至 `assets/`，基于官方 `so101.xml` 改出 `so101_scene.xml`：
- 保留官方连杆、惯量、舵机位置和腕部相机支架网格（`wrist_roll_follower_so101_camera_mount.stl`）；
- 把塑料连杆材质调成跟真机一样的白/灰 PLA（`rgba="0.93 0.93 0.91 1"`），舵机和手指调成哑光黑（`rgba="0.11~0.14 1"`）；
- 物理求解器**必须使用 `solver="Newton"` + `condim="4"`**，绝不要用 `implicitfast` + `condim="6"`：高刚度双指挤压物体时，`implicitfast` + `condim="6"` 极易在 `mj_step` 中爆出 `QVEL/QACC NaN`。

### 3.2 标定真机桌面高度 `z_table` 与坐标系映射（`so101_adapter.py`）
**核心原理**：由于底座安装板厚度、3D 打印公差、2°~3° 人工中位标定误差，以及 STS3215 舵机在 `P=16` 下的重力下垂，真机桌面在官方 CAD 坐标系下并不在 `z = 0`，而是在 **`z ≈ -1.7 ~ -2.4 cm`**。

不要让用户每次去拿尺子量，直接从已有真机遥操作数据的桌面接触帧运行 `mujoco.mj_forward` 反推中位数高度，然后把 `so101_scene.xml` 里的机械臂基座抬高：
```xml
<!-- 真机抓取帧 FK 中位数显示桌面位于基座坐标系 z = -1.69 cm，加上半厚约 0.7 cm，设基座抬高 2.4 cm -->
<body name="base" pos="0 0 0.024" quat="1 0 0 0" childclass="so101">
```

**角度与夹爪线性映射（`so101_adapter.py`）**：
- 5 个臂关节与官方模型符号完全一致（全部 `+1`），只需 `deg <-> rad` 互转；
- 夹爪将真机实测行程 `[-62°, +68°]` 线性映射到仿真铰链 `[-10°, +70°]`（对应指尖间隙 `0.4 cm ~ 10.5 cm`）：
```python
def real_grip_to_sim_rad(real_grip_deg: float) -> float:
    t = np.clip((real_grip_deg - (-62.0)) / (68.0 - (-62.0)), 0.0, 1.0)
    return float(np.deg2rad(-10.0 + t * (70.0 - (-10.0))))
```

### 3.3 双指尖中点逆运动学（`goto_pregrasp.py`）
因为 SO-101 只有一侧手指会动，在 `goto_pregrasp.py` 里不能求腕关节中心，而要同时取 `fixed_jaw_sph_tip1` 和 `moving_jaw_sph_tip1` 的三维坐标求**中点 `mid`、手指朝向 `fdir` 和闭合向量 `pvec_xy`**，用 `scipy.optimize.minimize(..., method="L-BFGS-B")` 求解满足限位的 5-DoF 关节角：
- 抓取桌面物体时限制 `max_tilt_deg <= 6°~9°`（强制接近垂直）；
- 抬升越过盒壁时放宽 `max_tilt_deg = 44°~50°`（允许大仰角越过高盒沿）。

### 3.4 相机手眼对齐与可视化检查（`check_sim2real_views.py`）
- **左右镜像原理**：前摄放在机械臂前方（`+X`）朝底座（`-X`）俯视时，画面右侧对应世界坐标 `+Y`（即 `shoulder_pan` 负角度），而画面左侧对应 `-Y`（`pan` 正角度）。千万别凭“机械臂的左手边”去猜，用相机 `xyaxes` 或投影校验最可靠。
- **FOV 裁切坑**：标称 108° 广角的 USB 摄像头在 1080p→16:9 裁剪后实际垂直视场角只有 **`fovy = 48°`**（`pos="0.41 0.05 0.48"`），如果直接按标称 108° 算成 `fovy=68°`，仿真画面里的机械臂和零食会比真机小一圈。
- 每次改完 XML，运行 `python check_sim2real_views.py`，用 `calib/sim_vs_real_grid.png` 2×2 对比真机与仿真图，必要时把仿真世界坐标点 `(x, y, 0)` 反投到真机照片上核对误差（控制在 1–2 cm 以内）。

---

## 4. 第二步：域随机化专家数据采集

代码位于 `collect_sim_lerobot.py`。这一步决定了模型能学到什么能力、会不会在真机上出现莫名其妙的动作。

### 4.1 避坑 1：如何防止 VLA 学会“闭眼背轨迹”？
V1 仿真 100%、真机 0% 的元凶就是**起点泄露了物体坐标**：
- **错误做法**：每局把机械臂放到 `(obj_x, obj_y, obj_z + 5cm)` 当第 0 帧起点。模型读取第 0 帧 `observation.state` 就能算出目标坐标，把相机涂黑动作也只差 `1°`！
- **正确做法（V2 起强制执行）**：
  1. 机械臂每局从与物体位置完全无关的固定中立待命位 `NEUTRAL_HOME_JOINTS_DEG = [0, -72, 68, 72, 0]` 叠加宽幅随机扰动（`±15°~20°`）出发；
  2. 零食在全桌面（`x ∈ [0.145, 0.285]`, `y ∈ [-0.135, +0.135]`, `yaw ∈ [-90°, +90°]`）随机放置；
  3. 纸盒**独立**在左右两侧（50% 左 `-Y` / 50% 右 `+Y`）随机放置，且自动跳过高盒正好挡住前摄看零食的遮挡走廊。

### 4.2 避坑 2：必须做渲染模型同步与内存流式 H.264 编码
1. **双模型同步坑**：`collect_sim_lerobot.py` 为了高速渲染使用了独立的 `render_model` 实例。如果只改了物理 `model` 的相机位置、纹理、物体尺寸却没拷贝到 `render_model` 并调用 `mujoco.mjr_uploadTexture()`，录出来的视频全是同一副未随机化的默认贴图！见 `sync_renderer_model()`。
2. **硬盘 I/O 瓶颈坑**：`LeRobotDataset.create()` 如果不传 `streaming_encoding=True, encoder_threads=2`，每帧都会写一张临时 PNG 到硬盘再调 ffmpeg，采 2000 局会慢 5 倍且写爆 I/O；开启内存直通 H.264 后 2000 局只需 ~2.5 小时。

### 4.3 避坑 3：程序化贴图与真实几何/光学边界
- **物体厚度**：真实威化卷只有 `~1.2 cm` 厚（`half_h = 0.006 m`），V2/V3 设太大导致真机抓空，V4 起采样范围扩至 `half_h ∈ [0.006, 0.012] m`。
- **前倾抓角（V3 教训）**：当 `max_tilt_deg` 放宽到 `27°` 时，单动爪模型的 `fixed_jaw` 会比 `moving_jaw` 低 `2.4 cm`，真机重力下垂直接让后指戳到零食中间往前推。V4 起严格锁死 `grasp_tilt_deg <= 6°~9°`。
- **左置盒子腕部拧转 Bug（V3 教训）**：原代码求径向角写成了 `atan2(-by, bx)`，符号写反导致盒子在左侧时手腕硬生生顺时针拧 `90°`。正确写法是 `radial_yaw = +atan2(by, max(bx, 0.05))`。
- **不要过曝桌面**：XML 里 `headlight` 漫反射+环境光不要超过 `0.9`、`reflectance` 设 `0`，否则白桌直接过曝成纯白 `#FFFFFF` 且产生鬼影。`randomize_procedural_textures()` 通过代码动态绘制带接缝/暗角的白桌面、带高光与红黄白印花条纹的零食包装、带营养表贴纸的纸箱和木地板背景。

### 4.4 避坑 4（最致命）：仿真数据中绝不能混入 `recover_reopen`（抓空重抓）！
这是从 V3 到 V4 付出惨痛代价才验证出的铁律：
- 我们最初以为加 8%~30% 的“故意偏离→闭爪抓空→抬起张爪重抓”轨迹能提高鲁棒性。
- 实际结果：**真机腕摄里带高光褶皱的真实零食包装，与仿真纯色几何块存在像素级域差**。模型学出了一个以腕摄图像为条件的二分类开关：只要闭爪后腕摄画面“不像仿真里的纯色块”，它就认定自己抓空了，于是在第 2 个 chunk 交界处（`step=76`）**把刚刚稳稳捏住的零食直接抬高并张爪扔掉**！
- V5 将 `miss_recovery_phases = []` 彻底归零，转而放宽 `wrist_cam` 位姿抖动（`±5mm`, `±3.5°`）和 40% 软阴影，真机立刻彻底停止半空松爪。

---

## 5. 第三步：V100 离线训练 SmolVLA

训练脚本为 `train_v100.py`，启动脚本为 `run_v5.sh` / `scripts/run_v100_pipeline.sh`。

### 5.1 环境强约束（Volta V100 `sm_70` 专坑）
1. **禁止使用 `cudnn >= 9.28`（`cu13`）环境**：PyTorch 新版轮子放弃了对 V100（Compute Capability 7.0）的支撑，卷积层会直接报 `GET was unable to find an engine`。V100 务必使用 `mjx_cuda12`（`torch 2.10.0+cu128`, `cudnn 9.10`）。
2. **锁定 `transformers` 版本一致**：V100 训练用 `transformers 4.57.6`，若推理端用 `5.x`，`SmolVLMVisionEmbeddings` 的位置编码网格会错位 +1（详情见 7.2 节）。
3. **V100 不支持原生 `bf16`**：而官方 `smolvla_base` 权重为 `bf16`，直接开 `fp16` 混合精度会让 PyTorch `GradScaler` 报 `Attempting to unscale FP16 gradients` 崩溃。`train_v100.py` 在 `Fp32MasterAccelerator` 中先 `model.float()` 转 `fp32` 主权重，再设置 `ACCELERATE_MIXED_PRECISION=fp16` 与 `use_amp=True` 跑半精度前向。

### 5.2 100% 离线与跨机器加载防呆
云服务器通常连不上 HuggingFace，或训练完拉回本地 Mac 时触发 `HFValidationError`：
- **本地分离包结构**：`pretrained/smolvla_base/` 存放完整动作专家与 VLM 权重（`load_vlm_weights=False`），`pretrained/smolvlm2_500m_meta/` 仅放 5MB 的 VLM config 和 tokenizer JSON，配合 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` 与 `push_to_hub=False`。
- **路径清洗（`sanitize_saved_checkpoints`）**：V100 训练会在保存的 `config.json` 与 `policy_preprocessor.json` 中写入 `/home/ubuntu/...` 绝对路径。拷贝到 Mac（`/Users/dawn/...`）后如果路径不存在，`transformers` 会把它当成非法 Hub 仓库名报错。训练结束后自动将其清洗为可移植名称，加载时统一通过 `so101_adapter.load_local_smolvla_policy()` 重定向到本机 `LOCAL_VLM_META_DIR`。

### 5.3 训练稳定性与防视觉退化三板斧
1. **彻底删掉 `RandomAffine` 图像增强**：LeRobot 默认 `ImageTransformsConfig(enable=True)` 包含 `RandomAffine`，它会平移和旋转相机图像却**不修改对应关节标签**，人为制造 `±3 cm` 视觉定位噪音。`train_v100.py` 中显式执行 `del img_tf.tfs["affine"]`，仅保留光度增强（`ColorJitter` + `SharpnessJitter`）。
2. **状态噪声 + 20% State Dropout**：在 `Fp32MasterAccelerator.prepare()` 中 Hook `policy.prepare_state`，训练时注入 `std=0.06` 高斯噪声并有 `20%` 概率把本体关节角整条置零，逼迫动作专家的 Cross-Attention 必须看双相机视觉 Token。
3. **Top-K 局部解冻 + 持久化 PyAV 解码**：冻结底层网络以在 32GB V100 上开到 `batch_size=32`，只解冻顶层 3 个 SigLIP 视觉块、`vlm.connector`、顶层 4 个 VLM 文本层与全部 `lm_expert`；同时把 DataLoader 改成 `persistent_workers=True, prefetch_factor=4, num_workers=10`，防止 PyAV 解码 H.264 视频时 GPU 空等。

**V5 运行命令**：
```bash
# 在 g1 (V100) 上运行：采集 2000 局 -> 从 smolvla_base 训练 40000 步 -> 20 局闭环评测
ssh g1 "cd ~/so101_sim2real && bash run_v5.sh > v5_pipeline.log 2>&1"
```

---

## 6. 第四步：模型评估门禁

**血泪原则：绝不能“只看 Loss”或“只看 MuJoCo 分数”就上真机。** 每训完一个模型，必须按顺序过三道门禁：

### 6.1 门禁一：开环 MAE 与“涂黑相机盲测”（`eval_openloop.py`）
```bash
python eval_openloop.py \
  --dataset-root data/lerobot_so101_fulltable_v5 \
  --checkpoints-root outputs/smolvla_so101_fulltable_v5/checkpoints \
  --sweep-checkpoints --num-samples 80
```
除了看 `mean_flow_loss` 和 50 步关节误差外，重点盯紧 **`visual_sensitivity_deg`**：脚本会把两路相机全换成 `-1.0`（全黑图）再对比预测输出。如果差异 `< 2°`，说明模型又退化成背轨迹了，直接作废；正常视觉接地模型应有 `> 10°` 的敏感度。
*(代码细节：评估时向 `pre()` 传 `(50, 6)` 真值动作块必须先 `.unsqueeze(0)` 成 `(1, 50, 6)`，否则 LeRobot 会把 `50` 当成 batch size 报错。)*

### 6.2 门禁二：MuJoCo 物理闭环（`eval_sim.py`）
```bash
MUJOCO_GL=egl python eval_sim.py \
  --backend pt --device cuda \
  --checkpoint outputs/smolvla_so101_fulltable_v5/checkpoints/last/pretrained_model \
  --mode snack --n 50 --action-horizon 38 --max-steps 380
```
注意：`--action-horizon` 必须结合模型动作时间尺度设置（V3/V4/V5 用 `35~38`，用 `15` 会导致刚到物体上方就提前重规划悬停死锁；`max-steps` 须 `>= 380` 给足多块执行时间）。同分布仿真合格线建议 `>= 80%~85%`。

### 6.3 门禁三（V4 教训新增）：真机静态图片多阶段门禁
不能只把真机首帧喂进去看 `t=38` 落点就完事！必须取保存好的真机图（`calib/live_check_v4/real_env_0.png` + `real_wrist_0.png`），测试三个模拟状态：
1. **`home` 帧落点投影**：将预测动作跑 FK 投影回 `real_env_0.png`，确认指尖对齐零食且手指近垂直（`|fdir_x| <= 0.12`）；
2. **`tabletop_open`（`rg = +10°` 在桌面）**：确认闭爪后不会在块尾立刻回弹张开；
3. **`closed_lifted`（`rg = -35°` 离桌 8cm，搭配中性灰图和 `sim_w_hold` 交叉换图）**：确认模型持物后直接向真实盒子一侧摆动 `pan`，不会触发误松爪。

---

## 7. 第五步：导出 MLX 与 30Hz 异步真机控制

### 7.1 跨机传输提速与混合精度 MLX 导出（`export_to_mlx.py`）
1. **传输优化**：训练保存的 `model.safetensors` 为 `fp32`（`~1.7 GB`），在弱网 SSH 下先在 `g1` 上转成 `bfloat16`（`~900 MB`），再用 `rsync -avz --partial --progress` 拉回 Mac。
2. **混合精度导出**：在 Mac 上执行 `export_to_mlx.py` 时，VLM 主干与偶层转 `bfloat16`，但以下对流匹配积分敏感的层**必须保留 `float32`**，否则动作发散：
   - `state_proj`, `action_in_proj`, `action_out_proj`, `action_time_mlp_in/out`
   - 动作专家所有**奇数层**（Cross-Attention 层）的 `self_attn.k_proj` 和 `v_proj`
3. **两处致命预处理对齐**：
   - **指令末尾换行符 `"\n"`**：LeRobot 分词器会自动在 prompt 末尾加 `"\n"`（token `198`），MLX 运行时若忘加 `\n` 会导致整句 token 错位；
   - **严格 `align_corners=False` 双线性缩放**：`mlx_runtime/smolvla_mlx.py` 手写了浮点级 `F.interpolate(..., mode="bilinear", align_corners=False)` + 左上角零填充（见 `resize_with_pad`）。千万别偷懒用 `PIL.Image.resize()`，其抗锯齿滤波与 `uint8` 量化会让真实带纹理图像的余弦相似度掉出 `0.999`。

```bash
cd /Users/dawn/so101_sim2real
/Users/dawn/miniconda3/envs/edp/bin/python export_to_mlx.py \
  --checkpoint /Users/dawn/models/smolvla_so101_fulltable_v5_bf16 \
  --output-dir /Users/dawn/models/smolvla_so101_mlx_v5 \
  --verify
```
必须看到 `Parity check PASSED (cosine_similarity > 0.999)` 且在本地跑通 `eval_sim.py --backend mlx` 才可接真机。

### 7.2 `transformers 4.57.6` vs `5.x / mlx-vlm` 视觉位置编码隐藏深坑
这是整个项目最隐蔽的跨端 Bug：
- V100（`transformers 4.57.6`）在 `SmolVLMVisionEmbeddings` 中对 patch 索引计算 `(idx / nps) * (1 - 1e-6)` 后做 `bucketize`，32 个 patch 会生成 `[0, 0, 1, ..., 30]`；
- Mac 本地 `transformers 5.20.2` 改成了 `clamp(..., max=1-1e-6)`，而 `mlx-vlm` 直接生成 `arange(32)`（`[0, 1, ..., 31]`）。
- **后果**：32 个格子里有 31 个位置编码偏移 `+1`，导致相同权重导出成 MLX 后闭环成功率从 `90%` 腰斩到 `50%`！
- **修复**：在 `so101_adapter.py`（`_patch_vision_embeddings_457`）和 `mlx_runtime/smolvla_mlx.py`（`_patch_vision_pos_ids_457`）中统一把位置编码补丁回 `4.57.6` 逻辑。**注意在 Python/MLX 里重写 `__call__` 必须打在类对象 `type(emb_mod).__call__` 上，不能只赋值给实例属性**（Python 特殊方法查找会跳过实例 `__dict__`）。

### 7.3 30Hz 异步控制环与五大真机保护机制（`infer_mac_mlx.py`）
Mac mini 4 跑一次 50 步双相机 MLX 推理耗时约 `320~390 ms`（约 10~12 帧），主线程用 30Hz 消费动作队列，后台线程异步推理，关键机制如下：

1. **同步重规划（`--buffer-low 0` + `--chunk-steps 38`）**：
   - 切忌把 `--buffer-low` 设成 `12~14` 提前后台抢跑！在抓取瞬间的 `0.35s` 延迟里，后台拍到的是“爪还没闭紧”的旧画面，切入新 chunk 会直接指令张爪放飞零食。改用 `--buffer-low 0` 等待上一块按 `--chunk-steps 38`（避开 V4/V5 末尾过渡步）执行完再用最新鲜观测重规划，配合 `--blend-steps 4` 块间余弦淡入淡出消除瞬移，控制帧均耗仅 `~36 ms`（含串口读写）。
2. **平滑速度限幅（`--max-step-deg 5.5 --ema-alpha 0.12`）**：
   - 不可设得过慢（曾试过 `3.2° + ema 0.4` 导致实际速度上限只有 `1.92°/tick`，比仿真 `3.3°/tick` 慢一倍，甩盒总少走 2 cm）。
3. **4 号舵机防撞硬限位与高盒越壁（`--min-place-z-cm 18.4` + `wrist_flex <= 88°`）**：
   - V3/V4 早期为了越过 13cm 高盒壁把 `min_place_z` 抬到 `19.5 cm` 以上，导致 IK 把 `wrist_flex` 推到 `100°` 机械硬限位顶死，4 号舵机瞬间飙到 `94°C`；现通过 `np.clip(wrist_flex, -92°, 88°)` 硬截断结合 `18.4 cm` 放料高度，既不撞盒壁又安全降温。
4. **双次读取温度校验 + 试次间自动退力散热（`--max-temp-c 62.0`）**：
   - `pysoarm` 默认每 `0.5s` 增量轮询一次总线寄存器，若缩短轮询周期会在半双工串口引发偶发单字节噪声毛刺（如单帧读出 `122°C` 或 `150°C` 导致误停机）。现在一旦读到超温，必须立刻调一次 `arm.read_temps_c()` 连续两次确认才拉断力矩；每局结束若温度超标则自动 `disable_torque()` 等待冷却。
   - 同时加入 `[Auto Stop]`：一旦监测到在高空 `|y| >= 0.155 m, z >= 0.12 m` 上方已连续持物并重新张爪 `>= -10°`，过 24 帧自动结束本局，避免机械臂持续在盒子上方顶住限位发热。
5. **6 号舵机“先全速闭合 + 稳态柔性保压”（解决 V5 抓后 1.35 秒掉线问题）**：
   - **背景**：`pysoarm` 会给 6 号夹爪写 `max_torque_limit=500, protection_current=250, overload_torque=25`。当零食卡在 `-52°` 而命令一直发 `-58°` 时，持续 `6°` 堵转误差会在 ~40 步（1.35 秒）触发 STS3215 内部过载位 `status=0x20`，而 `pysoarm` 的 `ScsBus.sync_read()` 会把任何 `status != 0` 掩盖成 `"No reply from motor(s) [6]"` 并触发看门狗断电。
   - **正确解法（绝不可用早期的全程 `rg - 10°` 节流或机械锁死）**：
     - 闭合途中（以及 `rg > -40°`）全速下发目标 `--real-grip-min-deg -56`；
     - 只有当真爪已经越过 `-40°` 且连续 12 帧行程变化 `<= 1.2°`（说明已经咬死零食）或读数电流 `>= 160` 时，才把稳态目标收紧到 `max(tgt_grip_deg, rg - 2.5°)`（留 `2.5°` 紧捏余量而不打满堵转电流）。

**V5 真机一键执行命令**：
```bash
cd /Users/dawn/so101_sim2real
/Users/dawn/miniconda3/envs/edp/bin/python infer_mac_mlx.py \
  --mlx-dir /Users/dawn/models/smolvla_so101_mlx_v5 \
  --env-cam 0 --wrist-cam 1 \
  --task "pick up the snack and place it in the box" \
  --auto-home --num-trials 10 --real-grip-min-deg -56 \
  --save-frames calib/live_check_v5
```

---

## 8. 附：为什么放弃了纯仿真 Residual SAC？

我们在 V3 阶段（真机 40% 时）曾经尝试过用 `residual_rl_env.py` + `train_residual_sac.py` 在 MuJoCo 里冻结 VLA 底座、训练轻量 DrQ 风格 Residual SAC（动作修正限幅在臂关节 `±6°`、夹爪 `±18°`，`target_entropy=-4.5`、`min_log_alpha=log(0.015)` 防熵坍缩），最终 `residual_sac_v2` 在仿真把成功率拉到了 **85%–100%**，但拉回真机实测反而从 `40%` 暴跌到 **`20%`（1/5）**：
1. **同分布域差放大器**：SAC 是在纯 MuJoCo 图像上拿稀疏/塑形奖励训出来的，它把仿真像素里的“特定闭合边缘阴影”记成了强策略特征；面对真机包装和光线，它在第 0 步就输出错误偏置，反而把原本快对准的手拉偏或提前闭爪。
2. **破坏 30Hz 实时性**：每次叠加一个 PyTorch CPU CNN 前向，让 Mac 控制环耗时从 `~36 ms` 翻倍到 `~66 ms`（掉帧到 15Hz）。
3. **结论**：对于桌面视觉抓放任务，**把仿真底层数据（无 `recover_reopen`、真相机标定、合理纹理）做好 + 如需冲刺 90%+ 再补 20~40 条真机 SFT 混合微调**，远比纯仿真 RL 更稳、延迟更低。

---

## 9. 真机排障速查清单

| 真机异常现象 | 第一排查方向 | 对应修复开关 / 参数 |
| :--- | :--- | :--- |
| 抓到后抬到半空张爪把零食扔掉 | 训练数据是否残留了 `recover_reopen`，或 `--buffer-low > 0` 抢跑 | 1. 采集脚本 `miss_recovery` 必须为 0%；<br>2. 推理固定 `--buffer-low 0` |
| 抓住了且抬起 1 秒多，突然报错 `No reply from motor(s) [6]` 断电 | 6 号舵机堵转超 1.35 秒触发过载 `status=0x20` | 更新 `infer_mac_mlx.py` 稳态 `rg - 2.5°` 保压补丁，夹爪下限用 `-56°` 勿盲目拉满 `-62°` |
| 下夹爪顶到零食正中间往底座推 | 模型训练前倾过大（>12°），两指高度差超过 2cm | 检查模型 raw FK 投影；如确实前倾可开启 `--hook-tilt -0.08 --grasp-radial-trim-cm -0.8`，否则务必关闭（`1.0 / 0.0`） |
| 机械臂在盒子上方往下钻或撞坏盒子 | `min_place_z` 过低，或 4 号舵机顶到 100° 硬限位过热 | 保持 `--min-place-z-cm 18.4` + `wrist_flex <= 88°` 限位 |
| 机械臂运动一顿一顿 / 瞬移 | Chunk 切换无平滑 | 保持 `--blend-steps 4~6`、`--ema-alpha 0.12` |
| 偶尔一帧报 `Motor hit 122°C` 突然停机 | 半双工串口高频率读取单字节误码 | 保持 `pysoarm` 默认 `health_period_s=0.5` 并用两次 `read_temps_c()` 确认 |
| 加载模型报 `HFValidationError` | JSON 里残留了服务器 `/home/ubuntu/...` 路径 | 统一用 `load_local_smolvla_policy()` 或调用 `sanitize_saved_checkpoints()` |
| 本地 MLX 仿真成功率比 V100 低了一半 | `transformers` 版本不匹配或图像缩放用了 `PIL` | 核对 `_patch_vision_pos_ids_457`（`4.57.6` 位置编码）及浮点双线性 `resize_with_pad` |

---

## 10. 附：可直接用于求职的简历项目经验模板

以下提供 **精简强冲击版（适合放一页简历）** 与 **完整工程深度版（适合技术向/具身智能算法岗投递）** 两个版本，数字和模块均来自本项目的真实工程产出，可根据目标岗位微调关键词：

### 版本 A：具身智能 / VLA 算法与 Sim-to-Real 工程（完整深度版，推荐）

**基于 MuJoCo 与 SmolVLA 的桌面双目机械臂零样本 Sim-to-Real 抓取系统** | 独立主导全栈开发（仿真建模 · 模型训练 · 端侧部署）
*技术栈：MuJoCo (MJCF/EGL)、LeRobot v3、SmolVLA (VLM + Flow-Matching)、PyTorch (V100 FP16 AMP)、Apple Silicon MLX、PySoArm / Feetech STS3215*

- **系统架构与运动学对齐**：摒弃非标简化连杆，基于官方 SO-101 CAD STL 网格与单动爪铰链构建高保真双相机 MuJoCo 仿真场景（`front` + `wrist`）；通过历史遥操作真机帧正向运动学反解校准基座物理桌面高差（`+2.4 cm`）及双指尖中点 5-DoF L-BFGS-B 数值逆运动学（IK），消除模型关节符号、单动爪偏置与广角裁切视场角（`fovy=48°`）的几何域差。
- **大规模域随机化与流式数据管线**：设计无先验中立待命位与全桌面独立解耦随机摆放策略（覆盖 `±90°` 朝向、薄片物体与 50/50 左右侧放盒），并基于内存 H.264 流式编码（`streaming_encoding=True`）直接生成 2000+ 局 LeRobot v3 多模态数据集（5x 采集提速）；通过程序化贴图生成、软阴影及多视角位姿抖动增强真实包装与桌面特征迁移，并在 V5 彻底移除会诱发腕摄域差误触发的仿真恢复分支（解决真机抓取后误张爪痛点）。
- **V100 离线微调与视觉接地防退化优化**：解决 Volta 架构（`sm_70`）无原生 `bf16` 及 `cuDNN` 版本冲突下的 FP32 主权重 + FP16 AMP 混合精度稳定训练；剔除破坏像素-空间标定的 `RandomAffine` 增强，引入状态高斯噪声与 `20%` 状态随机 Dropout 配合 Top-K SigLIP 视觉编码器与 VLM 层局部解冻，彻底根治模仿学习“本体感觉背轨迹”捷径（视觉敏感度从 `1.04°` 提升至 `>10°`，仿真闭环成功率由初版跨端错位后的 `40%` 提升至 `85%–95%`）。
- **跨端一致性校验与端侧 30Hz 异步真机部署**：定位并修复 `transformers 4.57.x` 与 `5.x / mlx-vlm` 间视觉位置编码 `position_ids` 偏移及双线性插值内核差异，将 V100 权重混合量化导出为 `906 MB` Apple Silicon MLX 推理包（动作块余弦相似度 `>0.9999`）；设计双线程异步 30Hz 控制环，引入余弦块间平滑、双次总线温控防毛刺校验、4 号舵机防顶限位保护及 6 号夹爪舵机“全速闭合 + 稳态 `2.5°` 柔性保压”防过载掉线机制，在 Mac mini 4 上实现 `~36 ms/step` 稳定实时闭环控制。

---

### 版本 B：精简通用版（3–4 行，适合空间紧凑的简历）

**SO-101 机械臂 VLA 零样本 Sim-to-Real 视觉抓取系统** | 项目负责人
- **高精度仿真与域随机化数据闭环**：基于官方 CAD 网格搭建 MuJoCo 双相机（环境+腕部）仿真环境，通过真实遥操作 FK 反推校准 `z_table` 与单动爪中点 IK，利用内存 H.264 流式管线生成 2000+ 局全桌面随机化及程序化纹理的 LeRobot v3 数据集，替代高成本真机遥操作采集。
- **VLA 训练防退化与跨平台加速部署**：在 V100 上通过剔除空间破坏型 `RandomAffine`、注入状态 Dropout 与顶层视觉微调解决本体感觉捷径问题，仿真闭环成功率达 `85%–95%`；解决跨版本视觉位置编码与插值对齐问题并量化导出 `906 MB` Mac MLX 推理包（余弦相似度 `>0.999`），结合异步 chunk 重规划与舵机防堵转/温控保护在 Mac mini 4 实现 30Hz 真机实时控制。
