# LucidChaos (清醒混沌)

> **在狂乱混沌的梦境中，保持绝对清醒的执掌者。**  
> 《卡厄思梦境》（Chaos Zero Nightmare）PC 端原生自动化助手 · 内置 **AlphaChaos v5** 7 阶段强化学习与全图 DAG 全局寻路引擎。

<p align="center">
  <b>纯原生 Python 轻量架构 · AlphaChaos v5 全流程 Masked PPO (< 1ms 纯 NumPy 推理) · 全图 DAG Bellman 寻路 · 41 角色动态毕业配装 · Fluent Design 客户端</b>
</p>

---

## ✨ v0.2.7 核心亮点

- **🧠 AlphaChaos v5 全流程 7 阶段强化学习 + 单源状态机（`ChaosRunState`）**：
  - 构建模拟器与真机共享的单源状态机 `lucid_chaos/rl/run_state.py`，实时同步 3×3 装备阶位、三名角色记忆值（`X/140pt`）、金币、删牌/复制/灵光/神闪次数。
  - 基于 64 维状态编码与 16 维 FSM 硬掩码动作空间，覆盖**肉鸽选路、德朗商店购装/删牌、装备分配/提炼、篝火休整/灵光、开局命运/事件 3 选 1、删/复/闪选人、灵光/选牌 3 选 1** 全 7 个决策阶段。
  - 在域随机化高难环境中经 **172 万步** Colab T4 训练后，评估胜率达 **92.8%**（对比启发式基线 14.0%，**6.6× 提升**）、平均存档毕业分 **60.39（+128.8%）**、平均总回报 **+12.32**；内置零 PyTorch 依赖的纯 NumPy 权重（`rl_macro_v5.npz`，CPU 单次推理 **< 1ms**）。
- **🗺️ 全屏小地图 DAG 扫图与 Bellman 全局最优寻路（`full_map_dag.py`）**：
  - 每幕分岔时自动按 `M` 展开可拖拽小地图、轻滑右扫拼接整幕 **5 行 × N 列至 BOSS** 完整有向无环图，精确区分常规战、混沌紫火战、精英、问号事件、篝火、篝火商店与传送锚点。
  - 结合实时血线、金币与删牌进度执行逆向 **Bellman 动态规划 + AlphaChaos v5 PPO** 联合选路，从整局视角规划直达 Boss 的最高价值路径。
- **👥 全服 41 位战斗员智能配队与毕业词条系统（`roster_db.py`）**：
  - 内置国际/繁中服 41 位战斗员档案与专属卡牌/毕业装词条，支持**局内自动识别现役阵容（`auto`）**与 **GUI 下拉框自定义 1/2/3 号位队伍**，动态合成灵光一闪与商店/掉落装备偏好权重。
- **🛡️ 商店买卡硬门禁 & 真机高频护栏**：
  - **16:9 活动视口自动去黑边 & 多屏异构 DPI 对齐**：在底层 `window / capture / input / overlay` 启用 `Per-Monitor DPI V2` 并自动裁除 16:10 / 21:9 上下/左右黑边，结合 Win32 `SetWindowPos` 物理坐标同步，彻底消除多屏缩放与黑边导致的锚框和点击偏移。
  - **商店卡片零误购门禁**：前置拦截 `購買卡牌` 预览页（点左侧 `取消` + `ESC` 退出，严禁中立卡跳过坐标踩中橙色 `購買`）、货架整列卡牌词条硬过滤、关闭弹窗防误点 1 号货架、L1 防 `移除卡牌` 劫持开局命运/灵光选择。
  - **多角色记忆上限与特殊交互**：精确解析 `X/140pt` 并屏蔽满记忆角色（支持卡组页下滑切换 2/3 号位、装备页 `提煉 +60g` 脱困）、篝火金色灵光气泡、宝物库 `F1/F2/F3` 开箱、记忆尽头二选一 BOSS 自动选择，以及 `run_control` 单局/循环局数控制。

---

## 💡 设计理念：原生轻量自研架构（Zero-Framework）

本项目**完全没有引入任何第三方自动化黑盒框架**（无 OneDragon / ok-framework / MAA / Airtest 等沉重依赖），所有核心链路均为原生纯 Python 精准实现：

- **底层后台捕获**：纯 Windows 原生 Win32 API (`win32gui`, `win32ui`, `ctypes`, GDI `PrintWindow` / `BitBlt`)，毫秒级后台位图流，不干扰前台工作。
- **底层后台输入**：纯 Win32 `PostMessage` / `SendMessage` 后台键鼠驱动，严格贴合游戏官方快捷键（`M` 小地图、`F1/F2/F3` 交互、数字键选牌、`ENTER` 确认、`E` 回合结束、`SPACE` 对白、`ESC` 取消）。
- **多模态视觉引擎**：纯 ONNX `YOLO11n` 双路视觉（14 类场景分类 + 8 类 UI 检测框，含整帧指纹缓存）+ 轻量级 `RapidOCR (ONNXRuntime)` + `OpenCV` 原生 HSV/拓扑检测，配合 `PrintWindow` 抗遮挡后台截图与实时透明悬浮锚框蒙版（Screen Overlay）。
- **场景路由与容错**：自研轻量 FSM + 场景池动态打分 (`ScenePoolClassifier`) + L1 组合文字锁定 + 战术连携智能出牌 (`CombatPlanner`) + `ActionLadder` 递进容错 + `StuckGuard` 四级卡死自救守卫。
- **离线回归验证体系**：内置 **88 项实机帧离线回归与单元自检用例**，改完代码无需开游戏即可秒级全量回归自检。

---

## 🚀 快速开始

### 方式一：直接下载便携版 EXE（推荐）
前往 [GitHub Releases](https://github.com/kirigayakazima/LucidChaos/releases) 下载最新版 `LucidChaos-v0.2.7-windows-x64.zip`，解压后直接双击 **`LucidChaos.exe`** 即可使用（免装 Python 与 PyTorch，已内置纯 ONNX YOLO11n 双模型、AlphaChaos 纯 NumPy 权重与完整监控看板）。

### 方式二：源码运行
确保已安装 Python 3.10+：
```bash
pip install -r requirements.txt
```
- 双击根目录 **`start_gui.bat`**，或命令行执行：
```bash
python run_gui.py
```
- 无头命令行模式：
```bash
python -m lucid_chaos.main
```

---

## 🎨 客户端监控看板与核心功能

1. **控制看板 (Home Dashboard)**
   - **一键启停**：全局快捷键 **`F8` 启动** / **`F9` 紧急停止**。
   - **实时状态监控**：动态展示当前识别场景、运行时间、执行步数与决策日志流（含全图 DAG 路线、状态机记忆/装备摘要与 AlphaChaos v5 PPO 动作概率）。
2. **策略配置 (Settings)**
   - 支持实时切换 8 大运行模式、**肉鸽单局/循环局数上限**、**41 角色自定义 1/2/3 号位配队或自动识别**、悬浮锚框开关、日常清体力项、构筑词条偏好与安全护栏，修改后自动热同步至 `config.json`。
3. **视觉调试工具箱 (Toolbox)**
   - 实时检测游戏窗口句柄 (HWND)、客户区分辨率，支持一键截取新场景与图标模板。
4. **本地打包构建**
   ```bash
   python build_portable.py
   ```
   自动调用 `LucidChaos.spec` 生成 `dist/LucidChaos/LucidChaos.exe` 与便携压缩包。

---

## 📁 目录结构

```text
├── lucid_chaos/
│   ├── core/              # 视觉与系统底座 (VisionService, Features, Win32 Capture/Input, Overlay, StuckGuard)
│   ├── fsm/               # 状态机引擎与局数控制编排器 (ChaosOrchestrator, FSMContext)
│   ├── logic/             # 业务决策引擎 (NodeDecisionEngine, BattleManager, PathPlanner, full_map_dag, roster_db, EconomyPlanner, Daily/Trial/Farm Runners)
│   ├── rl/                # AlphaChaos v5 强化学习模块 (ChaosRunState, ChaosMacroEnv, PPO, Colab 训练脚本, 纯 NumPy 推理桥 & v5 权重)
│   ├── router/            # 场景池评估器与 L1 文字锁定路由 (SceneRouter, ScenePool, Evaluators)
│   ├── state/             # 画面观察者与状态定义 (ScreenObserver, GameState)
│   ├── ui/                # Fluent Design 桌面控制台 (PySide6 + QFluentWidgets)
│   └── tests/             # 36 项离线回归测试套件与真实真机夹具库
├── run_gui.py             # GUI 主启动入口
├── build_portable.py      # 本地便携版 EXE 打包脚本
├── LucidChaos.spec        # PyInstaller 打包配置
├── start_gui.bat          # Windows 一键启动脚本
├── requirements.txt       # 依赖清单
└── README.md              # 项目说明文档
```

---

## 🛡️ 离线回归自测

修改任何识别规则或决策逻辑后，可直接运行离线全量回归测试（当前 **36 / 36 PASS**）：

```bash
# 跑全量 36 项离线回归与单元测试
python -m lucid_chaos.tests.regress

# 跑单项夹具测试（例如商店买卡门禁 / 豪华宝物库 / 转换卡牌）
python -m lucid_chaos.tests.regress shop_buy_card_gate
python -m lucid_chaos.tests.regress treasure_vault_f123
python -m lucid_chaos.tests.regress card_convert_select
```
