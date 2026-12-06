# LucidChaos (清醒混沌)

> **在狂乱混沌的梦境中，保持绝对清醒的执掌者。**  
> 《卡厄思梦境》（Chaos Zero Nightmare）PC 端原生自动化助手 · 内置 **AlphaChaos v3** 强化学习宏决策引擎。

<p align="center">
  <b>纯原生 Python 轻量架构 · AlphaChaos v3 PPO 宏决策 (0.4ms 纯 NumPy 推理) · 多模态视觉路由 · Fluent Design 客户端</b>
</p>

---

## ✨ v0.2.0 核心亮点

- **🧠 AlphaChaos v3 强化学习宏决策引擎**（`lucid_chaos/rl/`）：
  - 基于 16 维掩码动作空间的 Masked PPO 模型，在 LV.110+ 银河系灾害模拟环境中经 179 万步域随机化训练，500 局未见种子胜率 **76.4%**（对比校准后启发式基线 26.2%，**2.9× 提升**）、存档毕业分 **35.8 (+38%)**。
  - 内置零 PyTorch 依赖的纯 NumPy 权重（`rl_macro_v3.npz`，仅 232 KB，CPU 单次推理 **< 0.4ms**），实时赋能**肉鸽选路、德朗商店购装/删牌、三角色装备分配、篝火区灵光/休息决策**。
- **🔁 单局 / 循环上限控制（`run_control`）**：
  - 支持在 GUI「策略配置」或 `config.json` 中一键切换 **`非循环模式（单局打完自动停止）`** 与 **`循环模式（上限 5 / 10 / 20 / 50 / 无限局）`**，打完结算/治疗后安全退出，绝不误开下一局。
- **🎯 银河系灾害（雪上凝結）与全模式覆盖**：
  - 一键清日常（庭院咖啡、政策审批、角色外出 3/3、模拟清体力与领奖，严禁消耗水晶补体）、银河系灾害、零号系统、主线推进、虚拟战术模拟、超空间流域、刷材料、纯迷宫爬塔。
- **🔥 真机高频场景专项突破**：
  - **篝火区金色灵光气泡**：HSV 视觉精准识别角色头顶免费金色发光卡牌气泡，最高优先级触发「靈光一閃」。
  - **豪华宝物库（3 宝箱）**：优先发送官方快捷键 `F1 / F2 / F3` 连续开箱，兜底点击上方交互气泡。
  - **装备槽位双保险识别**：主词条锁定（`攻擊力`→武器、`防禦力`→防具、`HP`→饰品）+ 外框发光检测 + `推薦` 模糊识别，严守补齐空槽与保护主 C 毕业装原则。
  - **转换卡牌与中立卡过滤**：遇到「欲轉換的卡牌」及职业受限中立卡自动按 `F1` 跳过，防止污染卡组。

---

## 💡 设计理念：原生轻量自研架构（Zero-Framework）

本项目**完全没有引入任何第三方自动化黑盒框架**（无 OneDragon / ok-framework / MAA / Airtest 等沉重依赖），所有核心链路均为原生纯 Python 精准实现：

- **底层后台捕获**：纯 Windows 原生 Win32 API (`win32gui`, `win32ui`, `ctypes`, GDI `PrintWindow` / `BitBlt`)，毫秒级后台位图流，不干扰前台工作。
- **底层后台输入**：纯 Win32 `PostMessage` / `SendMessage` 后台键鼠驱动，严格贴合游戏官方快捷键（`F1/F2/F3` 交互、数字键选牌、`ENTER` 确认、`E` 回合结束、`SPACE` 对白、`ESC` 取消）。
- **多模态视觉引擎**：轻量级 `RapidOCR (ONNXRuntime)` + `OpenCV` 原生 HSV 颜色通道与形状特征，配合实时透明悬浮锚框蒙版（Screen Overlay）。
- **场景路由与容错**：自研轻量 FSM + 场景池动态打分 (`ScenePoolClassifier`) + L1 组合文字锁定 + `ActionLadder` 递进容错 + `StuckGuard` 四级卡死自救守卫。
- **离线回归验证体系**：内置 **30 组真实真机冻结场景夹具**，改完代码无需开游戏即可秒级全量回归自检。

---

## 🚀 快速开始

### 方式一：直接下载便携版 EXE（推荐）
前往 [GitHub Releases](https://github.com/kirigayakazima/LucidChaos/releases) 下载最新版 `LucidChaos-v0.2.0-windows-x64.zip`，解压后直接双击 **`LucidChaos.exe`** 即可使用（免装 Python 与 PyTorch，已内置 AlphaChaos v3 权重与完整监控看板）。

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
   - **实时状态监控**：动态展示当前识别场景、运行时间、执行步数与富文本决策日志流（含 AlphaChaos PPO 胜率估值 `V` 与动作概率）。
2. **策略配置 (Settings)**
   - 支持实时切换 8 大运行模式、**肉鸽单局/循环局数上限**、悬浮锚框开关、日常清体力项、构筑词条偏好与安全护栏，修改后自动热同步至 `config.json`。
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
│   ├── logic/             # 业务决策引擎 (NodeDecisionEngine, BattleManager, PathPlanner, EconomyPlanner, Daily/Trial/Farm Runners)
│   ├── rl/                # AlphaChaos 强化学习模块 (ChaosMacroEnv, PPO, Colab 训练脚本, 纯 NumPy 推理桥 & v3 权重)
│   ├── router/            # 场景池评估器与 L1 文字锁定路由 (SceneRouter, ScenePool, Evaluators)
│   ├── state/             # 画面观察者与状态定义 (ScreenObserver, GameState)
│   ├── ui/                # Fluent Design 桌面控制台 (PySide6 + QFluentWidgets)
│   └── tests/             # 离线回归测试套件与 30 组真实真机夹具库
├── run_gui.py             # GUI 主启动入口
├── build_portable.py      # 本地便携版 EXE 打包脚本
├── LucidChaos.spec        # PyInstaller 打包配置
├── start_gui.bat          # Windows 一键启动脚本
├── requirements.txt       # 依赖清单
└── README.md              # 项目说明文档
```

---

## 🛡️ 离线回归自测

修改任何识别规则或决策逻辑后，可直接运行离线全量回归测试（当前 **30 / 30 PASS**）：

```bash
# 跑全量 30 组真实场景回归测试
python -m lucid_chaos.tests.regress

# 跑单项夹具测试（例如豪华宝物库 / 转换卡牌）
python -m lucid_chaos.tests.regress treasure_vault_f123
python -m lucid_chaos.tests.regress card_convert_select
```
