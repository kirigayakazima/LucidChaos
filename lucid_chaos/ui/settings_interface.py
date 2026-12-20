"""
Settings Interface (策略配置界面) for ChaosBot.
Provides visual controls using SettingCard + ComboBox/SwitchButton to adjust config.json.
"""

import json
from pathlib import Path
from typing import Dict, Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QWidget, QVBoxLayout
from qfluentwidgets import (
    ScrollArea, ExpandLayout, SettingCardGroup, SettingCard,
    ComboBox, SwitchButton, PrimaryPushButton, InfoBar,
    InfoBarPosition, FluentIcon as FIF, TitleLabel, CaptionLabel
)

from ..logic.daily_runner import SIM_CATEGORIES
from ..logic.target_manager import BUILD_PRESETS

MODE_OPTIONS = [
    ("daily", "一键清日常 (方舟都市 + 模擬清体力 + 领奖)"),
    ("material_farm", "刷材料 · 模擬戰鬥訓練 (潛力正義/升階/記憶碎片)"),
    ("virtual_tactical", "活动 · 虚拟战术模拟 (全角色体验 + 自动领奖)"),
    ("hyperspace_basin", "月活动 · 超空间流域 (次元黄昏全自动)"),
    ("galaxy_disaster", "银河系灾害 (雪上凝结 + 活动卡厄思)"),
    ("system_zero", "零号系统 (法典自选 + 纯事件刷取)"),
    ("main_story", "主线推进 (剧情+关卡+全自动探索)"),
    ("labyrinth", "纯迷宫肉鸽爬塔 (无限循环选路)"),
]

class SettingsInterface(ScrollArea):
    """Configuration Page with QFluentWidgets SettingCards."""
    config_saved = Signal(dict)

    def __init__(self, config_path: str, parent=None):
        super().__init__(parent)
        self.setObjectName("SettingsInterface")
        self.config_path = config_path
        self.config_data = self._load_config()

        self.scroll_widget = QWidget()
        self.expand_layout = ExpandLayout(self.scroll_widget)
        self.setWidget(self.scroll_widget)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self._init_ui()

    def _load_config(self) -> dict:
        p = Path(self.config_path)
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save_config(self, show_toast: bool = True):
        p = Path(self.config_path)
        try:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(self.config_data, f, ensure_ascii=False, indent=2)
            if show_toast:
                InfoBar.success(
                    title="保存成功",
                    content="配置已成功写入 config.json！",
                    parent=self.window(),
                    position=InfoBarPosition.TOP_RIGHT,
                    duration=2000
                )
            self.config_saved.emit(self.config_data)
        except Exception as e:
            if show_toast:
                InfoBar.error(
                    title="保存失败",
                    content=f"写入配置文件失败: {e}",
                    parent=self.window(),
                    position=InfoBarPosition.TOP_RIGHT,
                    duration=3000
                )

    def _init_ui(self):
        self.expand_layout.setContentsMargins(32, 24, 32, 24)
        self.expand_layout.setSpacing(20)

        # Title
        title_container = QWidget(self.scroll_widget)
        title_box = QVBoxLayout(title_container)
        title_box.setContentsMargins(0, 0, 0, 0)
        title_box.setSpacing(4)
        title_lbl = TitleLabel("策略配置", title_container)
        sub_lbl = CaptionLabel("实时调整自动化策略、战斗规则与视觉参数，保存后即刻生效", title_container)
        sub_lbl.setTextColor("#777777", "#AAAAAA")
        title_box.addWidget(title_lbl)
        title_box.addWidget(sub_lbl)
        self.expand_layout.addWidget(title_container)

        # 1. 运行模式与基础规则
        group_mode = SettingCardGroup("基础与运行模式", self.scroll_widget)

        # 模式切换
        card_mode = SettingCard(FIF.APPLICATION, "运行模式", "选择一键清日常、银河系灾害、零号系统、主线推进或纯迷宫爬塔", group_mode)
        self.combo_mode = ComboBox(card_mode)
        self.combo_mode.addItems([label for _, label in MODE_OPTIONS])
        curr_mode = self.config_data.get("mode", "galaxy_disaster")
        mode_keys = [k for k, _ in MODE_OPTIONS]
        mode_idx = mode_keys.index(curr_mode) if curr_mode in mode_keys else 0
        self.combo_mode.setCurrentIndex(mode_idx)
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        card_mode.hBoxLayout.addWidget(self.combo_mode, 0)
        card_mode.hBoxLayout.addSpacing(16)
        group_mode.addSettingCard(card_mode)

        # 肉鸽局数控制（单局 / 循环上限）
        self._run_ctrl_options = [
            (("single", 1), "非循环模式 · 单局打完自动停止"),
            (("loop", 5), "循环模式 · 最多 5 局"),
            (("loop", 10), "循环模式 · 最多 10 局"),
            (("loop", 20), "循环模式 · 最多 20 局（推荐）"),
            (("loop", 50), "循环模式 · 最多 50 局"),
            (("loop", 0), "循环模式 · 无限循环"),
        ]
        card_run_ctrl = SettingCard(
            FIF.SYNC, "肉鸽局数模式", "控制银河系灾害 / 零号系统 / 迷宫是单局打完退出，还是循环刷取至上限", group_mode
        )
        self.combo_run_ctrl = ComboBox(card_run_ctrl)
        self.combo_run_ctrl.addItems([label for _, label in self._run_ctrl_options])
        rc_cfg = self.config_data.get("run_control", {}) or {}
        cur_rm = str(rc_cfg.get("run_mode", "single")).lower()
        cur_mr = int(rc_cfg.get("max_runs", 20) or 0)
        cur_rc_idx = 0 if cur_rm == "single" else next(
            (i for i, ((rm, mr), _) in enumerate(self._run_ctrl_options) if rm == "loop" and mr == cur_mr),
            3,
        )
        self.combo_run_ctrl.setCurrentIndex(cur_rc_idx)

        def _on_run_ctrl_changed(idx: int):
            rm, mr = self._run_ctrl_options[idx][0]
            rc = self.config_data.setdefault("run_control", {})
            rc["run_mode"] = rm
            if rm == "loop":
                rc["max_runs"] = mr
            self._save_config(show_toast=False)

        self.combo_run_ctrl.currentIndexChanged.connect(_on_run_ctrl_changed)
        card_run_ctrl.hBoxLayout.addWidget(self.combo_run_ctrl, 0)
        card_run_ctrl.hBoxLayout.addSpacing(16)
        group_mode.addSettingCard(card_run_ctrl)

        # 全局悬浮蒙版
        card_overlay = SettingCard(FIF.VIEW, "目标聚焦悬浮蒙版", "在游戏窗口上方实时绘制青色箭头与目标绿色锚框（开发调试建议开启）", group_mode)
        self.switch_overlay = SwitchButton(card_overlay)
        overlay_enabled = self.config_data.get("overlay", {}).get("enabled", True)
        self.switch_overlay.setChecked(overlay_enabled)
        self.switch_overlay.checkedChanged.connect(lambda v: self._set_cfg(["overlay", "enabled"], v))
        card_overlay.hBoxLayout.addWidget(self.switch_overlay, 0)
        card_overlay.hBoxLayout.addSpacing(16)
        group_mode.addSettingCard(card_overlay)

        self.expand_layout.addWidget(group_mode)

        # 1b. 日常任务与清体力配置
        group_daily = SettingCardGroup("日常任务与清体力配置", self.scroll_widget)
        daily_cfg = self.config_data.get("daily", {})

        def _add_daily_switch(icon, title: str, desc: str, key: str, default: bool = True):
            card = SettingCard(icon, title, desc, group_daily)
            sw = SwitchButton(card)
            sw.setChecked(bool(daily_cfg.get(key, default)))
            sw.checkedChanged.connect(lambda v, k=key: self._set_cfg(["daily", k], v))
            card.hBoxLayout.addWidget(sw, 0)
            card.hBoxLayout.addSpacing(16)
            group_daily.addSettingCard(card)
            return sw

        self.switch_daily_coffee = _add_daily_switch(
            FIF.CAFE, "每日咖啡 (庭院咖啡廳)", "体力充裕自动外帶防溢出，体力不足自动內用 (+80)", "do_coffee", True
        )
        self.switch_daily_policy = _add_daily_switch(
            FIF.DOCUMENT, "政策审批 (政策室)", "自动审批全部待批政策并拖拽印章，优先无负面减属性方案", "do_policy", True
        )
        self.switch_daily_outing = _add_daily_switch(
            FIF.HEART, "角色外出 (行政區域 3/3)", "自动识别粉色心形角色气泡，耗尽每日 3/3 次外出邀约", "do_outing", True
        )
        self.switch_daily_stamina = _add_daily_switch(
            FIF.SPEED_HIGH, "启用模擬清体力", "进入模擬 -> 戰鬥訓練，按下方选择类别消耗自然体力", "do_stamina", True
        )

        # 模擬清体力分类
        self._sim_cat_keys = list(SIM_CATEGORIES.keys())
        card_sim_cat = SettingCard(FIF.TILES, "模擬清体力分类", "选择在「戰鬥訓練」中刷取的材料/碎片分类", group_daily)
        self.combo_sim_cat = ComboBox(card_sim_cat)
        self.combo_sim_cat.addItems([SIM_CATEGORIES[k]["label"] for k in self._sim_cat_keys])
        curr_cat = daily_cfg.get("sim_category", "memory")
        if curr_cat not in self._sim_cat_keys:
            curr_cat = "memory"
        self.combo_sim_cat.setCurrentIndex(self._sim_cat_keys.index(curr_cat))
        self.combo_sim_cat.currentIndexChanged.connect(self._on_sim_category_changed)
        card_sim_cat.hBoxLayout.addWidget(self.combo_sim_cat, 0)
        card_sim_cat.hBoxLayout.addSpacing(16)
        group_daily.addSettingCard(card_sim_cat)

        # 目标子副本（与分类联动）
        card_sim_stage = SettingCard(FIF.TAG, "目标子副本", "选择当前分类下要反复自动刷取的具体副本", group_daily)
        self.combo_sim_stage = ComboBox(card_sim_stage)
        self._refresh_sim_stages(curr_cat, daily_cfg.get("sim_stage", ""))
        self.combo_sim_stage.currentIndexChanged.connect(self._on_sim_stage_changed)
        card_sim_stage.hBoxLayout.addWidget(self.combo_sim_stage, 0)
        card_sim_stage.hBoxLayout.addSpacing(16)
        group_daily.addSettingCard(card_sim_stage)

        self.switch_daily_refill = _add_daily_switch(
            FIF.INFO, "体力耗尽自动补体", "默认关闭（仅消耗自然体力）；永久禁止使用第4格水晶，仅限前3格道具", "auto_refill_stamina", False
        )
        self.switch_daily_claim = _add_daily_switch(
            FIF.ACCEPT, "自动领取日常与通行证奖励 (F3 + F2)", "收尾阶段依次打开 F3 當日行程与 F2 通行證并全部領取", "do_claim_rewards", True
        )

        self.expand_layout.addWidget(group_daily)

        # 1b. 活动 · 虚拟战术模拟配置
        group_vt = SettingCardGroup("活动 · 虚拟战术模拟配置", self.scroll_widget)
        vt_cfg = self.config_data.get("virtual_tactical", {}) or {}

        def _add_vt_switch(icon, title: str, desc: str, key: str, default: bool) -> SwitchButton:
            card = SettingCard(icon, title, desc, group_vt)
            sw = SwitchButton(card)
            sw.setChecked(bool(vt_cfg.get(key, default)))
            sw.checkedChanged.connect(lambda v, k=key: self._set_cfg(["virtual_tactical", k], v))
            card.hBoxLayout.addWidget(sw, 0)
            card.hBoxLayout.addSpacing(16)
            group_vt.addSettingCard(card)
            return sw

        self.switch_vt_claim = _add_vt_switch(
            FIF.ACCEPT, "通关后自动领取预览奖励", "每个体验角色胜利返回活动页后自动点击奖励栏并确认领奖", "auto_claim_rewards", True
        )
        self.switch_vt_enhance = _add_vt_switch(
            FIF.FLAG, "体验关卡允许打出强化牌", "开启以兼容角色专属机制（如凝聚/超越时间等强化卡）", "allow_enhance", True
        )

        self.expand_layout.addWidget(group_vt)

        # 1c. 月活动 · 超空间流域配置 (次元黄昏)
        group_hs = SettingCardGroup("月活动 · 超空间流域配置 (次元黄昏)", self.scroll_widget)
        hs_cfg = self.config_data.get("hyperspace_basin", {}) or {}
        effect_items = ["1号效果 (凝聚)", "2号效果 (减益效果)", "3号效果 (生成卡牌)"]

        card_hs_t1 = SettingCard(FIF.TAG, "第1队饰品支援效果", "进入次元黄昏关卡后为第1队自动配置的支援效果 (默认3号)", group_hs)
        self.combo_hs_t1 = ComboBox(card_hs_t1)
        self.combo_hs_t1.addItems(effect_items)
        t1_eff = max(1, min(3, int(hs_cfg.get("team1_effect", 3))))
        self.combo_hs_t1.setCurrentIndex(t1_eff - 1)
        self.combo_hs_t1.currentIndexChanged.connect(lambda idx: self._set_cfg(["hyperspace_basin", "team1_effect"], idx + 1))
        card_hs_t1.hBoxLayout.addWidget(self.combo_hs_t1, 0)
        card_hs_t1.hBoxLayout.addSpacing(16)
        group_hs.addSettingCard(card_hs_t1)

        card_hs_t2 = SettingCard(FIF.TAG, "第2队饰品支援效果", "进入次元黄昏关卡后为第2队自动配置的支援效果 (默认2号)", group_hs)
        self.combo_hs_t2 = ComboBox(card_hs_t2)
        self.combo_hs_t2.addItems(effect_items)
        t2_eff = max(1, min(3, int(hs_cfg.get("team2_effect", 2))))
        self.combo_hs_t2.setCurrentIndex(t2_eff - 1)
        self.combo_hs_t2.currentIndexChanged.connect(lambda idx: self._set_cfg(["hyperspace_basin", "team2_effect"], idx + 1))
        card_hs_t2.hBoxLayout.addWidget(self.combo_hs_t2, 0)
        card_hs_t2.hBoxLayout.addSpacing(16)
        group_hs.addSettingCard(card_hs_t2)

        card_hs_stop = SettingCard(FIF.INFO, "挑战失败自动停止", "若练度不足出现挑戰失敗，确认结算后自动安全停止脚本", group_hs)
        self.switch_hs_stop = SwitchButton(card_hs_stop)
        self.switch_hs_stop.setChecked(bool(hs_cfg.get("stop_on_fail", True)))
        self.switch_hs_stop.checkedChanged.connect(lambda v: self._set_cfg(["hyperspace_basin", "stop_on_fail"], v))
        card_hs_stop.hBoxLayout.addWidget(self.switch_hs_stop, 0)
        card_hs_stop.hBoxLayout.addSpacing(16)
        group_hs.addSettingCard(card_hs_stop)

        self.expand_layout.addWidget(group_hs)

        # 1d. 刷材料 · 模擬戰鬥訓練配置
        group_mat = SettingCardGroup("刷材料 · 模擬戰鬥訓練配置 (支持前3格非水晶补体)", self.scroll_widget)
        mat_cfg = self.config_data.get("material_farm", {}) or {}
        mat_cat_key = str(mat_cfg.get("sim_category", "potential"))
        if mat_cat_key not in self._sim_cat_keys:
            mat_cat_key = "potential"

        card_mat_cat = SettingCard(FIF.TAG, "材料副本大类", "选择【模擬 -> 戰鬥訓練】要刷取的材料分类 (默认潛力材料)", group_mat)
        self.combo_mat_cat = ComboBox(card_mat_cat)
        self.combo_mat_cat.addItems([SIM_CATEGORIES[k]["label"] for k in self._sim_cat_keys])
        self.combo_mat_cat.setCurrentIndex(self._sim_cat_keys.index(mat_cat_key))
        card_mat_cat.hBoxLayout.addWidget(self.combo_mat_cat, 0)
        card_mat_cat.hBoxLayout.addSpacing(16)
        group_mat.addSettingCard(card_mat_cat)

        card_mat_stage = SettingCard(FIF.GAME, "具体材料子关卡", "选择要刷取的目标副本（支援自动下滑选择如潛力材料—正義）", group_mat)
        self.combo_mat_stage = ComboBox(card_mat_stage)
        card_mat_stage.hBoxLayout.addWidget(self.combo_mat_stage, 0)
        card_mat_stage.hBoxLayout.addSpacing(16)
        group_mat.addSettingCard(card_mat_stage)
        self._populate_stage_combo(self.combo_mat_stage, mat_cat_key, str(mat_cfg.get("sim_stage", "正義")))

        card_mat_runs = SettingCard(FIF.SYNC, "最大刷取次数", "0=耗尽当前自然体力后自动停止（严格禁止水晶补体）", group_mat)
        self.combo_mat_runs = ComboBox(card_mat_runs)
        self._mat_run_options = [
            (0, "耗尽自然体力 (默认)"),
            (1, "刷 1 次"),
            (2, "刷 2 次"),
            (3, "刷 3 次"),
            (5, "刷 5 次"),
            (10, "刷 10 次"),
            (20, "刷 20 次"),
            (30, "刷 30 次"),
        ]
        self.combo_mat_runs.addItems([label for _, label in self._mat_run_options])
        cur_max_runs = int(mat_cfg.get("max_runs", 0) or 0)
        run_vals = [v for v, _ in self._mat_run_options]
        self.combo_mat_runs.setCurrentIndex(run_vals.index(cur_max_runs) if cur_max_runs in run_vals else 0)
        self.combo_mat_runs.currentIndexChanged.connect(
            lambda idx: self._set_cfg(["material_farm", "max_runs"], self._mat_run_options[idx][0])
        )
        card_mat_runs.hBoxLayout.addWidget(self.combo_mat_runs, 0)
        card_mat_runs.hBoxLayout.addSpacing(16)
        group_mat.addSettingCard(card_mat_runs)

        card_mat_refill = SettingCard(
            FIF.INFO,
            "体力不足自动补体 (前3格道具)",
            "使用前3格非水晶道具自动补体，永久严禁消耗第4格水晶",
            group_mat,
        )
        self.switch_mat_refill = SwitchButton(card_mat_refill)
        self.switch_mat_refill.setChecked(bool(mat_cfg.get("auto_refill_stamina", True)))
        self.switch_mat_refill.checkedChanged.connect(
            lambda v: self._set_cfg(["material_farm", "auto_refill_stamina"], v)
        )
        card_mat_refill.hBoxLayout.addWidget(self.switch_mat_refill, 0)
        card_mat_refill.hBoxLayout.addSpacing(16)
        group_mat.addSettingCard(card_mat_refill)

        self.combo_mat_cat.currentIndexChanged.connect(self._on_mat_category_changed)
        self.combo_mat_stage.currentIndexChanged.connect(self._on_mat_stage_changed)

        self.expand_layout.addWidget(group_mat)

        # 2. 零号系统专属配置
        group_zero = SettingCardGroup("零号系统策略配置", self.scroll_widget)

        # 法典选择
        card_codex = SettingCard(FIF.BOOK_SHELF, "目标法典选择", "指定在零号系统法典列表中选择几号法典进行挑战 (01 / 02 / 03)", group_zero)
        self.combo_codex = ComboBox(card_codex)
        self.combo_codex.addItems(["01 号法典", "02 号法典", "03 号法典"])
        curr_codex = self.config_data.get("system_zero", {}).get("target_codex", 1) - 1
        self.combo_codex.setCurrentIndex(max(0, min(2, curr_codex)))
        self.combo_codex.currentIndexChanged.connect(lambda idx: self._set_cfg(["system_zero", "target_codex"], idx + 1))
        card_codex.hBoxLayout.addWidget(self.combo_codex, 0)
        card_codex.hBoxLayout.addSpacing(16)
        group_zero.addSettingCard(card_codex)

        # 寻路策略提示
        card_zero_route = SettingCard(FIF.PIN, "局内路线策略", "零号系统模式下自动执行纯事件/非战斗路线，严禁进入危险战斗", group_zero)
        self.switch_zero_event = SwitchButton(card_zero_route)
        self.switch_zero_event.setChecked(True)
        self.switch_zero_event.setEnabled(False)  # 默认强制锁定纯事件
        card_zero_route.hBoxLayout.addWidget(self.switch_zero_event, 0)
        card_zero_route.hBoxLayout.addSpacing(16)
        group_zero.addSettingCard(card_zero_route)

        self.expand_layout.addWidget(group_zero)

        # 3. 战斗与 BOSS 规则
        group_battle = SettingCardGroup("战斗与主线策略", self.scroll_widget)

        # 常规战斗出牌策略
        card_battle_act = SettingCard(
            FIF.GAME,
            "常规战斗出牌策略",
            "战术智能接管按连携优先级出牌（回AP→叠剑穗/凝聚→合体明灭剑），也可切换回游戏原生 AUTO",
            group_battle,
        )
        self.combo_battle_act = ComboBox(card_battle_act)
        self._battle_act_options = [
            ("smart", "战术连携智能出牌 (LV130推荐)"),
            ("native_auto", "游戏原生 AUTO 托管"),
        ]
        self.combo_battle_act.addItems([lbl for _, lbl in self._battle_act_options])
        cur_b_act = str(self.config_data.get("main_story", {}).get("battle_action", "smart")).strip().lower()
        b_act_keys = [k for k, _ in self._battle_act_options]
        self.combo_battle_act.setCurrentIndex(b_act_keys.index(cur_b_act) if cur_b_act in b_act_keys else 0)
        self.combo_battle_act.currentIndexChanged.connect(
            lambda idx: self._set_cfg(["main_story", "battle_action"], self._battle_act_options[idx][0])
        )
        card_battle_act.hBoxLayout.addWidget(self.combo_battle_act, 0)
        card_battle_act.hBoxLayout.addSpacing(16)
        group_battle.addSettingCard(card_battle_act)

        # BOSS 行为
        card_boss = SettingCard(FIF.GAME, "首领战 (BOSS) 应对策略", "卡厄思梦境中首领战原生 AUTO 会被强制锁定，选择应对策略", group_battle)
        self.combo_boss = ComboBox(card_boss)
        self.combo_boss.addItems([
            "全自动接管 (数字键出牌 + E结束回合)",
            "暂停交由手动 (弹出提醒并等待主人操作)",
            "参谋长模式 (BOSS战实时浮窗出牌建议，由主人手动操作)",
        ])
        _boss_modes = ["auto", "pause", "advisor"]
        boss_act = self.config_data.get("main_story", {}).get("boss_action", "auto")
        self.combo_boss.setCurrentIndex(_boss_modes.index(boss_act) if boss_act in _boss_modes else 0)
        self.combo_boss.currentIndexChanged.connect(lambda idx: self._set_cfg(["main_story", "boss_action"], _boss_modes[idx]))
        card_boss.hBoxLayout.addWidget(self.combo_boss, 0)
        card_boss.hBoxLayout.addSpacing(16)
        group_battle.addSettingCard(card_boss)

        # 局内常驻 2X
        card_speed = SettingCard(FIF.SPEED_HIGH, "自动开启常驻 2X 倍速", "在对白与战斗等界面检测右上角 ⏩ 图标，若未点亮则自动点亮", group_battle)
        self.switch_speed = SwitchButton(card_speed)
        auto_speed = self.config_data.get("main_story", {}).get("auto_speed", True)
        self.switch_speed.setChecked(auto_speed)
        self.switch_speed.checkedChanged.connect(lambda v: self._set_cfg(["main_story", "auto_speed"], v))
        card_speed.hBoxLayout.addWidget(self.switch_speed, 0)
        card_speed.hBoxLayout.addSpacing(16)
        group_battle.addSettingCard(card_speed)

        self.expand_layout.addWidget(group_battle)

        # 4. 卡厄思肉鸽策略配置（选路偏好 + 构筑预设）
        group_rogue = SettingCardGroup("卡厄思肉鸽策略配置", self.scroll_widget)

        card_gd_lv = SettingCard(
            FIF.SPEED_HIGH,
            "银河系灾害目标难度",
            "可锁定固定难度等级（如 LV.130 / LV.110），或自动挑战当前最高已解锁难度",
            group_rogue,
        )
        self.combo_gd_lv = ComboBox(card_gd_lv)
        self._gd_lv_options = [
            (0, "自动最高已解锁难度"),
            (130, "锁定 LV.130"),
            (120, "锁定 LV.120"),
            (110, "锁定 LV.110"),
            (100, "锁定 LV.100"),
        ]
        self.combo_gd_lv.addItems([lbl for _, lbl in self._gd_lv_options])
        cur_gd_lv = int((self.config_data.get("galaxy_disaster", {}) or {}).get("target_level", 130) or 0)
        gd_lv_keys = [k for k, _ in self._gd_lv_options]
        self.combo_gd_lv.setCurrentIndex(gd_lv_keys.index(cur_gd_lv) if cur_gd_lv in gd_lv_keys else 0)
        self.combo_gd_lv.currentIndexChanged.connect(
            lambda idx: self._set_cfg(["galaxy_disaster", "target_level"], self._gd_lv_options[idx][0])
        )
        card_gd_lv.hBoxLayout.addWidget(self.combo_gd_lv, 0)
        card_gd_lv.hBoxLayout.addSpacing(16)
        group_rogue.addSettingCard(card_gd_lv)

        card_rogue = SettingCard(
            FIF.FOLDER,
            "卡厄思选路策略",
            "智能自适应：血量健康刷商店/事件/战斗，血线<50%自动转向营地休整避险",
            group_rogue,
        )
        self.combo_rogue = ComboBox(card_rogue)
        self._rogue_pref_options = [
            ("adaptive", "智能自适应 (血量健康刷装 / 残血优先营地，推荐)"),
            ("non_battle", "纯事件成型 (问号 & 商店优先，避开精英怪)"),
            ("elite_farm", "精英刷装优先 (商店 & 战斗/精英优先找章鱼装)"),
        ]
        self.combo_rogue.addItems([label for _, label in self._rogue_pref_options])
        pref = self.config_data.get("path_planning", {}).get("preference", "adaptive")
        pref_keys = [k for k, _ in self._rogue_pref_options]
        self.combo_rogue.setCurrentIndex(pref_keys.index(pref) if pref in pref_keys else 0)
        self.combo_rogue.currentIndexChanged.connect(
            lambda idx: self._set_cfg(["path_planning", "preference"], self._rogue_pref_options[idx][0])
        )
        card_rogue.hBoxLayout.addWidget(self.combo_rogue, 0)
        card_rogue.hBoxLayout.addSpacing(16)
        group_rogue.addSettingCard(card_rogue)

        card_preset = SettingCard(
            FIF.TAG,
            "阵容构筑预设 (灵光一闪 / 装备分配)",
            "自动按阵容词条优选灵光一闪与装备，并按主C(1号位)/辅助(2-3号位)智能分装",
            group_rogue,
        )
        self.combo_build_preset = ComboBox(card_preset)
        self._build_preset_keys = list(BUILD_PRESETS.keys())
        self.combo_build_preset.addItems([BUILD_PRESETS[k]["label"] for k in self._build_preset_keys])
        cur_preset = str(self.config_data.get("build_preferences", {}).get("preset", "rossweisse_flash"))
        self.combo_build_preset.setCurrentIndex(
            self._build_preset_keys.index(cur_preset) if cur_preset in self._build_preset_keys else 0
        )
        self.combo_build_preset.currentIndexChanged.connect(
            lambda idx: self._set_cfg(["build_preferences", "preset"], self._build_preset_keys[idx])
        )
        card_preset.hBoxLayout.addWidget(self.combo_build_preset, 0)
        card_preset.hBoxLayout.addSpacing(16)
        group_rogue.addSettingCard(card_preset)

        # 自定义配队（全国际服 41 位战斗员，自动合成对应毕业装与卡组词条偏好）
        from ..logic.roster_db import COMBATANTS, list_combatant_options, resolve_combatant_id
        self._roster_options = list_combatant_options()
        roster_ids = [cid for cid, _ in self._roster_options]
        roster_labels = [lbl for _, lbl in self._roster_options]
        cur_team = list(self.config_data.get("build_preferences", {}).get("team") or ["羅斯薇瑟", "達莉亞", "米卡"])
        while len(cur_team) < 3:
            cur_team.append("米卡")

        self._team_combos = []
        slot_titles = [
            ("自定义 1 号位队员", "主C / 首选核心位（自动加载该角色毕业装备与神闪/灵光词条）"),
            ("自定义 2 号位队员", "副C / 联动位（自动合成全队毕业装与卡组偏好）"),
            ("自定义 3 号位队员", "辅助 / 生存位（自动适配回AP/治疗/护盾装备分配）"),
        ]
        for s_idx, (s_title, s_desc) in enumerate(slot_titles):
            card_slot = SettingCard(FIF.PEOPLE, s_title, s_desc, group_rogue)
            cb = ComboBox(card_slot)
            cb.addItems(roster_labels)
            cur_cid = resolve_combatant_id(cur_team[s_idx])
            cb.setCurrentIndex(roster_ids.index(cur_cid) if cur_cid in roster_ids else 0)

            def _make_team_cb(slot_i: int):
                def _on_pick(idx: int):
                    cid = roster_ids[idx]
                    zh_name = COMBATANTS[cid]["name_zh"]
                    bp = self.config_data.setdefault("build_preferences", {})
                    t_list = list(bp.get("team") or ["羅斯薇瑟", "達莉亞", "米卡"])
                    while len(t_list) < 3:
                        t_list.append("米卡")
                    t_list[slot_i] = zh_name
                    bp["team"] = t_list[:3]
                    self._save_config(show_toast=False)
                return _on_pick

            cb.currentIndexChanged.connect(_make_team_cb(s_idx))
            card_slot.hBoxLayout.addWidget(cb, 0)
            card_slot.hBoxLayout.addSpacing(16)
            group_rogue.addSettingCard(card_slot)
            self._team_combos.append(cb)

        self.expand_layout.addWidget(group_rogue)

        # Save Button
        self.btn_save = PrimaryPushButton(FIF.SAVE, "保存所有配置", self.scroll_widget)
        self.btn_save.setFixedHeight(40)
        self.btn_save.clicked.connect(self._save_config)
        self.expand_layout.addWidget(self.btn_save)

    def _on_mode_changed(self, idx: int):
        if 0 <= idx < len(MODE_OPTIONS):
            val = MODE_OPTIONS[idx][0]
            self._set_cfg(["mode"], val)

    def set_mode_value(self, mode_key: str):
        """Sync mode dropdown from external page without duplicate loop."""
        mode_keys = [k for k, _ in MODE_OPTIONS]
        if mode_key not in mode_keys:
            return
        idx = mode_keys.index(mode_key)
        self.combo_mode.blockSignals(True)
        self.combo_mode.setCurrentIndex(idx)
        self.combo_mode.blockSignals(False)
        self._set_cfg(["mode"], mode_key)

    @staticmethod
    def _populate_stage_combo(combo: ComboBox, cat_key: str, selected_stage: str = ""):
        stages = [s["name"] for s in SIM_CATEGORIES.get(cat_key, {}).get("stages", [])]
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(stages)
        if selected_stage in stages:
            combo.setCurrentIndex(stages.index(selected_stage))
        elif stages:
            combo.setCurrentIndex(0)
        combo.blockSignals(False)

    def _refresh_sim_stages(self, cat_key: str, selected_stage: str = ""):
        self._populate_stage_combo(self.combo_sim_stage, cat_key, selected_stage)

    def _on_sim_category_changed(self, idx: int):
        if not (0 <= idx < len(self._sim_cat_keys)):
            return
        cat_key = self._sim_cat_keys[idx]
        stages = [s["name"] for s in SIM_CATEGORIES[cat_key]["stages"]]
        first_stage = stages[0] if stages else ""
        self._refresh_sim_stages(cat_key, first_stage)
        self._set_cfg(["daily", "sim_category"], cat_key)
        self._set_cfg(["daily", "sim_stage"], first_stage)

    def _on_sim_stage_changed(self, idx: int):
        cat_idx = self.combo_sim_cat.currentIndex()
        if not (0 <= cat_idx < len(self._sim_cat_keys)):
            return
        cat_key = self._sim_cat_keys[cat_idx]
        stages = [s["name"] for s in SIM_CATEGORIES[cat_key]["stages"]]
        if 0 <= idx < len(stages):
            self._set_cfg(["daily", "sim_stage"], stages[idx])

    def _on_mat_category_changed(self, idx: int):
        if not (0 <= idx < len(self._sim_cat_keys)):
            return
        cat_key = self._sim_cat_keys[idx]
        stages = [s["name"] for s in SIM_CATEGORIES[cat_key]["stages"]]
        first_stage = stages[0] if stages else ""
        self._populate_stage_combo(self.combo_mat_stage, cat_key, first_stage)
        self._set_cfg(["material_farm", "sim_category"], cat_key)
        self._set_cfg(["material_farm", "sim_stage"], first_stage)

    def _on_mat_stage_changed(self, idx: int):
        cat_idx = self.combo_mat_cat.currentIndex()
        if not (0 <= cat_idx < len(self._sim_cat_keys)):
            return
        cat_key = self._sim_cat_keys[cat_idx]
        stages = [s["name"] for s in SIM_CATEGORIES[cat_key]["stages"]]
        if 0 <= idx < len(stages):
            self._set_cfg(["material_farm", "sim_stage"], stages[idx])

    def _set_cfg(self, keys: list, val: Any):
        cur = self.config_data
        for k in keys[:-1]:
            if k not in cur or not isinstance(cur[k], dict):
                cur[k] = {}
            cur = cur[k]
        cur[keys[-1]] = val
        self._save_config(show_toast=False)
