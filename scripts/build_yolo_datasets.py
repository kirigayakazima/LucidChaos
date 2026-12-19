"""
Build clean, 16:9-normalized, deduplicated datasets from local real screenshots:
1. yolo_scene_cls.zip -> Ultralytics classification dataset (train/ & val/)
2. yolo_ui_det.zip   -> Ultralytics 8-class UI box detection dataset (images/ & labels/)
Also writes a 12-tile visual QA grid to verify detection bounding boxes before Colab training.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lucid_chaos.core.features import detect_treasure_chests, edge_density
from lucid_chaos.core.vision_service import VisionService
from lucid_chaos.core.window import crop_to_16_9_viewport
from lucid_chaos.logic.node_engine import NodeDecisionEngine
from lucid_chaos.router.scene_pool import ScenePoolClassifier
from lucid_chaos.router.scene_types import SceneType, text_locked_scene

OUT_DIR = Path(r"C:\Users\xuaner\.gemini\antigravity\brain\26aeca17-ff86-4336-9a26-16438e2eb52e\scratch")
OUT_DIR.mkdir(parents=True, exist_ok=True)
# 原始截图素材目录（本地会话 artifacts）；输出目录可用 --out-dir 单独指定。
ART_DIR = OUT_DIR.parent
CLS_ZIP = OUT_DIR / "yolo_scene_cls.zip"
DET_ZIP = OUT_DIR / "yolo_ui_det.zip"
QA_GRID = OUT_DIR / "yolo_det_qa_grid.jpg"

DET_CLASSES = [
    "hero_assign_row",     # 0
    "confirm_btn",         # 1
    "cancel_leave_btn",    # 2
    "card_choice",         # 3
    "event_option",        # 4
    "camp_action_btn",     # 5
    "shop_service_item",   # 6
    "interactive_bubble",  # 7
]
DET_COLORS = [
    (0, 220, 120), (0, 140, 255), (80, 180, 255), (255, 190, 0),
    (220, 120, 255), (0, 255, 255), (255, 90, 90), (120, 255, 120),
]

FIXTURE_GT = {
    "account_info_dialog.png": None,
    "all_out_battle_interior.png": "BATTLE",
    "battle_auto_off.png": "BATTLE",
    "battle_endturn_confirm.png": "BATTLE",
    "battle_ep_insufficient.png": "BATTLE",
    "battle_hand6_costs.png": "BATTLE",
    "battle_hand_row.png": "BATTLE",
    "boss_end_choice.png": "EVENT_CHOICE",
    "camp_sunset_safe_area.png": "CAMP_SHOP",
    "card_assign_memory_no_skip.png": "EQUIP_ASSIGN",
    "card_convert_select.png": "EPIPHANY_CARDS",
    "card_detail_popup.png": "EVENT_CHOICE",
    "card_reward_3choose.png": "EPIPHANY_CARDS",
    "card_reward_assign.png": "EQUIP_ASSIGN",
    "card_reward_hero_assign.png": "EQUIP_ASSIGN",
    "common_interact_mushroom.png": "EVENT_CHOICE",
    "dialogue_black_bg.png": "CUTSCENE_DIALOG",
    "dialogue_lei.png": "CUTSCENE_DIALOG",
    "epiphany_god_flash.png": "EPIPHANY_CARDS",
    "epiphany_hero_select.png": "EPIPHANY_HERO",
    "event_box_end_search.png": "EVENT_CHOICE",
    "event_box_survival_signal.png": "EVENT_CHOICE",
    "event_kaleidoscope_desire.png": "EVENT_CHOICE",
    "event_phantom_choice.png": "EVENT_CHOICE",
    "event_reforge_choice.png": "EQUIP_ASSIGN",
    "home_lobby_real.jpg": "HOME_LOBBY",
    "narration_with_markers.png": "EVENT_CHOICE",
    "rogue_map_bright.png": "ROGUELIKE_MAP",
    "rogue_map_dim.png": "ROGUELIKE_MAP",
    "rogue_map_real.png": "ROGUELIKE_MAP",
    "rogue_proceed_door.png": "ROGUELIKE_MAP",
    "settlement_stage_reward.png": "SETTLEMENT_LOOT",
    "settlement_teal_hero.png": "SETTLEMENT_LOOT",
    "settlement_battle_summary_stuck6.png": "SETTLEMENT_LOOT",
    "shop_buy_card_gate.jpg": "EQUIP_ASSIGN",
    "stage_map_chapter1.png": "STAGE_MAP",
    "stage_map_drawer.png": "STAGE_MAP",
    "stage_map_drawer_text_trap.png": "STAGE_MAP",
    "team_config_enter.png": "STAGE_MAP",
    "transition_black.png": None,
    "treasure_vault_chests.jpg": "SETTLEMENT_LOOT",
    "treasure_vault_f123.png": "SETTLEMENT_LOOT",
    "zero_system_codex_menu.png": "CODEX_SELECT",
    "camp_meditation_unavailable_rest_free.png": "CAMP_SHOP",
    "card_detail_3col_esc_close.png": "EVENT_CHOICE",
    "epiphany_trigger_deck_pick.png": "EPIPHANY_CARDS",
    "event_epiphany_option_no_hijack.png": "EVENT_CHOICE",
    "event_remove_option_no_shop_hijack.png": "EVENT_CHOICE",
    "galaxy_disaster_loading.png": "GALAXY_DISASTER",
    "memory_engrave_selected_confirm.png": "EPIPHANY_CARDS",
    "card_remove_pt_capped.png": None,
    "copy_card_hero_select.png": None,
    "pure_white_memory_click_close.png": None,
    "therapy_unselected_patient.png": None,
    "weekly_loot_confirm_click.png": None,
    "galaxy_crater_wipe_transition.png": None,
}

CN_TO_SCENE = {s.value: s.name for s in SceneType if s != SceneType.UNKNOWN}

# 显式 Ground-Truth：fixtures_auto 里按采集时刻路由标签人工确认过的样本（避免分类器误标回流）。
# 2026-12-13 银河灾害局新增采集。
AUTO_GT = {
    "20261213-181645_BATTLE_-.png": "BATTLE",
    "20261213-181646_DIALOG_-.png": "CUTSCENE_DIALOG",
    "20261213-181711_MAP_NAVIGATION_肉鸽选路.png": "ROGUELIKE_MAP",
    "20261213-181715_BATTLE_战斗中.png": "BATTLE",
    "20261213-181729_DIALOG_剧情对白演出.png": "CUTSCENE_DIALOG",
    "20261213-181746_VICTORY_SETTLEMENT_战后结算战利品.png": "SETTLEMENT_LOOT",
    "20261213-181757_EPIPHANY_SELECTION_灵光一闪选牌.png": "EPIPHANY_CARDS",
    "20261213-181831_EVENT_局内互动事件.png": "EVENT_CHOICE",
    "20261213-182035_EPIPHANY_SELECTION_灵光一闪选人.png": "EPIPHANY_HERO",
    "20261213-185313_MAP_NAVIGATION_治療中心.png": "TREATMENT_CENTER",
    # 2026-12-18 银河系灾害局复跑新增采集：人工看图 + 对照 chaos_bot.log 确认。
    # 注意：fixtures_auto 的 screen= 是取证时的路由结果，不等于 Ground-Truth。
    "20261218-183009_CAMP_营地与商店.png": "CAMP_SHOP",
    "20261218-183647_EPIPHANY_SELECTION_-.png": "EPIPHANY_CARDS",
    "20261218-183701_EVENT_-.png": "EVENT_CHOICE",
    # 这三张实为「裝備」分配界面（輝煌寶珠/符文圖騰之錘），旧自动标签把其中两张错标成 EVENT_CHOICE。
    "20261218-184811_EVENT_局内互动事件_stuck4.png": "EQUIP_ASSIGN",
    "20261218-184814_EQUIP_SELECTION_获得装备分配_stuck6.png": "EQUIP_ASSIGN",
    "20261218-184816_EVENT_局内互动事件_stuck7.png": "EQUIP_ASSIGN",
    "20261218-185153_MAP_NAVIGATION_治療中心.png": "TREATMENT_CENTER",
    # 角色剧情对白气泡：路由与 YOLO 首选一致（CUTSCENE_DIALOG），补进训练集改善稀有类。
    "20261218-185617_DIALOG_剧情对白演出_stuck5.png": "CUTSCENE_DIALOG",
    # 以下为不适合进入分类训练集的帧：
    # - TIP教程浮层（天上防護牆 Lv.60 / 下一步）不属于 14 类场景，旧版被误标成 EVENT_CHOICE；
    # - 黑屏过渡帧无画面信息；未知巡航帧置信度不足、真实场景无法确认。
    "20261218-185202_EVENT_局内互动事件_stuck4.png": "__SKIP__",
    "20261218-185203_EVENT_局内互动事件_stuck5.png": "__SKIP__",
    "20261218-185205_EVENT_局内互动事件_stuck6.png": "__SKIP__",
    "20261218-185212_UNKNOWN_-_stuck4.png": "__SKIP__",
    "20261218-185616_UNKNOWN_未知巡航_stuck4.png": "__SKIP__",
    "20261218-191600_EVENT_局内互动事件_stuck4.png": "__SKIP__",
    "20261218-191601_EVENT_局内互动事件_stuck5.png": "__SKIP__",
    "20261218-191603_EVENT_局内互动事件_stuck6.png": "__SKIP__",
    # 2026-12-19 LV130 局新增采集：人工看图 + OCR 核对后标注。
    "20261219-093226_MAP_NAVIGATION_肉鸽选路.png": "ROGUELIKE_MAP",
    "20261219-093230_EVENT_局内互动事件.png": "EVENT_CHOICE",
    "20261219-093232_EPIPHANY_SELECTION_灵光一闪选牌.png": "EPIPHANY_CARDS",
    "20261219-093238_EPIPHANY_SELECTION_灵光一闪选人.png": "EPIPHANY_HERO",
    "20261219-093243_DIALOG_剧情对白演出.png": "CUTSCENE_DIALOG",
    "20261219-093250_EQUIP_SELECTION_获得装备分配.png": "EQUIP_ASSIGN",
    "20261219-093255_BATTLE_战斗中.png": "BATTLE",
    "20261219-093539_CAMP_营地与商店.png": "CAMP_SHOP",
    "20261219-094628_EPIPHANY_SELECTION_-.png": "EPIPHANY_CARDS",
    "20261219-094642_EVENT_-.png": "EVENT_CHOICE",
    # 弹窗/浮层帧（非完整场景，不当训练样本）：
    # - 093228 卡厄思资讯面板(End/撤退)、093234 获得卡牌弹窗、093256 純白記憶弹窗；
    # - 095851/53/55 TIP 教程浮层（曾被误判 EVENT_CHOICE 后空点 3 轮，路由层已加规则拦截）。
    "20261219-093228_VICTORY_SETTLEMENT_-.png": "__SKIP__",
    "20261219-093234_BATTLE_-.png": "__SKIP__",
    "20261219-093256_DIALOG_-.png": "__SKIP__",
    "20261219-095851_EVENT_局内互动事件_stuck4.png": "__SKIP__",
    "20261219-095853_EVENT_局内互动事件_stuck5.png": "__SKIP__",
    "20261219-095855_EVENT_局内互动事件_stuck6.png": "__SKIP__",
}


def imread_crop169(path: Path) -> Optional[np.ndarray]:
    try:
        arr = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return None
        cropped, _, _ = crop_to_16_9_viewport(img)
        return cropped
    except Exception:
        return None


def dhash64(img: np.ndarray) -> int:
    gray = cv2.cvtColor(cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    diff = gray[:, 1:] > gray[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def clip_box(x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float, float, float]:
    x1 = max(0.0, min(0.99, x1))
    y1 = max(0.0, min(0.99, y1))
    x2 = max(x1 + 0.01, min(1.0, x2))
    y2 = max(y1 + 0.01, min(1.0, y2))
    return x1, y1, x2, y2


def iou(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / max(1e-6, a1 + a2 - inter)


def nms_boxes(boxes: List[Tuple[int, float, float, float, float]], iou_thr: float = 0.45):
    out = []
    for cls_id, x1, y1, x2, y2 in boxes:
        if any(o[0] == cls_id and iou((x1, y1, x2, y2), o[1:]) >= iou_thr for o in out):
            continue
        out.append((cls_id, x1, y1, x2, y2))
    return out


def extract_det_boxes(
    scene_name: str, img: np.ndarray, targets: list, corpus: str
) -> List[Tuple[int, float, float, float, float]]:
    h, w = img.shape[:2]
    boxes: List[Tuple[int, float, float, float, float]] = []

    def t_box(t) -> Tuple[float, float, float, float]:
        bx, by, bw, bh = t.bbox
        return bx / w, by / h, (bx + bw) / w, (by + bh) / h

    # 0: hero_assign_row (in EQUIP_ASSIGN / card reward assignment with hero rows on right)
    if scene_name == "EQUIP_ASSIGN" and not any(
        k in corpus for k in ("請選擇裝備", "请选择装备", "購買", "购买", "重鑄", "重铸", "神之錘", "神之锤")
    ):
        row_centers: List[float] = []
        for t in targets:
            rx, ry = t.center_rel
            txt = (t.text or "").strip()
            if rx < 0.38 or not (0.18 <= ry <= 0.85):
                continue
            if re.search(r"(等級|等级|等攝|等|LV|Lv)", txt) and 0.38 <= rx <= 0.54:
                row_centers.append(ry - 0.025)
            elif re.search(r"\d+/1[024]0\s*pt", txt, re.IGNORECASE) and rx >= 0.72:
                row_centers.append(ry + 0.042)
        row_centers.sort()
        dedup_y: List[float] = []
        for cy in row_centers:
            if not dedup_y or abs(cy - dedup_y[-1]) > 0.11:
                dedup_y.append(cy)
        for cy in dedup_y[:3]:
            if 0.18 <= cy <= 0.84:
                x1, y1, x2, y2 = clip_box(0.420, cy - 0.090, 0.925, cy + 0.090)
                boxes.append((0, x1, y1, x2, y2))

    # 1: confirm_btn (bottom-right pill or center confirm)
    for t in targets:
        rx, ry = t.center_rel
        txt = (t.text or "").strip()
        if any(k in txt for k in ("取消", "離開", "离开", "跳過", "跳过", "關閉", "关闭")):
            continue
        if rx >= 0.72 and ry >= 0.80 and any(k in txt for k in ("確認", "确认", "確定", "确定", "進入", "进入", "決定", "决定")):
            x1, y1, x2, y2 = clip_box(max(0.76, rx - 0.11), ry - 0.040, min(0.985, rx + 0.065), ry + 0.040)
            boxes.append((1, x1, y1, x2, y2))
        elif scene_name != "BATTLE" and rx >= 0.78 and ry >= 0.84 and txt.upper() == "ENTER":
            x1, y1, x2, y2 = clip_box(rx - 0.025, ry - 0.025, min(0.99, rx + 0.145), min(0.99, ry + 0.065))
            boxes.append((1, x1, y1, x2, y2))
        elif 0.56 <= rx <= 0.76 and 0.61 <= ry <= 0.73 and any(k in txt for k in ("確認", "确认")):
            x1, y1, x2, y2 = clip_box(rx - 0.09, ry - 0.036, rx + 0.09, ry + 0.036)
            boxes.append((1, x1, y1, x2, y2))

    # 2: cancel_leave_btn
    for t in targets:
        rx, ry = t.center_rel
        txt = (t.text or "").strip()
        if ry >= 0.62 and any(k in txt for k in ("取消", "離開", "离开", "跳過", "跳过", "關閉", "关闭")):
            x1, y1, x2, y2 = clip_box(rx - 0.085, ry - 0.038, rx + 0.085, ry + 0.038)
            boxes.append((2, x1, y1, x2, y2))

    # 3: card_choice (3-card layout in EPIPHANY_CARDS)
    if scene_name == "EPIPHANY_CARDS" and any(
        k in corpus for k in ("長按卡牌", "长按卡牌", "查看內容", "查看内容", "CAPS", "您的命運", "选择您的命运", "選擇您的命運")
    ):
        for cx1, cx2 in ((0.185, 0.380), (0.400, 0.595), (0.615, 0.815)):
            if edge_density(img, (cx1, 0.22, cx2, 0.78)) >= 0.055:
                boxes.append((3, cx1, 0.20, cx2, 0.78))

    # 4: event_option (right/center stacked choice bars in EVENT_CHOICE)
    if scene_name == "EVENT_CHOICE" and not any(
        k in corpus for k in ("BOSS", "記憶的盡頭", "查看詳情", "查看详情", "存檔資料", "存档资料", "收集完成", "TB")
    ):
        cand_ys = []
        for t in targets:
            rx, ry = t.center_rel
            txt = (t.text or "").strip()
            if 0.55 <= rx <= 0.92 and 0.36 <= ry <= 0.84 and len(txt) >= 2:
                if any(k in txt for k in ("查看詳情", "查看详情", "ENTER", "ESC", "跳過", "跳过", "關閉", "关闭", "下一步", "查看", "pt", "TB")):
                    continue
                _, ty1, _, ty2 = t_box(t)
                cand_ys.append((ty1, ty2))
        cand_ys.sort()
        clusters: List[Tuple[float, float]] = []
        for ty1, ty2 in cand_ys:
            if not clusters or ty1 - clusters[-1][1] > 0.048:
                clusters.append((ty1, ty2))
            else:
                clusters[-1] = (clusters[-1][0], max(clusters[-1][1], ty2))
        if 1 <= len(clusters) <= 4:
            for cy1, cy2 in clusters:
                if (cy2 - cy1) <= 0.14:
                    x1, y1, x2, y2 = clip_box(0.525, cy1 - 0.024, 0.935, cy2 + 0.024)
                    boxes.append((4, x1, y1, x2, y2))

    # 5 & 6: camp_action_btn / shop_service_item
    if scene_name == "CAMP_SHOP":
        is_hub = any(k in corpus for k in ("休息", "体息", "安全區域", "安全区", "使用商店", "冥想", "訓練", "訓鍊"))
        for t in targets:
            rx, ry = t.center_rel
            txt = (t.text or "").strip()
            if is_hub:
                if ("德朗商店" in txt or "商店" in txt) and ry < 0.32 and 0.20 <= rx <= 0.52:
                    boxes.append((5, *clip_box(rx - 0.085, ry - 0.042, rx + 0.085, ry + 0.042)))
                elif 0.58 <= ry <= 0.84 and any(k in txt for k in ("休息", "体息", "冥想", "訓練", "訓鍊")):
                    boxes.append((5, *clip_box(rx - 0.072, ry - 0.075, rx + 0.072, ry + 0.075)))
            else:
                if 0.20 <= ry <= 0.86 and any(k in txt for k in ("移除卡牌", "卡牌移除", "靈光一閃", "灵光一闪", "已購買過", "已购买过", "售罄")):
                    boxes.append((6, *clip_box(rx - 0.075, ry - 0.075, rx + 0.075, ry + 0.075)))

    # 7: interactive_bubble (chests, search bubbles, camp golden epiphany bubble)
    if scene_name in ("EVENT_CHOICE", "SETTLEMENT_LOOT"):
        try:
            for cx, cy, sc in detect_treasure_chests(img):
                if sc >= 0.45:
                    boxes.append((7, *clip_box(cx - 0.055, cy - 0.11, cx + 0.055, cy + 0.07)))
        except Exception:
            pass
    if scene_name == "CAMP_SHOP":
        try:
            for cx, cy, ar in NodeDecisionEngine.detect_camp_epiphany_bubble(img):
                if ar >= 0.0020:
                    boxes.append((7, *clip_box(cx - 0.045, cy - 0.045, cx + 0.045, cy + 0.045)))
        except Exception:
            pass

    return nms_boxes(boxes, iou_thr=0.45)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="输出数据集 zip / QA 图的目录（默认写回 scratch；素材仍从 ART_DIR 读取）")
    args = parser.parse_args()
    out_dir = args.out_dir.resolve() if args.out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cls_zip = out_dir / "yolo_scene_cls.zip"
    det_zip = out_dir / "yolo_ui_det.zip"
    qa_grid = out_dir / "yolo_det_qa_grid.jpg"

    vs = VisionService()
    classifier = ScenePoolClassifier(min_threshold=50.0, min_margin=15.0, max_jitter=0)

    seen_hashes: List[int] = []
    cls_items: List[Tuple[str, np.ndarray]] = []
    det_items: List[Tuple[str, np.ndarray, List[Tuple[int, float, float, float, float]], str]] = []

    def is_dup(img: np.ndarray) -> bool:
        dh = dhash64(img)
        for prev in seen_hashes:
            if hamming(dh, prev) <= 3:
                return True
        seen_hashes.append(dh)
        return False

    def collect_frame(path: Path, forced_scene: Optional[str] = None, trust_threshold: float = 65.0):
        # 显式排除：必须在去重/分类之前返回，不能把 "__SKIP__" 当成一个类别写进数据集。
        if forced_scene == "__SKIP__":
            return
        img = imread_crop169(path)
        if img is None:
            return
        if is_dup(img):
            return
        ts = vs.locate_all_texts(img)
        corpus = " ".join(t.text for t in ts)

        scene_name = forced_scene
        if scene_name is None and any(k in corpus for k in (
            "存檔資料", "存档资料", "收集完成",
            "未顯現的靈光一閃", "未显现的灵光一闪", "未无現的靈光", "未显现的灵光",
            "復製卡牌", "複製卡牌", "記憶殘片", "记忆残片",
        )):
            scene_name = "SETTLEMENT_LOOT"
        if scene_name is None and forced_scene != "__SKIP__":
            lk = text_locked_scene(corpus)
            if lk is not None:
                scene_name = lk[0].name
            else:
                classifier.reset_debounce()
                res = classifier.classify(img, corpus, ts)
                if res.scene != SceneType.UNKNOWN and res.confidence >= trust_threshold and res.margin >= 10.0:
                    scene_name = res.scene.name
        if not scene_name:
            return

        cls_items.append((scene_name, img))
        boxes = extract_det_boxes(scene_name, img, ts, corpus)
        det_items.append((scene_name, img, boxes, path.name))

    # 1. Explicit fixtures (highest trust)
    fixtures_dir = ROOT / "lucid_chaos" / "tests" / "fixtures"
    for p in sorted(fixtures_dir.glob("*.*")):
        gt = FIXTURE_GT.get(p.name)
        if gt:
            collect_frame(p, forced_scene=gt)

    # 2. camp_snaps -> CAMP_SHOP
    for p in sorted((ROOT / "lucid_chaos" / "data" / "camp_snaps").glob("*.png")):
        collect_frame(p, forced_scene="CAMP_SHOP")

    # 3. node_gallery -> relabel with fresh cropped OCR + fixed L1/Classifier
    for p in sorted((ROOT / "lucid_chaos" / "data" / "node_gallery").glob("*.jpg")):
        collect_frame(p, forced_scene=None, trust_threshold=60.0)

    # 4. fixtures_auto (人工确认标签优先，其余走分类器)
    # 2026/12/19 训练素材卫生（审计实锤）：fixtures_auto 的目录/文件名是**当时的路由结果**自动写的，
    # 曾把名册→肉鸽选路、治療中心→BATTLE、精神异常→VICTORY_SETTLEMENT，错误标签会回流污染训练。
    # 规则：
    #   a) 隔离清单 runs/fixtures_quarantine_manifest.json 里的文件永不进入训练集（即使被重新放回也跳过）；
    #   b) 只有 AUTO_GT 人工确认过的条目直接用其标签；未确认的自动取证帧不再无脑信任：
    #      - 若标签不在 14 类中文场景集合里（如 "靈光一閃選牌"/"治療中心"/"-" 等 route 值）直接跳过；
    #      - 否则必须经过独立分类器复核且 score>=trust_threshold 且 margin>=10 才采用**分类器结论**，
    #        不采用文件名里的 route 标签（防止错误路由标签洗白成训练标签）。
    _quarantine_names = set()
    try:
        import json as _json
        _qm = ROOT / "runs" / "fixtures_quarantine_manifest.json"
        if _qm.exists():
            _quarantine_names = {str(e.get("original_name")) for e in _json.loads(_qm.read_text(encoding="utf-8")).get("files", [])}
    except Exception as _e:  # noqa: BLE001
        print(f"[WARN] 读取隔离清单失败（仍会跳过明显脏样本）: {_e}")
    _auto_skipped_quarantine, _auto_used_gt, _auto_classified = 0, 0, 0
    for p in sorted((ROOT / "lucid_chaos" / "fixtures_auto").glob("*.png")):
        if p.name in _quarantine_names:
            _auto_skipped_quarantine += 1
            continue
        gt = AUTO_GT.get(p.name)
        if gt == "__SKIP__":
            continue
        if gt:
            _auto_used_gt += 1
            collect_frame(p, forced_scene=gt)
        else:
            _auto_classified += 1
            collect_frame(p, forced_scene=None)
    print(f"[fixtures_auto 卫生] 隔离跳过={_auto_skipped_quarantine} 人工GT采用={_auto_used_gt} 独立分类器复核={_auto_classified}")

    # 5. artifact directory screenshots (to boost rarer scenes like BATTLE/CUTSCENE/HOME)
    art_dir = ART_DIR
    art_cands = list(art_dir.glob("*.png")) + list((art_dir / ".user_uploaded").glob("*.*"))
    for p in sorted(art_cands):
        arr = np.fromfile(str(p), dtype=np.uint8)
        raw = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if raw is None:
            continue
        rh, rw = raw.shape[:2]
        if rw < 960 or not (1.50 <= rw / max(1, rh) <= 1.85):
            continue
        collect_frame(p, forced_scene=None, trust_threshold=68.0)

    # Stratified train/val split for classification (keep classes with >=2 samples)
    by_cls: Dict[str, List[np.ndarray]] = defaultdict(list)
    for sc, img in cls_items:
        by_cls[sc].append(img)

    rng = random.Random(42)
    cls_train, cls_val = Counter(), Counter()
    with zipfile.ZipFile(cls_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        idx = 0
        for sc, imgs in sorted(by_cls.items()):
            if len(imgs) < 2:
                print(f"[CLS skip <2] {sc}: {len(imgs)}")
                continue
            rng.shuffle(imgs)
            n_val = max(1, int(round(len(imgs) * 0.20)))
            if len(imgs) - n_val < 1:
                n_val = 1
            for i, img in enumerate(imgs):
                split = "val" if i < n_val else "train"
                small = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    continue
                zf.writestr(f"{split}/{sc}/{idx:04d}.jpg", buf.tobytes())
                idx += 1
                if split == "val":
                    cls_val[sc] += 1
                else:
                    cls_train[sc] += 1

    print("=== CLS Dataset ===", cls_zip, f"({cls_zip.stat().st_size / 1e6:.2f} MB)")
    for sc in sorted(set(cls_train) | set(cls_val)):
        print(f"  {sc:22s}: train={cls_train[sc]:3d}  val={cls_val[sc]:3d}")
    print(f"  TOTAL: train={sum(cls_train.values())} val={sum(cls_val.values())}")

    # Build Detection dataset: keep all positive images + up to 25 negative frames
    positives = [x for x in det_items if len(x[2]) > 0]
    negatives = [x for x in det_items if len(x[2]) == 0]
    rng.shuffle(negatives)
    det_selected = positives + negatives[: min(28, max(10, len(positives) // 6))]
    rng.shuffle(det_selected)

    box_counts = Counter()
    det_split_counts = Counter()
    qa_tiles: List[np.ndarray] = []
    qa_sc_counts = Counter()

    with zipfile.ZipFile(det_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        yaml_lines = [
            "path: /content/ds_det",
            "train: images/train",
            "val: images/val",
            f"nc: {len(DET_CLASSES)}",
            "names:",
        ]
        for i, name in enumerate(DET_CLASSES):
            yaml_lines.append(f"  {i}: {name}")
        zf.writestr("data.yaml", "\n".join(yaml_lines) + "\n")

        n_val_det = max(12, int(round(len(det_selected) * 0.18)))
        for idx, (sc, img, boxes, src_name) in enumerate(det_selected):
            split = "val" if idx < n_val_det else "train"
            det_split_counts[split] += 1
            resized = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                continue
            stem = f"{idx:04d}_{sc}"
            zf.writestr(f"images/{split}/{stem}.jpg", buf.tobytes())
            lbl_lines = []
            for cls_id, x1, y1, x2, y2 in boxes:
                cx = (x1 + x2) * 0.5
                cy = (y1 + y2) * 0.5
                bw = x2 - x1
                bh = y2 - y1
                lbl_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                box_counts[DET_CLASSES[cls_id]] += 1
            zf.writestr(f"labels/{split}/{stem}.txt", "\n".join(lbl_lines))

            if len(qa_tiles) < 12 and boxes and qa_sc_counts[sc] < 2:
                qa_sc_counts[sc] += 1
                vis = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
                for cls_id, x1, y1, x2, y2 in boxes:
                    col = DET_COLORS[cls_id % len(DET_COLORS)]
                    cv2.rectangle(vis, (int(x1 * 640), int(y1 * 360)), (int(x2 * 640), int(y2 * 360)), col, 2)
                    cv2.putText(vis, DET_CLASSES[cls_id], (int(x1 * 640) + 3, max(16, int(y1 * 360) + 14)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
                cv2.putText(vis, f"{sc} ({len(boxes)}b)", (8, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
                qa_tiles.append(vis)

    while len(qa_tiles) < 12:
        qa_tiles.append(np.zeros((360, 640, 3), dtype=np.uint8))
    rows_img = [np.hstack(qa_tiles[r * 3:(r + 1) * 3]) for r in range(4)]
    grid = np.vstack(rows_img)
    cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(qa_grid))

    print("=== DET Dataset ===", det_zip, f"({det_zip.stat().st_size / 1e6:.2f} MB)")
    print(f"  images: train={det_split_counts['train']} val={det_split_counts['val']} (negatives={len(det_selected) - len(positives)})")
    for k in DET_CLASSES:
        print(f"  box[{k:20s}]: {box_counts[k]}")
    print("  QA grid:", qa_grid)


if __name__ == "__main__":
    main()
