"""
Global Dynamic Scene Feature Scoring Pool Classifier (场景打分池分类器).
Evaluates all registered scene candidates simultaneously,
applies confidence thresholding and difference-margin debouncing,
and selects the winning scene with highest confidence.
"""

import time
import logging
import numpy as np
from typing import Dict, Any, Tuple, List, Optional
from dataclasses import dataclass, field

from .scene_types import SceneType
from .evaluators import SceneEvaluators

logger = logging.getLogger("ScenePool")

@dataclass
class SceneResult:
    scene: SceneType
    confidence: float
    second_scene: SceneType = SceneType.UNKNOWN
    second_score: float = 0.0
    margin: float = 0.0
    all_scores: Dict[str, float] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)

class ScenePoolClassifier:
    def __init__(self, min_threshold: float = 50.0, min_margin: float = 15.0, max_jitter: int = 2):
        self.min_threshold = min_threshold
        self.min_margin = min_margin
        self.max_jitter = max(0, int(max_jitter))
        self._last_stable_scene = SceneType.UNKNOWN
        self._last_stable_time = 0.0
        self._jitter_count = 0

    def reset_debounce(self) -> None:
        """
        清掉"上一帧稳定场景"的粘连（全局卡死守卫升级时调用）。

        为什么需要：防抖是为了滤掉噪声，但一旦它把一个**错的**稳定场景粘住，
        后面每一轮都会优先沿用它 -> 越卡越死。守卫升级到级别 1 时强制松手，让下一轮重新判。
        """
        self._last_stable_scene = SceneType.UNKNOWN
        self._jitter_count = 0
        self._last_stable_time = 0.0

    def classify(self, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list,
                 exclude_scenes: Optional[set] = None,
                 yolo_boxes: Optional[list] = None) -> SceneResult:
        """
        Run registered multi-modal scene evaluators across the pool (fused with YOLO layout boxes & cls)
        and return the winner.
        """
        if img_bgr is None or img_bgr.size == 0:
            return SceneResult(scene=SceneType.UNKNOWN, confidence=0.0)

        # 1. Run all candidate evaluators
        candidates = [
            (SceneType.ROGUELIKE_MAP, SceneEvaluators.eval_roguelike_map),
            (SceneType.EVENT_CHOICE, SceneEvaluators.eval_event_choice),
            (SceneType.EPIPHANY_HERO, SceneEvaluators.eval_epiphany_hero),
            (SceneType.EPIPHANY_CARDS, SceneEvaluators.eval_epiphany_cards),
            (SceneType.BATTLE, SceneEvaluators.eval_battle),
            (SceneType.CAMP_SHOP, SceneEvaluators.eval_camp_shop),
            (SceneType.EQUIP_ASSIGN, SceneEvaluators.eval_equip_assign),
            (SceneType.STAGE_MAP, SceneEvaluators.eval_stage_map),
            (SceneType.CUTSCENE_DIALOG, SceneEvaluators.eval_cutscene_dialog),
            (SceneType.SETTLEMENT_LOOT, SceneEvaluators.eval_settlement_loot),
            (SceneType.SYSTEM_ZERO_LOBBY, SceneEvaluators.eval_system_zero_lobby),
            (SceneType.CODEX_SELECT, SceneEvaluators.eval_codex_select),
            (SceneType.HOME_LOBBY, SceneEvaluators.eval_home_lobby),
            (SceneType.CHAOS_SELECT, SceneEvaluators.eval_chaos_select),
            (SceneType.DREAM_MODE, SceneEvaluators.eval_dream_mode),
            (SceneType.TREATMENT_CENTER, SceneEvaluators.eval_treatment_center),
        ]

        yolo_probs: Dict[str, float] = {}
        try:
            from ..core.yolo_vision import YOLO_VISION
            pred = YOLO_VISION.predict_scene(img_bgr)
            if pred is not None:
                yolo_probs = dict(pred.top3)
            if yolo_boxes is None and YOLO_VISION.is_det_ready:
                yolo_boxes = YOLO_VISION.detect_ui(img_bgr, conf_thres=0.40)
        except Exception:  # noqa: BLE001
            pass

        boxes = yolo_boxes or []
        n_hero_rows = sum(1 for b in boxes if getattr(b, "cls_name", "") == "hero_assign_row" and getattr(b, "conf", 0.0) >= 0.55)
        has_card_choices = any(getattr(b, "cls_name", "") == "card_choice" and getattr(b, "conf", 0.0) >= 0.50 for b in boxes)
        has_camp_boxes = any(
            (getattr(b, "cls_name", "") == "camp_action_btn" and getattr(b, "conf", 0.0) >= 0.65)
            or (getattr(b, "cls_name", "") == "shop_service_item" and getattr(b, "conf", 0.0) >= 0.60)
            for b in boxes
        )
        has_event_opts = any(getattr(b, "cls_name", "") == "event_option" and getattr(b, "conf", 0.0) >= 0.55 for b in boxes)

        box_boosts: Dict[SceneType, float] = {}
        if n_hero_rows >= 2:
            box_boosts[SceneType.EQUIP_ASSIGN] = 22.0
        elif has_card_choices:
            box_boosts[SceneType.EPIPHANY_CARDS] = 22.0
        if has_camp_boxes:
            box_boosts[SceneType.CAMP_SHOP] = 22.0
        if has_event_opts:
            box_boosts[SceneType.EVENT_CHOICE] = 18.0

        raw_results: List[Tuple[SceneType, float, Dict[str, Any]]] = []
        for scene_type, eval_fn in candidates:
            if exclude_scenes and scene_type in exclude_scenes:
                continue
            score, det = eval_fn(img_bgr, text_corpus, ocr_targets)
            raw_results.append((scene_type, score, det))

        max_rule_score = max((s for _, s, _ in raw_results), default=0.0)
        rescue_allow = {
            SceneType.BATTLE,
            SceneType.CAMP_SHOP,
            SceneType.EQUIP_ASSIGN,
            SceneType.EPIPHANY_CARDS,
            SceneType.EVENT_CHOICE,
            SceneType.ROGUELIKE_MAP,
            SceneType.SETTLEMENT_LOOT,
            SceneType.STAGE_MAP,
        }

        scored: List[Tuple[SceneType, float, Dict[str, Any]]] = []
        scores_map: Dict[str, float] = {}

        for scene_type, score, det in raw_results:
            if "veto" not in det:
                b_boost = box_boosts.get(scene_type, 0.0)
                if b_boost > 0.0 and score > 0.0:
                    score = min(100.0, score + b_boost)
                    det["yolo_box_boost"] = b_boost
                yp = yolo_probs.get(scene_type.name, 0.0)
                # 2026/12/19 P0（vision-router-audit 实锤）：YOLO 只做否决/诊断，不再给任何规则分加分、
                # 也不再在规则分不足时"rescure 到 68 分"强行放行。
                # 证据：现权重对末段名册帧 top1 仅 TREATMENT_CENTER 0.27 / CUTSCENE_DIALOG 0.14，
                # 但 `+20*yp` 与 `yp>=0.85` rescue 仍能单票催票；而 YOLO 仅辅助，误判代价高于收益。
                # 保留 yolo_prob 写入 details 供日志/取证诊断。
                if score > 0.0 and yp > 0.0:
                    det["yolo_prob"] = round(yp, 3)
            scored.append((scene_type, score, det))
            scores_map[scene_type.value] = round(score, 1)

        return self._decide(scored, scores_map)

    def _decide(self, scored: List[Tuple[SceneType, float, Dict[str, Any]]],
                scores_map: Dict[str, float]) -> SceneResult:
        """把"各候选分数"变成单一结论（含阈值、防抖、兜底）。抽出来是为了能单测。"""
        scored = sorted(scored, key=lambda x: x[1], reverse=True)
        best_scene, best_score, best_det = scored[0]
        second_scene, second_score, _ = scored[1] if len(scored) > 1 else (SceneType.UNKNOWN, 0.0, {})
        margin = best_score - second_score

        # Log Top 2 candidates for debugging
        if best_score > 30.0:
            logger.debug(f"【打分池竞争】第一: [{best_scene.value}] ({best_score:.1f}分) | 第二: [{second_scene.value}] ({second_score:.1f}分) | 分差: {margin:.1f}")

        # 2. Threshold & Debounce Logic
        # Condition A: Winner is confident (>= min_threshold) and leads by >= min_margin
        if best_score >= self.min_threshold and margin >= self.min_margin:
            self._last_stable_scene = best_scene
            self._last_stable_time = time.time()
            self._jitter_count = 0
            return SceneResult(
                scene=best_scene,
                confidence=best_score,
                second_scene=second_scene,
                second_score=second_score,
                margin=margin,
                all_scores=scores_map,
                details=best_det
            )

        # Condition B（2026/12/19 P0 收紧，vision-router-audit 实锤）：原 `best>=80` 直接放行绕过 min_margin，
        # 使 min_margin=15 名存实亡（并列 80/80 也会放行）。现在高置信也必须保持最低分差；
        # 只在 best>=95 且 margin>=5（绝对优势）时才豁免分差，其余一律走 A/C 或回落 UNKNOWN。
        if best_score >= 80.0 and (margin >= self.min_margin or (best_score >= 95.0 and margin >= 5.0)):
            self._last_stable_scene = best_scene
            self._last_stable_time = time.time()
            self._jitter_count = 0
            return SceneResult(
                scene=best_scene,
                confidence=best_score,
                second_scene=second_scene,
                second_score=second_score,
                margin=margin,
                all_scores=scores_map,
                details=best_det
            )

        # Condition C: Ambiguous / Low score transition (防抖缓冲: 最多保持上一稳定状态 2 帧)
        #
        # 重要修正（真机教训）：**只有"新结论本身不自信"时才允许防抖**。
        # 那轮日志：屏幕上已经是角色对白（剧情对白演出 75 分），只因第二候选 65 分、分差 10 < 15，
        # 防抖就把上一帧的 [外层选关] 强行保留了 2 帧 → 脚本去"拖动地图" → 20 秒后看门狗 ESC。
        # 分差小只说明"有两个都不错的候选"，此时跟随最强候选，比抱住过期场景正确得多。
        if best_score < self.min_threshold and self._last_stable_scene != SceneType.UNKNOWN and self._jitter_count < self.max_jitter:
            self._jitter_count += 1
            logger.info(f"【打分防抖】首位分数不足 ({best_score:.1f} < {self.min_threshold})，"
                        f"维持上一帧稳定场景: [{self._last_stable_scene.value}] (第 {self._jitter_count} 帧缓冲)")
            return SceneResult(
                scene=self._last_stable_scene,
                confidence=best_score,
                second_scene=second_scene,
                second_score=second_score,
                margin=margin,
                all_scores=scores_map,
                details={"debounced": True}
            )

        # 分数够但分差不足（best>=threshold 且 margin<min_margin）→ 2026/12/19 P0 门控：
        # 不再"直接采用最强候选"。审计实锤：名册/档案帧（STAGE_MAP 60 / DREAM_MODE 60 并列，margin=0）
        # 会靠这条低分差直通被采纳并触发错误动作。现在统一回落 UNKNOWN（零动作、等待画面稳定/下一帧），
        # 只有 A/B 的"足够分 + 足够分差"才放行动作。
        if best_score >= self.min_threshold:
            self._last_stable_scene = SceneType.UNKNOWN
            self._jitter_count = 0
            logger.info(f"【低分差门控】{best_scene.value}({best_score:.1f}) vs {second_scene.value}({second_score:.1f}) "
                        f"margin={margin:.1f} < {self.min_margin:.1f} -> 回落 UNKNOWN")
            return SceneResult(
                scene=SceneType.UNKNOWN,
                confidence=best_score,
                second_scene=second_scene,
                second_score=second_score,
                margin=margin,
                all_scores=scores_map,
                details={**best_det, "reason": "low_margin", "low_margin": round(margin, 1)}
            )

        # Fallback to UNKNOWN
        self._last_stable_scene = SceneType.UNKNOWN
        return SceneResult(
            scene=SceneType.UNKNOWN,
            confidence=best_score,
            second_scene=second_scene,
            second_score=second_score,
            margin=margin,
            all_scores=scores_map,
            details={"reason": "low_confidence_or_tie"}
        )
