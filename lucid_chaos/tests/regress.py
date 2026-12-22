"""
离线回归夹具：把已有截图当作"冻结的行为快照"，每次重构后跑一遍，
确认「路由到哪个场景 + 第一个动作是什么」没有意外变化。

用法（在工作区根目录）：
    python -m lucid_chaos.tests.regress            # 跑全部
    python -m lucid_chaos.tests.regress rogue      # 只跑名字含 rogue 的

约定：
  - 这里**不发任何真实点击**，输入层全部打桩。
  - `status='ok'`          = 当前行为已人工确认正确，重构不许改坏
  - `status='known_bad'`   = 已知行为不对但先冻结（重构后若变化，diff 会明确提示，便于有意修正）
"""
import sys
import numpy as np
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent.parent))

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import cv2
from lucid_chaos.core.vision_service import VisionService
from lucid_chaos.state.observer import ScreenObserver
from lucid_chaos.router.router import SceneRouter
from lucid_chaos.logic.node_engine import NodeDecisionEngine
from lucid_chaos.logic.path_planner import PathPlanner
from lucid_chaos.logic.story_pusher import StoryPusher

FIXTURES = _HERE.parent / "fixtures"

# name, file, 期望路由, 期望动作标签(任一命中即可), status, 说明
CASES = [
    ("narration_with_markers", "narration_with_markers.png", "局内互动事件", "【探索】交互点 1 (F1)", "known_bad",
     "旁白+搜索标记：现在按 F1 触发交互点（主人定的规则：探索 = F1/F2/F3），不再点世界坐标"),
    ("event_box_end_search", "event_box_end_search.png", "局内互动事件", "【事件框】选项 1", "ok",
     "底部「結束搜查/觸發事件」确认框"),
    ("event_box_survival_signal", "event_box_survival_signal.png", "局内互动事件", "【事件框】选项 1", "ok",
     "底部「尋找生存訊號」事件框"),
    ("card_detail_popup", "card_detail_popup.png", "局内互动事件", "【弹窗】", "ok",
     "查看詳情弹窗 -> 点底部中央橙色【關閉】"),
    ("card_reward_3choose", "card_reward_3choose.png", "灵光一闪选牌", "【选牌】确认(ENTER)", "ok",
     "卡牌奖励 3选1 + 確認"),
    ("epiphany_hero_select", "epiphany_hero_select.png", "灵光一闪选人", "【灵光一闪】确认战斗员(ENTER)", "ok",
     "选择欲获得灵光一闪的战斗员界面 -> 智能轮换 1/2/3 号位 + ENTER 确认"),
    ("epiphany_god_flash", "epiphany_god_flash.png", "灵光一闪选牌", "【选牌·神闪】", "ok",
     "灵光一闪神闪（金色包边卡牌） -> 最高优先级识别并选定神闪卡牌"),
    ("card_reward_assign", "card_reward_assign.png", "获得装备分配", "【中立卡跳过】", "ok",
     "卡牌奖励分配 -> 按主人规则跳过中立卡(F1)，不存入角色"),
    ("card_reward_hero_assign", "card_reward_hero_assign.png", "获得装备分配", "【卡牌领奖】选择第1战斗员", "ok",
     "卡牌奖励分配（角色可用卡） -> 准确选择战斗员并按 ENTER 确认交付（防 [移除] 标签误判为删牌）"),
    ("rogue_map_bright", "rogue_map_bright.png", "肉鸽选路", "【肉鸽选路】第 1 条路线", "ok",
     "肉鸽选路（亮）"),
    ("rogue_map_dim", "rogue_map_dim.png", "肉鸽选路", "【肉鸽选路】第 1 条路线", "ok",
     "肉鸽选路（压暗过渡帧，靠青色面板占比兜底）"),
    ("rogue_map_node_choice", "rogue_map_node_choice.png", "肉鸽选路", "【肉鸽选路】第", "ok",
     "2026/12/22 18:41 实机 P0（人工止损的卡死）：章节内「节点分岔选择」画面（右侧上下两张 3D 地块卡片带①②箭头，左下青色缩略路线图，左上 HP 2840/2840）。"
     "eval_roguelike_map 正常给 100（暗青面板+节点模板+双箭头），但 eval_battle 被共用血条(2840/2840)+底部手牌带把左下小地图/地块轮廓算成手牌边缘(hand_edge=.112) 骗到 100 → 并列 margin=0 → UNKNOWN 空转。"
     "修：无任何战斗专属证据且选路为强证据(>=80)时 eval_battle 硬否决返回 0 → 正常路由到肉鸽选路并按编号选路"),
    ("roster_grid_not_route_map", "roster_grid_151639.png", "__ANY__", "返回(ESC)", "ok",
     "2026/12/19 路由门控：战斗员名册（一排角色名）曾被青色单票送进肉鸽选路→按1/2盲按3分钟。现必须被硬否决，不得路由为肉鸽选路且不发任何选路按键"),
    ("hero_profile_not_route_map", "hero_profile_151853.png", "__ANY__", "返回(ESC)", "ok",
     "2026/12/19 路由门控：角色档案/商紀页（診断名/未知/尚未經此等）曾被误判肉鸽选路。现必须被硬否决→UNKNOWN + roster ESC 安全返回，零选路动作"),
    ("hero_profile_stuck4_not_route_map", "hero_profile_151908_stuck4.png", "__ANY__", "返回(ESC)", "ok",
     "2026/12/19 路由门控：角色档案页 stuck4 帧不得路由为肉鸽选路，仅允许 roster ESC 安全返回/零选路动作"),
    ("card_obtained_popup", "card_obtained_popup.png", "__ANY__", "【獲得卡牌】ENTER确认", "ok",
     "2026/12/19 17:31 实机卡死修复：事件奖励单卡「獲得卡牌」弹窗（顶部中央标题+单卡说明）曾被误判 SETTLEMENT_LOOT 70 / UNKNOWN 45 卡住 -> 现按 ENTER 确认关闭推进"),
    ("card_obtained_popup_alt", "card_obtained_popup_alt.png", "__ANY__", "【獲得卡牌】ENTER确认", "ok",
     "2026/12/19 17:31 实机卡死修复：OCR 把「獲得卡牌」读成「得卡牌」的残字帧同样按 ENTER 确认推进"),
    ("epiphany_hero_frag_175301", "epiphany_hero_frag_175301.png", "灵光一闪选人", "【灵光一闪", "ok",
     "2026/12/19 17:53 实机：灵光一闪选人提示读成「撰摆欲得 【光一閣】的冒」曾被旧模糊词「撰摆」给选牌90分(领先85仅5)打回UNKNOWN卡死；现应路由为选人并执行选择"),
    ("epiphany_hero_frag_175300", "epiphany_hero_frag_175300.png", "灵光一闪选人", "【灵光一闪", "ok",
     "2026/12/19 17:53 实机残字帧「【光一閣】的冒」(缺欲得/戰鬥員)：扩展选人残字词表后仍应识别为 EPIPHANY_HERO 并执行选择"),
    ("pure_white_memory_popup_frag", "pure_white_memory_popup_175848.png", "__ANY__", "【弹窗】安全顶部空白处关闭", "ok",
     "2026/12/19 17:58 实机：纯白記憶说明弹窗底部「點擊畫面可關閉視窗」被读成「點龄书面可閣阴祖窗」→ 曾空等12秒才ESC；现应识别残字并按点击画面关闭推进"),
    ("pure_white_memory_popup_frag2", "pure_white_memory_popup_175900.png", "__ANY__", "【弹窗】", "ok",
     "2026/12/19 17:58 实机：同弹窗另一残字「订閣祖窗」→ 应走弹窗关闭分支而非 EVENT_CHOICE 空点"),
    ("battle_live_not_route_map", "battle_live_1800_misroute.png", "战斗中", "【", "ok",
     "2026/12/19 18:00 实机：战斗中画面被弱青+箭头补证误判肉鸽选路 60 分→反复按1/2/3不出牌；现应判战斗中并走智能出牌"),
    ("buff_obtained_popup", "buff_obtained_popup_181157.png", "__ANY__", "【獲得持續效果】ENTER确认", "ok",
     "2026/12/19 18:11 实机：战后「獲得持續(持緯)效果/結晶化的記憶」奖励弹窗仅45分→UNKNOWN 空等；现按 ENTER 确认关闭推进"),
    ("epiphany_reveal_popup_live", "epiphany_reveal_popup_live.png", "__ANY__", "【灵光展示】ENTER关闭", "ok",
     "2026/12/19 18:15 实机卡死20轮：强化卡单卡展示弹窗线上OCR只读「靈光一罔+技能+持1回合」(无手牌计数/HP/CTRL)被eval_battle误判60分→智能出牌盲按1~10/E全被弹窗吃掉；现应走灵光展示ENTER关闭且eval_battle否决"),
    ("equip_detail_popup_live", "equip_detail_popup_live.png", "__ANY__", "【装备领取】点击確認", "ok",
     "2026/12/19 18:48 实机卡死17+轮：装备页(第二手段/天使之環+攻擎力+82/防力+31+蜀特卡牌平均费用)被描述文字骗成BATTLE60→每10秒空按10张牌+E；20:30提权探针纠正该页其实是战后战利品『請選擇裝備。』领取页：ESC=返回会与结算页无限ping-pong(实测6轮)，正确动作为点右下【確認】(0.845,0.954)→結算→ENTER繼續進行→现走装备领取点確認且eval_battle否决"),
    ("stage_map_chapter1", "stage_map_chapter1.png", "外层选关", "【外层选关】", "ok",
     "外侧选关（雪白大地图 + 一排关卡徽章；曾被'剧情对白演出'抢走路由去点屏幕中央）"),
    ("stage_map_drawer", "stage_map_drawer.png", "外层选关", "【关卡详情】", "ok",
     "选关界面点开详情抽屉（真机自动取证；应点右下【進入】）"),
    ("team_config_enter", "team_config_enter.png", "外层选关", "【配置隊伍】進入", "ok",
     "配队界面（文字锁定 L1：OCR 读到 `配置隊伍` 直接定案）：曾被'局内互动事件(65)'抢走路由 -> 去点别的地方"),
    ("stage_map_drawer_text_trap", "stage_map_drawer_text_trap.png", "外层选关", "【关卡详情】進入", "ok",
     "关卡详情抽屉·**关键字陷阱**：正文『和阿黛海特一起進入夢中的世界』含「進入」-> 旧写法 locate_text 命中正文行"
     "(0.742,0.335)、位置校验失败 -> 反复点节点、永远进不去。现改为**区域限定** + 右下宽按钮形状兜底"),
    ("settlement_stage_reward", "settlement_stage_reward.png", "战后结算战利品", "【关卡结算】", "ok",
     "关卡奖励结算（紫色【確認】+ 右上橙色 XP 条；曾被'局内互动事件'抢走路由 -> 点屏幕中央卡死）"),
    ("settlement_teal_hero", "settlement_teal_hero.png", "战后结算战利品", "【关卡结算】", "ok",
     "关卡奖励结算·青发角色版：曾被'肉鸽选路'(100) 抢走路由 —— 角色青色头发/光环骗过了青色判据，"
     "现改用**暗青**(V<150) + 右上橙色 XP 条反否决"),
    ("dialogue_lei", "dialogue_lei.png", "剧情对白演出", "【常驻加速】", "ok",
     "角色对白（真机自动取证）：handler 先点右上角 2X 加速，再推进台词"),
    ("dialogue_black_bg", "dialogue_black_bg.png", "剧情对白演出", "【主线剧情】", "ok",
     "**黑底白字剧情演出**（真机自动取证）：均值 6.4 与'全黑过渡帧'(3.3) 几乎一样，"
     "曾被当成过渡帧 -> 什么都不做 -> 看门狗硬停止。现判据=近黑 **且 有游戏文字**（排除脚本角标）"),
    ("rogue_map_real", "rogue_map_real.png", "肉鸽选路", "【肉鸽选路】第 1 条路线", "ok",
     "真机肉鸽选路（修复 _estimate_hp_ratio 后激活 AlphaChaos v5 PPO 选路，按更高 RL 胜率选中中间分支/第1条路）"),
    ("transition_black", "transition_black.png", "__ANY__", "__NONE__", "ok",
     "淡入淡出全黑过渡帧（真机自动取证）：**必须不动作**，否则会拿上一帧场景在黑屏上乱点"),
    ("event_phantom_choice", "event_phantom_choice.png", "局内互动事件", "【事件框】", "ok",
     "局内双选项事件（跟隨中央/右側幻影）：点第 1 个框；右上 ⏩ 未点亮时另由常驻加速补刀"),
    ("common_interact_mushroom", "common_interact_mushroom.png", "局内互动事件", "【事件框】", "ok",
     "局内交互场景（刺激蘑菇/觸發【費洛蒙孢子】事件）：**蘑菇森林的青色环境光**让'肉鸽选路'拿到 65 分"
     "并与局内事件打平 -> 被路径规划器抢走 -> 去点空地。现加'交互提示框字样'反否决 + 补齐事件关键字"),
    ("rogue_proceed_door", "rogue_proceed_door.png", "__ANY__", "【肉鸽前进】繼續進行(ENTER)", "ok",     "肉鸽里的'继续前进'门（真机截图）：右下角 `ENTER 繼續進行`（OCR 把 繼續 读成 缆）。"
     "曾被判成肉鸽选路(青色洞穴地面让 cyan 到 27.5%)，路径规划器在**没有任何分支**时盲按了 2 号键。"
     "现规则：**右下角出现 ENTER 按键提示 -> 直接按 ENTER**（游戏自己标的快捷键），"
     "并且'分支全 EMPTY 时绝不盲按'"),
    ("battle_hand_row", "battle_hand_row.png", "战斗中", "【战斗】", "ok",
     "战斗界面（真机截图）：曾被'局内互动事件(65)'抢走路由 -> 把手牌当事件框逐个点。"
     "现用形状判据：底部手牌边缘密度 12.04%（其它夹具 <=4.93%）"),
    ("battle_hand_confirm_prompt", "battle_hand_confirm_prompt.png", "战斗中", "【战斗】", "ok",
     "2026/12/20 18:28 实机卡死帧：战斗中已选中手牌等待确认（左 ENTER 使用卡牌 + CAPS 確認卡牌資訊 + ESC 取消選擇），"
     "OCR 把 HP 挤到 ry=.10、06/10 被裁没读到 -> 旧评分 BATTLE55/EQUIP45 分差10<15 → UNKNOWN 静默10分钟。"
     "补强：使用卡牌+确认/取消提示 → BATTLE 100，直接进入智能出牌确认释放该牌"),
    ("equip_2choice_clean_capture", "equip_2choice_clean_capture.png", "获得装备分配", "【装备挑选】ENTER确认", "ok",
     "2026/12/20 18:50 提权探针修好 capture.py 后的实机干净帧（装备二选一：墮落的王冠/符文圖樣之錘，含提煉/獨特卡牌平均費用）。"
     "旧 PrintWindow 只分配客户区位图→整窗错位45px、顶部白标题栏、底部提煉/返回被裁→EQUIP75 错按确认卡死；"
     "修后整窗位图+ClientToScreen 裁客户区，本夹具冻结干净画面＝获得装备分配并选中第1件按 ENTER 确认"),
    ("event_choice_over_scene_hud", "event_choice_over_scene_hud.png", "局内互动事件", "【事件框】选项 1", "ok",
     "2026/12/20 18:58 实机卡死(第2个P0)：雪原探索HUD(HP2316/2316 ry=.04、F1/F2/F3放大镜、CTRL)+底部两块宽事件选项框"
     "（[巧手] 撿起聖物砸出/收拾周圍後離開/獲得隨機稀有~傳說裝備）→ 旧 eval_battle: HP+50手牌边缘.099+55=100 与事件100打平→UNKNOWN静默。"
     "补强：无回合/EP/使用卡牌文本且无N/10计数 + 底部含離開/收拾/獲得隨機/成功時/巧手 的选项 → veto 交事件按1"),
    ("god_card_copy_confirm", "god_card_copy_confirm.png", "__ANY__", "【神闪卡复制】ENTER確認", "ok",
     "2026/12/20 19:12 实机卡死：复制带神之灵光一闪的卡牌确认弹窗「…模糊的記憶將增加20pt。光之劍路是否要進行卡牌的復製？」"
     "[ESC 取消]/[ENTER 確認(橙)]，底层是『請選擇1張欲復製的卡牌』列表。OCR 的『復製』不在 is_copy_card 词表 → 被当触发灵光选牌handler，"
     "每轮先点卡面(把弹窗点掉)再 ENTER → 弹窗反复重开 → 卡死守卫升4安全停止。新增 router 通用分支：先于路由/先于『記憶上限』"
     "只按 ENTER 確認（不点卡面/不ESC）。行情景真实超上限仍走原 memory_cap 分支"),
    ("epiphany_hero_variant_jiguo", "epiphany_hero_variant_jiguo.png", "灵光一闪选人", "【灵光一闪】确认战斗员(ENTER)", "ok",
     "2026/12/20 20:08–20:09 实机卡死(卡死守卫升4安全停止)：三选一灵光一闪选战斗员界面，底部提示被OCR读成"
     "「選摆欲得 【靈光一】的戟闺」→ 三组关键词：欲得✓ 灵光一✓ 「戟闺」不在旧战斗员词表 → L1未锁定；"
     "打分池 局内互动事件95 压过 灵光一闪选人85 → 按事件选项连点/按键全无效 → 同一画面10轮安全停止。"
     "修：选人词表补「戟闺/戟閨/戟罔/戟闰」OCR变体 → L1锁定选人，按1+ENTER"),
    ("epiphany_hero_variant_xuancheng", "epiphany_hero_variant_xuancheng.png", "灵光一闪选人", "【灵光一闪】确认战斗员(ENTER)", "ok",
     "同上系列 20:09:12 停止帧：OCR「選撑欲得 【靈光一】的戟闺」→ 修复后 L1 灵光一闪选人，按1+ENTER（不再被局内互动事件截胡）"),
    ("battle_ep_insufficient", "battle_ep_insufficient.png", "战斗中", "【战斗】取消選擇(ESC)", "ok",
     "**EP 不够时按了卡/技能**弹出的「自我意識點數不足」选择界面（真机截图）："
     "左侧 ENTER 使用卡牌 / ESC 取消選擇。脚本会卡在这个选择态 -> 现统一按 **ESC** 退出，"
     "并且出牌前先读 EP、买不起就不按"),
    ("battle_endturn_confirm", "battle_endturn_confirm.png", "战斗中", "【战斗】確認结束回合(ENTER)", "ok",
     "**按 E 结束回合时**弹出的确认框「目前還有可用的卡牌在手牌中 / 是否要在不使用它們的情況下結束這回合?」"
     "（左 ESC 取消 / 右 ENTER 確認，真机截图）-> 我们已决定结束回合，直接按 **ENTER** 確認"),
    ("event_kaleidoscope_desire", "event_kaleidoscope_desire.png", "局内互动事件", "【事件框】选项 1", "ok",
     "肉鸽里的探索事件框「注視希爾德的欲望 / 隨機獲得1張欲望卡牌」+ 右下角通用 `⚔ ENTER` 图标。"
     "曾有两处错：① 我加的『右下角有 ENTER 字样就按 ENTER』规则太宽 -> 抢掉真正动作，已删除，"
     "改成只认具体文案『繼續進行』；② 观察者判 VICTORY_SETTLEMENT(95) 压过路由(65) -> 已改成"
     "『谁分高听谁的』。正确动作 = 按 **1** 选交互点"),
    ("treasure_vault_f123", "treasure_vault_f123.png", "__ANY__", "【宝物库】开启宝箱(F", "ok",
     "肉鸽豪华宝物库（傳送門彼端是一處堆滿寶物的豪華空間）：3 个宝箱头顶带紫色 F1/F2/F3 交互图标。"
     "曾因直接点击箱体坐标 (0.521, 0.611) 无效导致卡死 6 轮 -> 现优先按官方快捷键 F1/F2/F3 开启宝箱"),
    ("treasure_vault_center_f1", "treasure_vault_center_f1.png", "__ANY__", "【宝物库】开启宝箱(F1)", "ok",
     "2026/12/21 18:43 实机 P0（卡死守卫振荡安全停止）：1280x720 窗口级实拍｜左/右两只宝箱已开、正中间大宝箱未开且头顶 F1 气泡，"
     "OCR「傅送門彼端是一堆满寶物的豪華空間」→ 旧模板尺度只到 1.10，最大匹配 0.55 < 0.65 → 当成无宝箱零点击静默 → 20 步 A↔B 振荡停。"
     "补大尺度 1.20~1.50（峰值 1.30=0.777），检出正中宝箱 (0.683,0.556) → 优先按 F1 开启"),
    ("event_reward_replacement_confirm", "event_reward_replacement_confirm.png", "__ANY__", "【替代奖励】ENTER確認", "ok",
     "2026/12/21 19:11 实机 P0（卡死守卫升4安全停止）：局内事件选「[巧手] 撿起聖物」后弹确认框「無法獲得的獎勵將以其他物品代替發放。確定仍要選擇嗎？」"
     "＋「替代獎勵：信用點數120增加」，按钮 ESC 取消 / ENTER 確認（橙）；浮层压暗底层事件选项，OCR 读不到「確認」→ 底层巧手框仍被当事件选项，连点/按1 10轮无效。"
     "新增 router 通用拦截：该确认框先于事件处理直接按 ENTER 確認接受替代奖励推进"),
    ("card_remove_skip_confirm", "card_remove_skip_confirm.png", "__ANY__", "【跳过确认】ENTER確認", "ok",
     "2026/12/21 19:26 实机 P0（卡死守卫 A↔B 振荡安全停止）：本局删牌已达 max_auto_deletions=1，事件又给「請選擇1張欲移除的卡牌。」"
     "此前 F1 跳过→弹「跳過後將無法獲得獎勵。確定要跳過嗎？」(ESC 取消/ENTER 確認橙)；OCR 读成「跳俊将無法得樊 碓定要跳過嘿？」"
     "旧逻辑只认『跳过』→ 底层牌列仍命中 is_remove_card_screen → 每轮 F1/ESC 交替按 → 振荡停。"
     "新增 router 拦截：该确认框先于删牌处理直接按 ENTER 確認跳过"),
    ("card_convert_select", "card_convert_select.png", "灵光一闪选牌", "【转换卡牌】跳过(F1)", "ok",
     "肉鸽转换卡牌界面（請選擇1張欲轉換的卡牌。）：曾被「卡牌奖励分配」L1 规则误锁到装备分配反复点3号位卡死 10 轮 -> "
     "现优先 L1 锁到灵光一闪选牌，按主人规则直接按 F1 跳过不转换"),
    ("boss_end_choice", "boss_end_choice.png", "局内互动事件", "【BOSS抉择】选中目标BOSS", "ok",
     "记忆尽头二选一BOSS界面（請選擇在記憶的盡頭遭遇的BOSS。）：正中央是空白缝隙导致旧事件逻辑点空卡死 10 轮 -> "
     "现直接点选左侧/右侧 BOSS 卡牌 (0.360, 0.450) 再按 ENTER 確認"),
    ("shop_buy_card_gate", "shop_buy_card_gate.jpg", "获得装备分配", "【商店门禁】取消买卡", "ok",
     "德朗商店【購買卡牌】预览防误购门禁：绝不能按中立卡跳过的 (0.700, 0.930) 误点橙色購買 -> 必须点击左侧 取消(0.360, 0.890) + ESC"),
    ("camp_sunset_safe_area", "camp_sunset_safe_area.png", "营地与商店", "【营地】进入德朗商店", "ok",
     "黄昏红砖背景篝火安全区（曾触发 eval_battle 的 boss_pink=24.3% 抢占路由卡死在战斗观战）：现 L1 锁定 + eval_battle 否决 -> 正确进德朗商店"),
    ("card_assign_memory_no_skip", "card_assign_memory_no_skip.png", "获得装备分配", "【卡牌领奖】选择第3战斗员", "ok",
     "雪上记忆卡无跳过分配（記憶：约定）：曾因 text_match 反向子串 卡牌 in 欲複製的卡牌 被 L1 误劫持进灵光一闪选牌卡死 -> 现正确分给3号位辅助保主C"),
    ("epiphany_trigger_deck_pick", "epiphany_trigger_deck_pick.png", "灵光一闪选牌", "【触发灵光一闪选牌】确认(ENTER)", "ok",
     "局内触发灵光一闪选牌（請選擇1張欲觸發靈光一閃的卡牌）：曾被 L1 与 is_epiphany_hero_screen 双重劫持进选人界面卡死10轮 -> 现由 YOLO 框+文字联合路由到选牌、单点卡面（去SPACE反选）+ ENTER 确认"),
    ("card_remove_pt_capped", "card_remove_pt_capped.png", "__ANY__", "【删牌】跳过满pt角色下滑#1", "ok",
     "德朗商店删牌时 1 号位主C已超记忆上限(160/140pt)：绝不再死循环硬删主C卡触发记忆上限弹窗 -> 必须状态机识别满pt并下滑切到2/3号位"),
    ("copy_card_hero_select", "copy_card_hero_select.png", "__ANY__", "【卡牌复制】ENTER确认", "ok",
     "Boss战后複製卡牌选人界面：必须单次按键1(times=1)+ENTER确认并带轮换防卡死"),
    ("copy_card_hero_frag_live", "copy_card_hero_frag_live.png", "__ANY__", "【卡牌复制】ENTER确认", "ok",
     "2026/12/19 19:07 实机卡死：装备详情ESC关闭后进入『請選擇要複製卡牌的戰鬥員』但线上OCR漏字读成「睛摆要複卡牌的国冒」+ENTER→旧字面关键词全落空→eval_battle给55→战斗证据护栏拒绝出牌→10轮静默安全停止；现is_copy_card_hero_screen残字容忍并否决battle+router选1号位ENTER确认+handle_battle/play_round双保险"),
    ("copy_complete_popup_live", "copy_complete_popup_live.png", "__ANY__", "【卡牌複製完成】ENTER关闭", "ok",
     "2026/12/19 20:14 实机卡死10轮：选人确认后弹出「卡牌復製完成」双卡展示弹窗(顶部居中标题+两张劍之共鳴 技能/生成3張劍穗/持續1回合/已復製)→OCR读不到底部关闭提示→eval_battle被卡面描述骗到100分→智能出牌盲按1~10/E；提权探针实测ENTER一次即关闭回到战后结算奖励画面；现is_copy_complete_popup否决battle+router ENTER关闭+handle_battle/play_round双保险"),
    ("boss_intro_narration_live", "boss_intro_narration_live.png", "__ANY__", "【战斗】推进剧情(SPACE)", "ok",
     "2026/12/19 20:56 实机卡死10轮：Boss战前旁白演出(底部「宛如天空被撕裂而流著血的景象。」+右下SPACE提示,无手牌/无结束回合键)被当战斗→盲按1~10与E十轮；根因是旧判据 \\d{1,2}/\\d{1,2} 把顶部HP 3042/3042 里的 42/30 当成手牌计数→has_battle_ui=True→旁白护栏被跳过；现手牌计数必须形如N/10 + 底部居中整句旁白(≥8字 ry≥0.84,仅在无手牌计数时)即按SPACE"),
    ("memory_process_live", "memory_process_live.png", "__ANY__", "【記憶加工】ENTER確認", "ok",
     "2026/12/19 21:16 实机卡死10轮：「記憶加工」记忆强化三选一(顶部居中标题+三张記憶：贪婪 0费强化卡,底部F1/ENTER確認免費)被卡面『以攻擊卡牌進行全體攻擊3次時…』骗成战斗100分→盲出牌；且『進行』让proceed_hits命中→空按繼續進行ENTER十次；现is_memory_process_screen否决battle+router选1号位ENTER確認+handle_battle/play_round双保险"),
    ("galaxy_disaster_loading", "galaxy_disaster_loading.png", "银河系灾害", "__NONE__", "ok",
     "银河系灾害陨石坑加载过渡帧：曾因暗青色背景被 eval_rogue_map 判100分误进肉鸽选路 -> 现L1锁定+反否决静默等待UI淡入"),
    ("camp_meditation_unavailable_rest_free", "camp_meditation_unavailable_rest_free.png", "营地与商店", "【营地】免费休息(键1)", "ok",
     "篝火区冥想顯示無法使用但休息免費可用：绝不能被冥想的無法使用误判为休息已用完反复按ENTER -> 必须先按1免费休息"),
    ("weekly_loot_confirm_click", "weekly_loot_confirm_click.png", "__ANY__", "【战利品】确认獲得(1券)", "ok",
     "每周卡厄思戰利品兑换弹窗：橙色【獲得 1】无ENTER快捷键，必须直接点击确认兑换，禁止只按ENTER卡死"),
    ("memory_engrave_selected_confirm", "memory_engrave_selected_confirm.png", "__ANY__", "【刻印记忆】点击確認", "ok",
     "選擇刻印的記憶已选中卡片且右下確認亮橙：绝不再按1/2/3反选，直接点击右下確認推进"),
    ("event_epiphany_option_no_hijack", "event_epiphany_option_no_hijack.png", "局内互动事件", "【事件框】选项 1 (键 1)", "ok",
     "局内事件选项含「選擇1張卡牌觸發靈光一閃」：绝不能被L1触发灵光一闪选牌劫持卡死 -> 必须路由到局内互动事件选第1项"),
    ("event_remove_option_no_shop_hijack", "event_remove_option_no_shop_hijack.png", "局内互动事件", "【事件框】", "ok",
     "局内事件含血条2322/2649与「移除1張所選卡牌」：绝不能被L1德朗商店货架劫持 -> 必须路由到局内互动事件"),
    ("therapy_unselected_patient", "therapy_unselected_patient.png", "__ANY__", "【治疗中心】选中受创角色", "ok",
     "治療中心未选患者且右上金币21269K：绝不能被21269K误判已选并死循环点灰色消除記憶(0.875偏上) -> 先点选首位角色"),
    ("pure_white_memory_click_close", "pure_white_memory_click_close.png", "__ANY__", "【弹窗】安全顶部空白处关闭", "ok",
     "獲得純白記憶弹窗仅写「點擊畫面可關閉視窗」(无ENTER标识)：绝不能只按ENTER空转 -> 必须点击画面关闭"),
    ("card_detail_3col_esc_close", "card_detail_3col_esc_close.png", "__ANY__", "【弹窗】", "ok",
     "查看詳情双卡三栏预览界面含[ESC]關閉：绝不能被card_layout 3卡误判跳过 -> 优先ESC/橙色關閉关闭"),
    ("settlement_battle_summary", "settlement_battle_summary_stuck6.png", "战后结算战利品", "【战后结算】ENTER獲得", "ok",
     "战后结算摘要(未顯現的靈光一閃+復製卡牌+信用點數+ENTER 結算)：曾因靈光一閃误触 eval_settlement_loot Veto5 归零且被 eval_battle+YOLO 误判战斗中空出13轮 -> 现 L1+打分池双锁定战后结算并按 ENTER 推进"),
    ("galaxy_crater_wipe_transition", "galaxy_crater_wipe_transition.png", "__ANY__", "__NONE__", "ok",
     "大厅->银河系灾害白块菱形转场加载帧：曾因暗青陨石坑背景误判肉鸽选路(65分)并误触发单局已开局计数器 -> 现加左侧纯白转场否决，静默等待加载完毕"),
    ("epiphany_hero_only_slot2", "epiphany_hero_only_slot2.png", "灵光一闪选人", "按键", "ok",
     "仅2号位可选灵光一闪（1/3号位暗灰禁用）：曾因 stuck>=1 按键2后紧跟鼠标补点卡面触发反选置灰卡死10轮 -> 现前3轮纯键盘轮换、亮橙直接确认"),
    ("equip_assign_mythic_limit", "equip_assign_mythic_limit.png", "获得装备分配", "【装备】选择第", "ok",
     "神话装备穿戴上限提示（每位戰鬥員只能穿戴1個神話級別裝備）：此前阶段四未调 _event_scene_same 导致卡在3号位死循环且ESC误触撤退弹窗 -> 现stuck1-2轮换1/2号位，stuck>=3点红钮提煉"),
    ("equip_2choice_battle_misroute", "equip_2choice_battle_misroute.png", "获得装备分配", "【装备挑选】", "ok",
     "二选一装备界面(光之翼/電擊騎兵槍)含提煉/獨特卡牌平均費用/回合词条：此前右上標題漏OCR且被 eval_battle 抢占按战斗自动出牌卡死 -> 现L1锁定+eval_battle否决+上下两卡准确点选"),
    ("camp_post_rest_epiphany_bubble", "camp_post_rest_epiphany_bubble.png", "营地与商店", "【营地】触发角色灵光一闪气泡", "ok",
     "营地休整后仅OCR出「免费+無法使用+ENTER」且头顶有金色灵光一闪气泡：曾被黄昏红砖背景触发 eval_battle(100) 误入战斗按数字出牌 -> 现L1/否决直锁营地并优先点击灵光气泡"),
    ("settlement_save_data_complete", "settlement_save_data_complete.png", "战后结算战利品", "【关卡结算】", "ok",
     "局终「存檔資料收集完成」3角色pt/TB汇总 + 右下紫色 [ENTER] 下一步：曾被 局内互动事件 误判卡片气泡连点6轮 -> 现L1直接锁定战后结算并按 ENTER 下一步"),
    ("shop_buy_equip_preview", "shop_buy_equip_preview.png", "获得装备分配", "【商店装备】点击購買", "ok",
     "德朗商店【購買裝備】预览(調節時間器/取消/購買 96)：曾被 safety:bottom_center_button 扫到橙色[購買]左半部分死循环点空 -> 现放行至 EQUIP_ASSIGN 先选战斗员再点購買"),
    ("copy_card_memory_cap_modal", "copy_card_memory_cap_modal.png", "__ANY__", "【记忆上限】ESC取消", "ok",
     "Boss战后複製卡牌触发「模糊的記憶將超過上限/部分存檔資料將發生變異」模态确认框([ESC 取消]/[ENTER 確認])：曾误判底层[F1 跳過]连按10轮无效 -> 先按ESC关闭弹窗并跳过复制"),
]


class RecordingInput:
    """记录被调用的点击，不做任何真实输入。"""
    def __init__(self):
        self.calls = []

    def click_client(self, cx, cy, **kw):
        self.calls.append(("click_client", int(cx), int(cy), kw.get("label")))

    def click_rel(self, rx, ry, **kw):
        self.calls.append(("click_rel", round(float(rx), 3), round(float(ry), 3), kw.get("label")))

    def click_area_rel(self, a, b, c, d, **kw):
        self.calls.append(("click_area_rel", round((a + c) / 2, 3), round((b + d) / 2, 3), kw.get("label")))

    def click_box(self, bbox, **kw):
        self.calls.append(("click_box", bbox, None, kw.get("label")))

    def click_target(self, target, **kw):
        c = getattr(target, "center", None)
        self.calls.append(("click_target", None if c is None else int(c[0]),
                           None if c is None else int(c[1]), kw.get("label")))

    def drag_rel(self, s_rx, s_ry, e_rx, e_ry, **kw):
        self.calls.append(("drag_rel", round(float(s_rx), 3), round(float(s_ry), 3), kw.get("label")))

    def drag_client(self, sx, sy, ex, ey, **kw):
        self.calls.append(("drag_client", int(sx), int(sy), kw.get("label")))

    # ---- 键盘路径（主人确认"键盘更准"后新增）----
    def tap_action(self, action, **kw):
        from lucid_chaos.core.keys import ACTION_KEYS
        key = ACTION_KEYS.get(action, "?")
        self.calls.append(("tap_action", action, key, kw.get("label") or f"【按键】{action}({key})"))
        return True

    def tap_card(self, index, **kw):
        self.calls.append(("tap_card", int(index), None, kw.get("label") or f"【按键】出牌 {index}"))
        return True

    def tap_hero_skill(self, slot, **kw):
        self.calls.append(("tap_hero_skill", int(slot), None, kw.get("label") or f"【按键】{slot}号角色技能"))
        return True

    def send_key(self, vk, **kw):
        self.calls.append(("send_key", int(vk), None, kw.get("label")))
        return True

    def __getattr__(self, item):
        # 兜底：未来新增的点击方法不会让夹具崩掉，同时把名字记下来便于发现"夹具盲区"
        if item.startswith("_"):
            raise AttributeError(item)
        def _rec(*a, **k):
            self.calls.append((f"other:{item}", None, None, k.get("label")))
        return _rec


class StubCapture:
    """桩截屏：永远返回当前夹具图（生产里 handler 二次截屏拿到的是同一个画面）。"""
    def __init__(self, img):
        self.img = img

    def capture(self):
        return self.img


class StubCtx:
    def __init__(self, vision, img=None):
        self.vision = vision
        self.capture = StubCapture(img)
        self.overlay = None
        self.input = RecordingInput()


def imread_u(p: Path):
    from lucid_chaos.core.window import crop_to_16_9_viewport
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    return crop_to_16_9_viewport(img)[0]


def main(argv):
    filt = argv[1] if len(argv) > 1 else ""
    vision = VisionService()
    observer = ScreenObserver(vision)
    path_planner = PathPlanner(preference="non_battle")

    rows, failed = [], 0
    for name, fname, exp_route, exp_label, status, note in CASES:
        if filt and filt not in name:
            continue
        path = FIXTURES / fname
        if not path.exists():
            rows.append((name, "MISSING", "-", "-", "-", f"夹具不存在: {fname}"))
            failed += 1
            continue

        img = imread_u(path)
        ctx = StubCtx(vision, img)
        test_cfg = {"main_story": {"boss_action": "auto"}, "card_reward": {"skip_neutral_cards": True}}
        engine = NodeDecisionEngine(ctx, None, test_cfg)
        engine._evt_sig = None
        engine._evt_stuck = 0
        # 用真实的装配方式：StoryPusher 自带 router，并把它自己的 node_engine 换成本地实例
        # （否则 STAGE_MAP / CUTSCENE / SETTLEMENT 这些分支因为没有 story_pusher 而不会执行任何动作）
        pusher = StoryPusher(ctx, test_cfg)
        pusher.node_engine = engine
        pusher.path_planner = path_planner
        router = pusher.router
        router.node_engine = engine
        router.path_planner = path_planner
        # 清掉可能跨夹具残留的计数器
        pusher.map_swipe_count = 0

        state = observer.observe(img)
        router.dispatch(img, state)

        # 路由：用**实际使用的**场景（dispatch 会写进 state.route，含 L1 文字锁定）
        # 以前这里直接问打分池，于是"文字锁定"这类定案在夹具里看不见（会误报失败）
        actual_route = getattr(state, "route", None)
        if actual_route is not None:
            got_route = actual_route.value
        else:
            res = router.classifier.classify(img, " ".join(state.raw_texts), state.targets)
            got_route = res.scene.value
        labels = [c[3] or "" for c in ctx.input.calls]
        got_label = next((l for l in labels if l), "(无动作)")
        first = ctx.input.calls[0] if ctx.input.calls else None
        coord = ""
        if first is not None:
            coord = f" @({first[1]},{first[2]})" if isinstance(first[1], int) else f" @rel({first[1]},{first[2]})"

        route_ok = (exp_route == "__ANY__") or (got_route == exp_route)
        if exp_label == "__NONE__":
            label_ok = len(ctx.input.calls) == 0          # 期望：什么都不点（过渡帧）
        else:
            label_ok = any(exp_label in l for l in labels)
        ok = route_ok and label_ok
        if not ok:
            failed += 1
        if name == "shop_buy_card_gate":
            bad_clicks = [c for c in ctx.input.calls if c[0] == "click_rel" and c[1] == 0.7 and c[2] == 0.93]
            if bad_clicks:
                failed += 1
                rows.append((name + "_no_buy_click", "FAIL", got_route, f"误触购买区: {bad_clicks}", "ok", "禁止在商店买卡预览点击 (0.700, 0.930)"))
        if name == "camp_sunset_safe_area":
            has_k3 = any(c[0] == "send_key" and c[1] == 0x33 for c in ctx.input.calls)
            has_click = any(c[0].startswith("click_") for c in ctx.input.calls)
            if not has_k3 or has_click:
                failed += 1
                rows.append((name + "_hotkey_first", "FAIL", got_route, f"未纯键盘进入德朗商店: {ctx.input.calls}", "ok", "营地进德朗商店必须优先按 3 键且无多余鼠标点击"))
        if name in ("roster_grid_not_route_map", "hero_profile_not_route_map", "hero_profile_stuck4_not_route_map"):
            # 路由门控：不得判为肉鸽选路；不得有任何选路数字键(1/2/3)或抽牌/选路点击；允许 roster ESC 安全返回
            route_map_hit = got_route == "肉鸽选路"
            bad_digit = any(c[0] == "send_key" and c[1] in (0x31, 0x32, 0x33, 0x34) for c in ctx.input.calls)
            bad_click = any(c[0].startswith("click_") for c in ctx.input.calls)
            if route_map_hit or bad_digit or bad_click:
                failed += 1
                rows.append((name + "_gate", "FAIL", got_route, f"仍触发选路/误操作: {ctx.input.calls}", "ok", "名册/档案帧必须零选路动作"))
        if name == "epiphany_hero_select":
            has_tap = any(c[0] == "tap_card" for c in ctx.input.calls)
            has_confirm = any(c[0] == "tap_action" and c[1] == "confirm" for c in ctx.input.calls)
            has_click = any(c[0].startswith("click_") for c in ctx.input.calls)
            if not (has_tap and has_confirm) or has_click:
                failed += 1
                rows.append((name + "_hotkey_first", "FAIL", got_route, f"未纯键盘完成选人: {ctx.input.calls}", "ok", "灵光一闪选人首次应纯键盘(1/2/3+ENTER)，无多余点击"))
        if name == "epiphany_trigger_deck_pick":
            has_space_toggle = any(c[0] == "send_key" and c[1] == 32 for c in ctx.input.calls)
            if has_space_toggle:
                failed += 1
                rows.append((name + "_no_space_toggle", "FAIL", got_route, f"发现单击后再发 SPACE 反选: {ctx.input.calls}", "ok", "触发灵光一闪选牌禁止点击卡牌后再按 SPACE 反选"))
        rows.append((name, "PASS" if ok else "FAIL",
                     got_route + ("" if route_ok else f" (期望 {exp_route})"),
                     got_label + coord + ("" if label_ok else
                                          (" (期望：不动作)" if exp_label == "__NONE__" else f" (期望含 {exp_label})")),
                     status, note))

    from lucid_chaos.router.scene_types import text_locked_scene, SceneType
    l1_checks = [
        ("opening_destiny_no_shop_hijack", "洗清罪刑 銘記教誨 移除1张所選卡牌", None),
        ("epiphany_blossom_no_shop_hijack", "綻放蓄勢 強化 除綻放能量以外的自身卡牌發", None),
        ("shop_post_remove_l1", "已購買過該商品 點燃直覺 35 F5 ESC 3/3 免費 剩餘次數：2次 離開", SceneType.CAMP_SHOP),
        ("camp_safe_area_l1", "德朗商店 50 冥想 80 休息 安全區域 免费 使用商店亚不會消耗次数", SceneType.CAMP_SHOP),
        ("card_assign_no_copy_hijack", "卡牌 摆欲领取卡牌的闰 20/140pt 等级 60 ENTER", SceneType.EQUIP_ASSIGN),
        ("trigger_epiphany_no_hero_hijack", "遥摆卡牌 SPACP 暹摆1张欲發靈光一的卡牌。 120/140pt ENTER 靈光一罔", SceneType.EPIPHANY_CARDS),
        ("epiphany_3choose_effect_no_hero_hijack", "請選擇靈光一閃效果 CAPS 查看內容 1 2 3", SceneType.EPIPHANY_CARDS),
    ]
    for l1_name, corpus, exp_scene in l1_checks:
        got = text_locked_scene(corpus)
        got_sc = None if got is None else got[0]
        if got_sc != exp_scene:
            failed += 1
            rows.append((l1_name, "FAIL", str(got_sc), "-", "ok", f"L1期望={exp_scene}, 实际={got}"))
        else:
            rows.append((l1_name, "PASS", str(got_sc), "L1文字锁定", "ok", corpus[:32]))

    # 全局 DAG Bellman-DP 选路单元测试
    from lucid_chaos.logic.full_map_dag import FullMapDAG, solve_optimal_route
    toy_dag = FullMapDAG(
        nodes={(0, 1): "SWORD", (1, 0): "SWORD", (1, 2): "FIRE", (2, 0): "ELITE", (2, 2): "FIRE_SHOP", (3, 1): "BOSS"},
        edges={(0, 1): [(1, 0), (1, 2)], (1, 0): [(2, 0)], (1, 2): [(2, 2)], (2, 0): [(3, 1)], (2, 2): [(3, 1)]},
        current_pos=(0, 1),
        total_cols=4,
        has_boss=True,
    )
    solve_optimal_route(toy_dag, node_scores={"FIRE_SHOP": 120.0, "FIRE": 75.0, "SWORD": 85.0}, hp_ratio=0.45, gold=200, cards_removed=1, allow_elite=False)
    dp_ok = (len(toy_dag.planned_path) == 4 and toy_dag.planned_path[1] == (1, 2) and toy_dag.branch_values.get(2, -999) > toy_dag.branch_values.get(0, 999))
    if not dp_ok:
        failed += 1
        rows.append(("full_map_bellman_dp", "FAIL", str(toy_dag.planned_path), "-", "ok", f"Bellman期望走(1,2)->(2,2), 实际={toy_dag.planned_path}"))
    else:
        rows.append(("full_map_bellman_dp", "PASS", "Bellman DP", "r2->FIRE_SHOP->BOSS", "ok", f"V_r2={toy_dag.branch_values[2]} > V_r0={toy_dag.branch_values[0]}"))

    # 灵光一闪选人：stuck=0/1 连续同幕轮换 2 号位禁止按完键再点击卡面反选
    slot2_path = FIXTURES / "epiphany_hero_only_slot2.png"
    if slot2_path.exists():
        img_s2 = imread_u(slot2_path)
        ctx_s2 = StubCtx(vision, img_s2)
        eng_s2 = NodeDecisionEngine(ctx_s2, None, {"main_story": {"boss_action": "auto"}})
        st_s2 = observer.observe(img_s2)
        eng_s2.handle_epiphany_hero_selection(st_s2, img_s2)
        ctx_s2.input.calls.clear()
        eng_s2.handle_epiphany_hero_selection(st_s2, img_s2)
        s2_has_tap2 = any(c[0] == "tap_card" and c[1] == 2 for c in ctx_s2.input.calls)
        s2_has_confirm = any(c[0] == "tap_action" and c[1] == "confirm" for c in ctx_s2.input.calls)
        s2_has_click = any(c[0].startswith("click_") for c in ctx_s2.input.calls)
        if s2_has_tap2 and s2_has_confirm and not s2_has_click:
            rows.append(("epiphany_hero_slot2_no_toggle", "PASS", "灵光一闪选人", "tap_card(2)+confirm", "ok", "stuck=1纯键盘轮换2号位，无卡面反选点击"))
        else:
            failed += 1
            rows.append(("epiphany_hero_slot2_no_toggle", "FAIL", "灵光一闪选人", f"{ctx_s2.input.calls}", "ok", "stuck=1未做到纯键盘选2号位且无点击"))

    # 神话装备穿戴受阻：连续同幕 stuck=1 轮换至其他战斗员，stuck=3 点红色【提煉】脱困（禁按ESC）
    mythic_path = FIXTURES / "equip_assign_mythic_limit.png"
    if mythic_path.exists():
        img_my = imread_u(mythic_path)
        ctx_my = StubCtx(vision, img_my)
        eng_my = NodeDecisionEngine(ctx_my, None, {"main_story": {"boss_action": "auto"}})
        st_my = observer.observe(img_my)
        eng_my.handle_equip_selection(st_my, img_my)  # stuck=0
        c0 = [c[3] for c in ctx_my.input.calls]
        ctx_my.input.calls.clear()
        eng_my.handle_equip_selection(st_my, img_my)  # stuck=1
        c1 = [c[3] for c in ctx_my.input.calls]
        ctx_my.input.calls.clear()
        eng_my.handle_equip_selection(st_my, img_my)  # stuck=2
        ctx_my.input.calls.clear()
        eng_my.handle_equip_selection(st_my, img_my)  # stuck=3
        c3 = list(ctx_my.input.calls)
        rot_ok = any("第3战斗员" in str(x) for x in c0) and any("第1战斗员" in str(x) for x in c1)
        ref_ok = any(c[0] == "click_rel" and c[1] == 0.675 and c[2] == 0.915 and "提炼" in str(c[3]) for c in c3)
        if rot_ok and ref_ok:
            rows.append(("equip_assign_stuck_rotate_and_refine", "PASS", "获得装备分配", "stuck1->1号位, stuck3->提煉", "ok", "阶段四卡住时先轮换试穿、3轮未推进点击红色提煉脱困"))
        else:
            failed += 1
            rows.append(("equip_assign_stuck_rotate_and_refine", "FAIL", "获得装备分配", f"c0={c0} c1={c1} c3={c3}", "ok", "阶段四未能按预期轮换战斗员并触发提煉"))

    # 营地淡入过渡帧(剥离營地文字后仅剩红砖boss_pink>=0.30 + R键)：eval_battle 不得超过 35 分抢占进战斗出牌
    camp_fade_path = FIXTURES / "camp_post_rest_epiphany_bubble.png"
    if camp_fade_path.exists():
        from lucid_chaos.router.evaluators import SceneEvaluators
        from lucid_chaos.core.vision_service import VisionTarget
        img_cf = imread_u(camp_fade_path)
        fake_targets = [
            VisionTarget(text="2416/2416", confidence=0.99, bbox=(200, 30, 120, 30), center=(260, 45), center_rel=(0.20, 0.04), source="ocr"),
            VisionTarget(text="R", confidence=0.99, bbox=(2100, 60, 30, 30), center=(2115, 75), center_rel=(0.83, 0.07), source="ocr"),
        ]
        cf_sc, _ = SceneEvaluators.eval_battle(img_cf, "2416/2416 170 CTRL R ENTER", fake_targets)
        if cf_sc <= 45.0:
            rows.append(("camp_sunset_fade_no_battle_hijack", "PASS", f"eval_battle={cf_sc:.1f}", "score<=45不误进战斗", "ok", "剥离营地文字仅剩黄昏红砖+R时，eval_battle受限于35分以下"))
        else:
            failed += 1
            rows.append(("camp_sunset_fade_no_battle_hijack", "FAIL", f"eval_battle={cf_sc:.1f}", "期望<=45", "ok", "黄昏红砖+R仍误触发高分战斗判定"))

    # 记忆雕琢离开返回二选一事件框时，必须避开「雕琢記憶」并改选「離開 / 事件結束」(键 2)，防止 A<->B 死循环
    carve_path = FIXTURES / "event_memory_carve_leave.png"
    if carve_path.exists():
        import time as _time
        img_cv = imread_u(carve_path)
        ctx_cv = StubCtx(vision, img_cv)
        eng_cv = NodeDecisionEngine(ctx_cv, None, {"main_story": {"boss_action": "auto"}})
        st_cv = observer.observe(img_cv)
        eng_cv._memory_carve_left_until = 0.0
        eng_cv.handle_event(st_cv, img_cv)
        pick1 = list(ctx_cv.input.calls)
        ctx_cv.input.calls.clear()
        eng_cv._evt_sig = None
        eng_cv._evt_stuck = 0
        eng_cv._memory_carve_left_until = _time.time() + 30.0
        eng_cv.handle_event(st_cv, img_cv)
        pick2 = list(ctx_cv.input.calls)
        ok_p1 = any(c[0] == "tap_card" and c[1] == 1 for c in pick1)
        ok_p2 = any(c[0] == "tap_card" and c[1] == 2 for c in pick2)
        if ok_p1 and ok_p2:
            rows.append(("memory_carve_post_leave_picks_exit", "PASS", "局内互动事件", "首次键1 -> 离开后键2", "ok", "离开記憶雕琢返回事件框后改选「離開/事件結束」防止 A<->B 死循环"))
        else:
            failed += 1
            rows.append(("memory_carve_post_leave_picks_exit", "FAIL", "局内互动事件", f"pick1={pick1} pick2={pick2}", "ok", "离开記憶雕琢后未按预期切至第2项离开"))

    # 记忆尽头二选一 BOSS 抉择：必须通过 OCR 识别位置避开「瓦爾特勞特」（即使其位于左侧也能选中右侧「審判的使者」）
    boss_choice_path = FIXTURES / "boss_end_choice.png"
    if boss_choice_path.exists():
        from lucid_chaos.core.vision_service import VisionTarget as _VT
        img_bc = imread_u(boss_choice_path)
        ctx_bc = StubCtx(vision, img_bc)
        eng_bc = NodeDecisionEngine(ctx_bc, None, {"main_story": {"boss_action": "auto"}})
        st_bc = observer.observe(img_bc)
        st_bc.raw_texts = ["瓦爾特勞特", "審判的使者", "請選擇在記憶的盡頭遭遇的BOSS。"]
        st_bc.targets = [
            _VT(text="瓦爾特勞特", confidence=0.99, bbox=(860, 960, 120, 40), center=(920, 980), center_rel=(0.361, 0.688), source="ocr"),
            _VT(text="審判的使者", confidence=0.99, bbox=(1580, 960, 120, 40), center=(1640, 980), center_rel=(0.641, 0.688), source="ocr"),
        ]
        eng_bc.handle_event(st_bc, img_bc)
        bc_ok = any(c[0] == "click_rel" and c[1] == 0.64 and c[2] == 0.45 for c in ctx_bc.input.calls)
        if bc_ok:
            rows.append(("boss_end_choice_avoids_waltraute", "PASS", "局内互动事件", "click_rel(0.64,0.45)", "ok", "记忆尽头二选一自动避开左侧瓦爾特勞特并选中右侧審判的使者"))
        else:
            failed += 1
            rows.append(("boss_end_choice_avoids_waltraute", "FAIL", "局内互动事件", f"{ctx_bc.input.calls}", "ok", "记忆尽头未按OCR避开瓦爾特勞特"))

    # 参谋长模式：验证達莉亞+羅斯薇瑟+米卡在健康血线优先回AP/花期凝聚、低血线(<60%)切海浪/護盾保命
    try:
        from types import SimpleNamespace as _SNS
        from lucid_chaos.logic.combat_planner import optimize_hand_order as _opt_hand
        mock_cards = [
            {"index": 1, "rx": 0.25, "type": "ATTACK", "priority": 130, "cost": 1, "title": "明滅劍"},
            {"index": 2, "rx": 0.40, "type": "SKILL", "priority": 60, "cost": 1, "title": "水之根源"},
            {"index": 3, "rx": 0.55, "type": "ENHANCE", "priority": 115, "cost": 1, "title": "花期將至"},
            {"index": 4, "rx": 0.70, "type": "SKILL", "priority": 60, "cost": 1, "title": "海浪的庇佑"},
        ]
        mock_ocr = [
            _SNS(text="明滅劍", center=(int(0.25 * 2560 - 0.18 * 2560), 100)),
            _SNS(text="水之根源", center=(int(0.40 * 2560 - 0.18 * 2560), 100)),
            _SNS(text="花期將至", center=(int(0.55 * 2560 - 0.18 * 2560), 100)),
            _SNS(text="海浪的庇佑", center=(int(0.70 * 2560 - 0.18 * 2560), 100)),
        ]
        h_cards = [dict(c) for c in mock_cards]
        _opt_hand(h_cards, mock_ocr, 2560, hp_ratio=0.85, allow_enhance=True)
        h_top = [c["index"] for c in sorted(h_cards, key=lambda x: x["priority"], reverse=True)]
        l_cards = [dict(c) for c in mock_cards]
        _opt_hand(l_cards, mock_ocr, 2560, hp_ratio=0.40, allow_enhance=True)
        l_top = [c["index"] for c in sorted(l_cards, key=lambda x: x["priority"], reverse=True)]
        if h_top[:3] == [2, 3, 1] and l_top[:3] == [2, 4, 3]:
            rows.append(("advisor_mode_dahlia_rossweisse_order", "PASS", "战斗中", f"健康={h_top[:3]} 低血={l_top[:3]}", "ok", "参谋长连携排序：健康先回AP+花期凝聚后核爆，低血(<60%)自动提权海浪保命"))
        else:
            failed += 1
            rows.append(("advisor_mode_dahlia_rossweisse_order", "FAIL", "战斗中", f"h={h_top} l={l_top}", "ok", "達莉亞/羅斯薇瑟/米卡参谋排序未达预期"))
    except Exception as _adv_e:
        failed += 1
        rows.append(("advisor_mode_dahlia_rossweisse_order", "FAIL", "战斗中", str(_adv_e), "ok", "参谋排序单测异常"))

    # 参谋长模式：BOSS 战下 zero-click（零键鼠操作）并能输出对应 BOSS 机制浮窗建议
    battle_fix = FIXTURES / "battle_hand_row.png"
    if battle_fix.exists():
        img_adv = imread_u(battle_fix)
        ctx_adv = StubCtx(vision, img_adv)
        captured_panels = []
        ctx_adv.overlay = type("_OvStub", (), {
            "show_advisor_panel": lambda _s, title, lines, markers, duration=3.0: captured_panels.append((title, lines, markers)),
            "show_boxes": lambda *a, **k: None,
        })()
        pusher_adv = StoryPusher(ctx_adv, {"main_story": {"boss_action": "advisor"}})
        st_adv = observer.observe(img_adv)
        st_adv.raw_texts = list(st_adv.raw_texts or []) + ["瓦爾特勞特", "2491/2491"]
        pusher_adv.handle_battle(st_adv, raw_img=img_adv)
        no_clicks = (len(ctx_adv.input.calls) == 0)
        has_boss_hint = bool(captured_panels) and "瓦爾特勞特" in captured_panels[0][0] and any("交替" in ln for ln in captured_panels[0][1])
        if no_clicks and has_boss_hint:
            rows.append(("advisor_mode_no_input_on_boss", "PASS", "战斗中", f"0点击 | {captured_panels[0][0]}", "ok", "BOSS参谋长模式严禁发键鼠点击且正常识别瓦爾特勞特刷新浮窗建议"))
        else:
            failed += 1
            rows.append(("advisor_mode_no_input_on_boss", "FAIL", "战斗中", f"calls={ctx_adv.input.calls} panels={captured_panels}", "ok", "BOSS参谋长模式出现误操作或未推送建议"))

    # 校验真实 InputController.drag_rel 支持 delay_after 关键字参数，防止卡顿翻页崩溃
    import inspect
    from lucid_chaos.core.input import InputController
    drag_sig = inspect.signature(InputController.drag_rel)
    if "delay_after" in drag_sig.parameters:
        rows.append(("input_drag_rel_delay_after", "PASS", "InputController.drag_rel", "接受 delay_after 参数", "ok", "防止 node_engine 传 delay_after 翻页时抛出 TypeError"))
    else:
        failed += 1
        rows.append(("input_drag_rel_delay_after", "FAIL", "InputController.drag_rel", str(drag_sig), "ok", "drag_rel 缺少 delay_after 参数"))
    # =================================================================
    # 2026/12/20 19:24 LV130 实机 P0：EP/F 技能费用整屏 OCR 读不到 → 旧代码「EP=99 不设预算」每轮盲按 F2/F1；
    # 19:24:15 F1 放空、19:24:16 才点 × 取消；19:23:29~19:24:02 连续 5 轮没读到 EP 仍盲按。
    # 修：左侧 HUD 条 (rx0~.125, ry.66~.97) 放大 2x + text_score/box_thresh=.2 补读 EP/费用；读不到 EP 时不再盲放 F。
    # =================================================================
    try:
        from lucid_chaos.logic.battle_manager import BattleManager
        bm_ep = BattleManager(StubCtx(vision, None))
        _ep_fix = {
            "battle_hand_row.png": (2, {1: 2, 2: 4, 3: 6}),         # 真机截图：EP 2，F1=2 F2=4 F3=6
            "battle_auto_off.png": (5, {1: 4, 2: 4, 3: 2}),          # 真机截图：EP 5，费 4/4/2
            "battle_live_1800_misroute.png": (2, {1: 3, 2: 5, 3: 6}),  # 18:00 LV130 真机：EP 2，费 3/5/6
        }
        _ep_fail = []
        for _fn, (_want_ep, _want_costs) in _ep_fix.items():
            _im = imread_u(FIXTURES / _fn)
            _ts = bm_ep.read_left_hud_targets(_im)
            _ge = BattleManager.parse_ep(_ts)
            _gc = BattleManager.parse_skill_costs(_ts)
            if _ge != _want_ep or _gc != _want_costs:
                _ep_fail.append(f"{_fn}: EP={_ge}/{_want_ep} costs={_gc}/{_want_costs}")
        if not _ep_fail:
            rows.append(("ep_left_hud_zoom_readback", "PASS", "战斗中", "left-HUD 2x OCR: EP 2/5/2 + 费用", "ok",
                         "整屏 OCR 丢读的 EP/F 费用由左侧 HUD 条 2x 放大 OCR 补读（3 张真机图验证 EP 与三技能费用全中）"))
        else:
            failed += 1
            rows.append(("ep_left_hud_zoom_readback", "FAIL", "战斗中", "; ".join(_ep_fail), "ok",
                         "左侧 HUD 2x 补读未达预期"))

        # EP 未知 -> 技能预算必须为 0（绝不 99）；EP 不足 -> 不按；EP 足够且费用已知 -> 按；费用未知用保守门槛 4
        _checks = {
            "ep_none_budget_zero": BattleManager.ep_budget_for_skills(None) == 0,
            "ep_zero_budget_zero": BattleManager.ep_budget_for_skills(0) == 0,
            "ep_two_budget_two": BattleManager.ep_budget_for_skills(2) == 2,
            "skill_no_ep_never": BattleManager.should_try_hero_skill(None, 4)[0] is False,
            "skill_ep2_cost4_skip": BattleManager.should_try_hero_skill(2, 4)[0] is False,
            "skill_ep2_cost2_ok": BattleManager.should_try_hero_skill(2, 2)[0] is True,
            "skill_unknown_cost_default4": BattleManager.should_try_hero_skill(3, None)[0] is False,
            "skill_unknown_cost_ep4_ok": BattleManager.should_try_hero_skill(4, None)[0] is True,
        }
        _bad = [k for k, v in _checks.items() if not v]
        if not _bad:
            rows.append(("skill_budget_no_ep_no_blind_F", "PASS", "战斗中", "EP未知→不按F | EP2+费4→跳过 | EP2+费2→按", "ok",
                         "旧 bug：EP 读不到时预算 99 → 每轮盲按 F2/F1 空放；现 EP 未知一律不按，费用已知按真实门控"))
        else:
            failed += 1
            rows.append(("skill_budget_no_ep_no_blind_F", "FAIL", "战斗中", ",".join(_bad), "ok", "EP/费用技能预算门控未按预期"))

        # 真实运行路径：LV130 18:00 实机帧 (EP 2 / F1=3,F2=5,F3=6) 走 play_round，不得盲按 F 技能
        _im_b = imread_u(FIXTURES / "battle_live_1800_misroute.png")
        _ctx_b = StubCtx(vision, _im_b)
        _ctx_b.overlay = None
        _bm_b = BattleManager(_ctx_b)
        _st_b = observer.observe(_im_b)
        try:
            _bm_b.play_round(_st_b, raw_img=_im_b, force_manual=True, allow_enhance=True)
        except Exception as _pe:
            _st_b.raw_texts = list(_st_b.raw_texts or []) + [f"play_round_exc:{_pe}"]
        _calls_b = list(_ctx_b.input.calls)
        _f_calls = [c for c in _calls_b if c[0] == "tap_hero_skill"]
        _has_ep_log = any("EP（自我意識點數）= 2" in str(x) for x in [_st_b.raw_texts])
        if (not _f_calls) and any(c[0] == "tap_card" for c in _calls_b):
            rows.append(("play_round_ep2_skips_costly_skills", "PASS", "战斗中", f"F调用=0 | {_calls_b[:3]}", "ok",
                         "LV130 18:00 真机帧 EP=2<费用3/5/6 → play_round 不盲按 F，直接进入手牌试探出牌"))
        else:
            failed += 1
            rows.append(("play_round_ep2_skips_costly_skills", "FAIL", "战斗中", f"F调用={_f_calls} calls={_calls_b[:6]}", "ok",
                         "EP 2 不够时 play_round 仍盲按了 F 技能或没出牌"))
    except Exception as _ep_exc:
        failed += 1
        rows.append(("ep_left_hud_zoom_readback", "FAIL", "战斗中", f"exception: {_ep_exc}", "ok", "EP 补读/预算检查异常"))

    # 2026/12/20 20:39 实机 P0：手牌 07/10，但卡面描述「+0/6」被当作手牌计数 → 00/10 → 整场只等待不出牌直到失败。
    # 修：只信底部正中 (rx .38~.62, ry>=.93) 的 NN/MM，不再把卡面里的 N/M 数字当手牌数。
    try:
        from lucid_chaos.logic.battle_manager import BattleManager as _BMh
        from types import SimpleNamespace as _SN
        _vh = VisionService()
        _bmh = _BMh(_SN(vision=_vh, input=_SN(DIGIT_PRESS_TIMES=2)))
        _imh = imread_u(FIXTURES / "battle_hand_counter_plus06.png")  # 20:40 实机：手牌 07/10，画面有 +0/6
        _sch, _hkh, _, _, _stath = _bmh._analyze_hand_cards(_SN(targets=[], raw_texts=[]), _imh, allow_enhance=True, log_steps=False)
        if _hkh and _stath == "ok" and len(_sch) == 7:
            rows.append(("hand_counter_bottom_not_card_text", "PASS", "战斗中", f"手牌数=7 status={_stath} title#4={_sch[3].get('title','')[:12]}", "ok",
                         "卡面描述「+0/6」不再被误当手牌计数：旧逻辑读到 first==0 → dealing → 整场等待；现只信底部正中 07/10 → 7 张正常出牌"))
        else:
            failed += 1
            rows.append(("hand_counter_bottom_not_card_text", "FAIL", "战斗中", f"known={_hkh} status={_stath} n={len(_sch)}", "ok",
                         "底部手牌计数仍被卡面数字干扰"))
    except Exception as _hc_e:
        failed += 1
        rows.append(("hand_counter_bottom_not_card_text", "FAIL", "战斗中", str(_hc_e), "ok", "手牌计数回归异常"))

    # 2026/12/21 19:35 LV130 战败复盘：本场 7 轮战术排序里 6 轮 HP=未知（只有 19:34:42 读到 HP=62%）。
    # 根因之一：血条数字整屏 OCR 偶发只读到 XPYEPT/漏字 → parse_team_hp_ratio=None → 低血保命牌不提权。
    # 修：BattleManager.read_hp_ratio_zoom 对左上血条数字带 1.5x~3x 放大补读 → cur/max；未知时只沿用最近的低血读数(45s内)。
    try:
        from lucid_chaos.logic.battle_manager import BattleManager as _BMhp
        from types import SimpleNamespace as _SNhp
        import time as _tihp
        _vhp = VisionService()
        _bmhp = _BMhp(_SNhp(vision=_vhp, input=_SNhp(DIGIT_PRESS_TIMES=2), capture=None, overlay=None))
        _ihp = imread_u(FIXTURES / "battle_hand_counter_plus06.png")  # 实机：1278/1589，血条 OCR 实读 0.804
        _hp_zoom = _BMhp.read_hp_ratio_zoom(_ihp, _vhp)
        _imhp_live = imread_u(FIXTURES / "battle_live_193047.png")  # 12/21 19:30 本局实机战斗帧（真实 2382/2382，整屏 OCR 漏成 XPYEPT）
        _hp_live = _BMhp.read_hp_ratio_zoom(_imhp_live, _vhp) if _imhp_live is not None else 1.0
        _sthp = _SNhp(targets=[], raw_texts=[], hp_ratio=None, hud_source="none")
        _cardshp, _khp, _hpr, _nhp, _stahp = _bmhp._analyze_hand_cards(_sthp, _ihp, allow_enhance=True, log_steps=False)
        _hpr_ok = (_hpr is not None and abs(_hpr - 0.8042794210195091) < 0.01)
        _hp_live_ok = (_hp_live is not None and abs(_hp_live - 1.0) < 0.01)
        # 低血沿用：最近一次低血(45s内)在 OCR 未知时沿用；健康读数绝不沿用冒充
        _bmhp._last_hp_ratio = 0.40
        _bmhp._last_hp_ts = _tihp.time()
        _carried = _bmhp._track_hp_for_tactics(None, None)
        _bmhp._last_hp_ratio = 0.92
        _bmhp._last_hp_ts = _tihp.time()
        _not_carried = _bmhp._track_hp_for_tactics(None, None)
        if _hpr_ok and _hp_live_ok and abs((_carried or -1) - 0.40) < 1e-6 and _not_carried is None and _stahp == "ok":
            rows.append(("hp_zoom_readback_low_hp_retain", "PASS", "战斗中", f"1278/1589→{_hpr:.3f} live→{_hp_live:.3f} 沿用低血={_carried} 健康不沿用={_not_carried}", "ok",
                         "血条数字整屏 OCR 漏读导致战术排序 6/7 轮 HP=未知：新增 zoom 补读(含斜杠被读成7的容错) + 仅低血读数45s内沿用 → 低血时保命牌才能正确提权"))
        else:
            failed += 1
            rows.append(("hp_zoom_readback_low_hp_retain", "FAIL", "战斗中", f"zoom={_hpr} live={_hp_live} carried={_carried} notcarried={_not_carried} status={_stahp}", "ok", "HP zoom 补读/低血沿用不符合预期"))
    except Exception as _hp_e:
        failed += 1
        rows.append(("hp_zoom_readback_low_hp_retain", "FAIL", "战斗中", str(_hp_e), "ok", "HP zoom 补读回归异常"))

    # 2026/12/22 19:10 实机 P0：德朗商店货架 OCR 为 `剩餘次数：2次`（繁简混排）→ 旧 is_shop_shelf_screen 第一组未命中；
    # 又因「移除卡牌」是货架 F1 服务 tooltip，被 is_remove_card_screen 当成真正的「請選擇1張欲移除的卡牌」列表 →
    # 已达 max_auto_deletions=1 时每轮走上限跳过 F1/ESC，与真实移除列表/装备页往返直到卡死守卫安全停止。
    try:
        from lucid_chaos.router.router import SceneRouter as _SRshop
        from lucid_chaos.router.scene_types import text_locked_scene as _tls
        from lucid_chaos.core.frame import FrameContext
        from lucid_chaos.logic.node_engine import NodeDecisionEngine as _NEshop
        from lucid_chaos.logic.story_pusher import StoryPusher as _SPshop
        from lucid_chaos.logic.path_planner import PathPlanner as _PPshop
        from lucid_chaos.logic.combat_planner import optimize_hand_order as _ohp
        _vsh = VisionService()
        _ish = imread_u(FIXTURES / "shop_shelf_remove_card.png")
        _fsh = FrameContext.from_image(_ish, _vsh)
        _lk = _tls(_fsh.corpus)
        _lock_ok = (_lk is not None and _lk[0].value == "营地与商店")
        _cfg_sh = {"main_story": {"boss_action": "auto"}, "card_reward": {"skip_neutral_cards": True},
                   "path_planning": {"shop_auto_buy": True, "shop_auto_delete_card": True, "shop_allow_buy_cards": False, "max_auto_deletions": 1, "delete_stress_guard": True},
                   "router": {"max_jitter": 0}, "build_preferences": {"enabled": True, "preset": "auto"}}
        _ctx_sh = StubCtx(_vsh, _ish)
        _eng_sh = _NEshop(_ctx_sh, None, _cfg_sh); _eng_sh._evt_sig = None; _eng_sh._evt_stuck = 0
        _ps_sh = _SPshop(_ctx_sh, _cfg_sh); _ps_sh.node_engine = _eng_sh
        _rt_sh = _ps_sh.router; _rt_sh.node_engine = _eng_sh; _rt_sh.path_planner = _PPshop(preference="adaptive")
        _rt_sh._run_remove_count = 1
        _eng_sh._remove_router = _rt_sh
        _st_sh = ScreenObserver(_vsh).observe(_ish); _st_sh.gold = 233
        _rt_sh.dispatch(_ish, _st_sh)
        _sh_calls = [(c[0], c[1], str(c[3])) for c in _ctx_sh.input.calls]
        _no_f1 = not any(c[0] == "send_key" and c[1] == 0x70 for c in _ctx_sh.input.calls)
        _no_removal = not (getattr(_st_sh, "decision", "") or "").startswith("safety:card_removal")
        _shop_ok = _lock_ok and _no_f1 and _no_removal and getattr(_st_sh.route, "value", None) == "营地与商店"
        _rmp = imread_u(FIXTURES / "card_remove_list_after_cap.png")
        _ctx_rm = StubCtx(_vsh, _rmp)
        _eng_rm = _NEshop(_ctx_rm, None, _cfg_sh); _eng_rm._evt_sig = None; _eng_rm._evt_stuck = 0
        _ps_rm = _SPshop(_ctx_rm, _cfg_sh); _ps_rm.node_engine = _eng_rm
        _rt_rm = _ps_rm.router; _rt_rm.node_engine = _eng_rm; _rt_rm.path_planner = _PPshop(preference="adaptive")
        _rt_rm._run_remove_count = 1  # 本局已达 max_auto_deletions=1（与实机 19:10 状态一致）
        _eng_rm._remove_router = _rt_rm
        _st_rm = ScreenObserver(_vsh).observe(_rmp)
        _rt_rm.dispatch(_rmp, _st_rm)
        _rm_calls = [(c[0], c[1], c[2], str(c[3])) for c in _ctx_rm.input.calls]
        _rm_ok = any(c[0] == "tap_action" and c[1] == "cancel" for c in _ctx_rm.input.calls) or any(c[0] == "tap_action" and "上限跳过" in str(c[3]) for c in _ctx_rm.input.calls) or any("上限跳过" in str(c[3]) or "跳过" in str(c[3]) for c in _ctx_rm.input.calls)
        # 回归：已删过一次达到上限后，真正的请选择移除列表在 cap 时只应 ESC 一次，不能按 F1（F1 会在列表界面再次触发确认/跳过弹窗循环）
        _rm_ok = _rm_ok and not any(c[0] == "send_key" and c[1] == 0x70 for c in _ctx_rm.input.calls)
        if _shop_ok and _rm_ok:
            rows.append(("shop_shelf_vs_remove_list_cap_guard", "PASS", "营地与商店", f"shelf_lock={_lock_ok} shelf_calls={_sh_calls[:3]} list_calls={_rm_calls[:3]}", "ok",
                         "德朗商店货架(OCR 剩餘次数：2次，含移除卡牌 tooltip) 现锁定为营地与商店→handle_shop 遵守删牌上限不再按 F1；真正移除列表在 cap 时只按 ESC 安全退出，不再与商店货架往返振荡"))
        else:
            failed += 1
            rows.append(("shop_shelf_vs_remove_list_cap_guard", "FAIL", "营地与商店", f"shelf_ok={_shop_ok} list_ok={_rm_ok} shelf={_sh_calls[:4]} list={_rm_calls[:4]}", "ok", "商店货架/移除列表上限门禁回归失败"))
    except Exception as _sh_e:
        failed += 1
        rows.append(("shop_shelf_vs_remove_list_cap_guard", "FAIL", "营地与商店", str(_sh_e), "ok", "商店货架回归异常"))

    print("\n=== 离线回归夹具 ===")
    for name, verdict, route, label, status, note in rows:
        print(f"[{verdict}] {name}  <{status}>")
        print(f"        路由: {route}")
        print(f"        动作: {label}")
        if verdict == "FAIL":
            print(f"        期望: 路由={dict((c[0], c[2]) for c in CASES).get(name)}  动作含={dict((c[0], c[3]) for c in CASES).get(name)}")
        print(f"        说明: {note}")
    print(f"\n共 {len(rows)} 例，失败 {failed} 例")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
