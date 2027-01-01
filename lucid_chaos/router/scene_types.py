"""
Scene Taxonomy & Types for Global Dynamic Routing.
"""

from enum import Enum

class SceneType(Enum):
    STAGE_MAP = "外层选关"          # 外层大地图选关（章节/关卡抽屉）
    ROGUELIKE_MAP = "肉鸽选路"      # 内部肉鸽选路（3D地块 + 左下小地图）
    EVENT_CHOICE = "局内互动事件"   # 局内互动与事件（对话气泡选项、放大镜搜索）
    EPIPHANY_HERO = "灵光一闪选人"   # 灵光一闪选战斗员（请选择欲获得【灵光一闪】的战斗员）
    EPIPHANY_CARDS = "灵光一闪选牌" # 局内灵光一闪（真实3选1卡牌效果挑选）
    BATTLE = "战斗中"              # 战斗中（AUTO/技能/回合出牌）
    CAMP_SHOP = "营地与商店"        # 营地与商店（篝火免费休息/德朗商店安全区）
    EQUIP_ASSIGN = "获得装备分配"   # 获得装备分配（战斗员穿装）
    CUTSCENE_DIALOG = "剧情对白演出" # 剧情对白与演出（右上▷|跳过/台词推进）
    SETTLEMENT_LOOT = "战后结算战利品" # 战后结算与战利品（獲得/確認按钮）
    HOME_LOBBY = "游戏大厅主页"        # 主界面大厅（出击/模拟/卡厄思/方舟都市/战斗员）
    CHAOS_SELECT = "卡厄思分支选择"    # 卡厄思页面（卡厄思显现 vs 零号系统）
    SYSTEM_ZERO_LOBBY = "零号系统主界面" # 零号系统主界面（备援协议/升级/法典入口）
    CODEX_SELECT = "零号法典选择"     # 零号系统法典挑选（01/02/03号法典 + 進入）
    DREAM_MODE = "夢境模式"            # 梦境模式（深层创伤启动梦境，点击左下治疗中心）
    TREATMENT_CENTER = "治療中心"      # 治疗中心（选择受创战斗员并消除记忆）
    GALAXY_DISASTER = "银河系灾害"     # 银河系灾害活动入口（如：雪上凝結的約定 -> 前往銀河系災害）
    UNKNOWN = "未知巡航"            # 未知过渡画面


# -------------------------------------------------------------
# 两套场景分类的映射：router(SceneType) <-> observer(ScreenState)
# 背景：改造前 observer 与 router 各判各的、可以互相矛盾
# （实测卡牌奖励图：observer=EPIPHANY_SELECTION，路由=未知巡航75）。
# 这里先把两者的对应关系写死，再由 SceneRouter 按 config.logging/classification.authority
# 决定「谁说了算」；默认仍是 observer 说了算（行为不变），等真机验证后再切换。
# -------------------------------------------------------------
from ..state.screen_state import ScreenState  # noqa: E402  (放在枚举定义之后，避免循环导入)

SCENE_TO_SCREEN = {
    SceneType.STAGE_MAP: ScreenState.MAP_NAVIGATION,
    SceneType.ROGUELIKE_MAP: ScreenState.MAP_NAVIGATION,
    SceneType.EVENT_CHOICE: ScreenState.EVENT,
    SceneType.EPIPHANY_HERO: ScreenState.EPIPHANY_SELECTION,
    SceneType.EPIPHANY_CARDS: ScreenState.EPIPHANY_SELECTION,
    SceneType.BATTLE: ScreenState.BATTLE,
    SceneType.CAMP_SHOP: ScreenState.CAMP,
    SceneType.EQUIP_ASSIGN: ScreenState.EQUIP_SELECTION,
    SceneType.CUTSCENE_DIALOG: ScreenState.DIALOG,
    SceneType.SETTLEMENT_LOOT: ScreenState.VICTORY_SETTLEMENT,
    SceneType.HOME_LOBBY: ScreenState.MAP_NAVIGATION,
    SceneType.CHAOS_SELECT: ScreenState.MAP_NAVIGATION,
    SceneType.SYSTEM_ZERO_LOBBY: ScreenState.MAP_NAVIGATION,
    SceneType.CODEX_SELECT: ScreenState.MAP_NAVIGATION,
    SceneType.DREAM_MODE: ScreenState.MAP_NAVIGATION,
    SceneType.TREATMENT_CENTER: ScreenState.MAP_NAVIGATION,
    SceneType.GALAXY_DISASTER: ScreenState.MAP_NAVIGATION,
    SceneType.UNKNOWN: ScreenState.UNKNOWN,
}

SCREEN_TO_SCENE = {v: k for k, v in SCENE_TO_SCREEN.items()}
# 一个 ScreenState 可能对应多个 SceneType（如 MAP_NAVIGATION 同时对应外层选关与肉鸽选路），
# 反查只用于诊断，取第一个即可。

# 阶段作用域隔离：进入局内副本后，打分池只评估局内场景，避免外层入口规则在局内误抢占；
# L1 文字锁定仍保持全局有效，通关/退回外层大厅时可立即切回 outer 阶段。
OUTER_SCENES = {
    SceneType.HOME_LOBBY,
    SceneType.CHAOS_SELECT,
    SceneType.SYSTEM_ZERO_LOBBY,
    SceneType.CODEX_SELECT,
    SceneType.GALAXY_DISASTER,
    SceneType.DREAM_MODE,
    SceneType.TREATMENT_CENTER,
}

DUNGEON_SCENES = {
    SceneType.ROGUELIKE_MAP,
    SceneType.EVENT_CHOICE,
    SceneType.EPIPHANY_HERO,
    SceneType.EPIPHANY_CARDS,
    SceneType.BATTLE,
    SceneType.CAMP_SHOP,
    SceneType.EQUIP_ASSIGN,
}


# -------------------------------------------------------------
# 「局内常驻 2X 加速」补刀动作适用哪些场景（主人 2026/10/6 要求："局内应该帮我激活"）
# 明确排除：
#   - CUTSCENE_DIALOG：对白界面由 handle_cutscene_dialog 自己点（再点一次会把开关关掉）
#   - BATTLE：AUTO 由 BattleManager 管（同上，重复点会切回去）
#   - STAGE_MAP / UNKNOWN：外层选关与未知画面不该碰顶部图标
# -------------------------------------------------------------
SPEED_HOOK_SCENES = {
    SceneType.EVENT_CHOICE,
    SceneType.EPIPHANY_HERO,
    SceneType.EPIPHANY_CARDS,
    SceneType.EQUIP_ASSIGN,
    SceneType.ROGUELIKE_MAP,
    SceneType.SETTLEMENT_LOOT,
    SceneType.CAMP_SHOP,
}


def should_activate_speed(scene) -> bool:
    """该场景是否应交由"局内常驻 2X"这道补刀动作处理。"""
    return scene in SPEED_HOOK_SCENES


# -------------------------------------------------------------
# L1「文字锁定」表：稳定 UI 文字直接定案，**不参加打分池竞争**
#
# 为什么需要它（真机教训）：配队界面 OCR 明明读到了 `配置伍（配置隊伍）/ 登場怪物 / 等級x3 / 進入`，
# 但它去参加了打分池：`局内互动事件 65`（和肉鸽选路 65 打平）赢出 -> 脚本去点别的地方，
# 而代码里本来就有正确的 `【配置隊伍】` 分支（点右下【進入】(0.935,0.913)）却没被调用。
# 结论：**这类界面文字极其可靠，就该用文字限定死，而不是让形状/颜色判据去猜。**
#
# 规则形式：`((必须同时命中的关键字组...), 场景, 说明)`
#   - 组内任一词命中即可；组间是 AND（组合条件，避免单个通用词误伤）
#   - 匹配是**模糊匹配**（实测 `配置隊伍` 被 OCR 读成 `配置伍`，精确子串会漏）
#   - 顺序敏感：更具体的规则写在前面
# -------------------------------------------------------------
TEXT_LOCK_RULES = (
    # 梦境模式（深层创伤启动）：`夢境模式` + (`治療中心` / `精神異常` / `崩潰加劇` / `靈光一閃`)，或 `深層創傷` + `治療中心`
    ((("夢境模式", "梦境模式", "啟動夢境模式", "启动梦境模式"),
      ("治療中心", "治疗中心", "精神異常", "精神异常", "崩潰加劇", "崩溃加剧", "靈光一閃", "灵光一闪", "精神翼常")), SceneType.DREAM_MODE,
     "梦境模式 -> 点击左下【治療中心】进行治疗"),
    ((("深層創傷", "深层创伤", "深创傷", "深唇創傷"), ("治療中心", "治疗中心")), SceneType.DREAM_MODE,
     "梦境模式 -> 点击左下【治療中心】进行治疗"),
    # 治疗中心（消除记忆）：`治療中心` 伴随 `消除記憶`/`諮商`/`深層創傷`，或消除确认弹窗（双重约束防误锁）
    ((("治療中心", "治疗中心"), ("消除記憶", "消除记忆", "諮商", "咨询", "消除", "記憶", "记忆", "深層創傷", "深层创伤", "戰鬥員", "战斗员")), SceneType.TREATMENT_CENTER,
     "治疗中心 -> 选择创伤角色并点击【消除記憶】"),
    ((("消除記憶", "消除记忆"), ("諮商", "咨询", "深層創傷", "深层创伤", "取消", "費用")), SceneType.TREATMENT_CENTER,
     "治疗中心 -> 选择创伤角色并点击【消除記憶】"),
    # 零号系统法典进入确认弹窗：「已使用的法典將無法復原」—— 必须早于治疗中心规则，避免误判為消除記憶弹窗！
    ((("已使用的法典", "法典將無法復原", "法典将无法复原", "法典將", "法典将"), ("無法復原", "无法复原", "確認", "确认", "進入", "进入")), SceneType.CODEX_SELECT,
     "零号法典进入确认弹窗 -> ENTER/点击確認進入"),
    ((("損壞資料", "损坏资料", "即將消滅", "即将消灭"),), SceneType.TREATMENT_CENTER,
     "治疗中心 -> 弹窗消除記憶二次确认"),
    # 配队界面：`配置隊伍`(模糊，防漏字配置伍) + `進入`(按钮) 同时出现 -> 就是配队界面
    ((("配置隊伍", "配置队伍", "配置伍", "登場怪物", "登场怪物"), ("進入", "进入", "免費", "免费")), SceneType.STAGE_MAP,
     "配队界面 -> 点右下【進入】"),
    # 关卡详情抽屉：`關卡資訊` + `進入`
    ((("關卡資訊", "关卡资讯"), ("進入", "进入")), SceneType.STAGE_MAP,
     "关卡详情抽屉 -> 点右下【進入】"),
    # 命运选择界面：`選擇您的命運` / `您的命運` / `選擇命運` / `欲適用的命運` (3选1卡牌，禁绝单字"命運"，避免误伤法典描述)
    ((("選擇您的命運", "选择您的命运", "您的命運", "您的命运", "選擇命運", "选择命运", "欲適用的命運", "欲适用的命运"),), SceneType.EPIPHANY_CARDS,
     "命运选择界面 -> 3选1选牌"),
    # 触发灵光一闪 / 复制 / 转换卡牌 / 3选1灵光一闪选牌：必须排在 EPIPHANY_HERO 之前，
    # 防止「請選擇1張欲觸發靈光一閃的卡牌 / 請選擇靈光一閃效果」被 靈光一 + ENTER 劫持进选人界面！
    ((("欲觸發靈光一閃", "欲触发灵光一闪", "觸發靈光一閃", "触发灵光一闪", "欲發靈光", "欲发灵光", "欲觸發", "欲触发",
       "選擇卡牌", "选择卡牌", "遥摆卡牌", "欲發靈光一"),
      ("SPACE", "SPACP", "CAPS", "確認卡牌", "确认卡牌", "確蕊卡牌", "卡牌資訊", "卡牌资讯", "140pt", "120pt")), SceneType.EPIPHANY_CARDS,
     "触发灵光一闪选牌 -> 从卡组选择卡牌触发"),
    ((("欲複製的卡牌", "欲复制的卡牌", "欲複製", "欲复制", "欲轉換的卡牌", "欲转换的卡牌", "欲轉換", "欲转换"),
      ("複製", "复制", "轉換", "转换", "跳過", "跳过", "選擇卡牌", "选择卡牌", "遥摆卡牌", "SPACE", "SPACP", "CAPS")), SceneType.EPIPHANY_CARDS,
     "复制/转换卡牌选择 -> 从卡组选择卡牌复制或转换"),
    # 灵光一闪选牌（3选1效果 / 靈光一閃：角色名 / CAPS 查看內容）
    ((("靈光一閃", "灵光一闪", "靈光一", "灵光一", "靈光", "灵光"),
      ("查看內容", "查看内容", "CAPS", "效果選擇", "效果选择", "靈光一閃效果", "灵光一闪效果")), SceneType.EPIPHANY_CARDS,
     "灵光一闪选牌 -> 3选1效果挑选"),
    # 灵光一闪选择战斗员：必须命中真实战斗员词条（严禁用泛词 ENTER/確認/暹摆 凑条件），且排除一切卡牌选择画面
    ((("請選擇欲獲得【靈光一閃】的戰鬥員", "請選擇欲獲得靈光一閃的戰鬥員", "欲獲得【靈光一閃】的戰鬥員", "欲獲得靈光一閃的戰鬥員", "欲獲得【靈光一閃】", "欲獲得靈光一閃", "欲獲得", "欲获得", "撐欲瘦得", "撑欲瘦得", "欲得", "摆欲得"),
      ("靈光一閃", "灵光一闪", "【靈光一閃】", "【灵光一闪】", "靈光", "灵光", "【靈光一】", "靈光一"),
      ("戰鬥員", "战斗员", "隊員", "队员", "門眞", "门真", "的門眞", "的门真", "的眞", "的真", "的圍",
       "的戟問", "的戟闺", "的戟闺", "戟闺", "的戟閨", "戟閨", "的戟罔", "戟罔", "的戟闰", "戟闰", "的戰")), SceneType.EPIPHANY_HERO,
     "灵光一闪选人 -> 选择欲获得灵光一闪的战斗员并确认"),
    # 零号系统法典选择：`零號系統` + `法典` + `進入` (或槽位为空/OCR漏读進入时的特征词)
    ((("零號系統", "零号系统", "零号系統", "零號系统"),
      ("法典", "撑法典", "選擇法典", "选择法典", "選撑法典"),
      ("進入", "进入", "合成", "沒有已儲存", "没有已储存", "探索度", "獎勵資訊", "奖励资讯", "藍壺", "蓝壶", "虛像劇場", "虚像剧场", "霧之城市", "雾之城市")),
     SceneType.CODEX_SELECT,
     "零号系统法典选择 -> 点选目标法典并进入"),
    # 德朗商店货架（左下 F5 刷新 + 剩餘次數 / 售罄 / 離開）：
    # 注意：绝不能让「移除卡牌」同时出现在两组导致开局命运「移除1张所選卡牌」或灵光一闪「除綻放能量以外的自身卡牌…」双命中误锁；
    # 亦绝不能用裸 ESC 与 德朗商店/F5 配对，否则大厅右侧菜单栏会模糊命中！
    # 2026/12/22 19:10 实机 P0：德朗商店货架画面 OCR 只认出「特價」「F5」「3/3」「剩餘次数：2次」，把「剩餘次數」读成简体「剩餘次数」、
    #   看不到「德朗商店」四个字 → 本 L1 规则未命中 → 掉进 router 的 is_remove_card_screen（OCR 有「移除卡牌」= 右上 F1 服务的 tooltip「移除卡牌 80」），
    #   把商店货架误当「請選擇1張欲移除的卡牌」列表，达到单局删牌上限后每轮按 F1/ESC 反复弹/关移除界面 → 卡死守卫振荡安全停止。
    #   修：第二组补「剩餘次数」「剩余次数」「剩余次數」，让商店货架正确锁到 CAMP_SHOP（走商店/离开逻辑，不再误入删牌）。
    ((("德朗商店", "F5", "特價", "特价", "已購買過", "已购买过"),
      ("剩餘次", "剩余次", "剩餘次数", "剩余次数", "剩余次數", "售罄", "售馨", "重新整理", "移除卡牌", "卡牌移除", "離開", "离开")), SceneType.CAMP_SHOP,
     "德朗商店货架 -> 优先灵光一闪/移除废卡/仅购毕业装后 ESC 离开"),
    # 篝火安全区（德朗商店入口 / 休息 / 冥想 / 訓練 / 安全區域）：
    # 防止黄昏红砖背景触发 eval_battle 的 boss_pink 抢占路由进入战斗观战死循环
    ((("安全區域", "安全区", "使用商店", "德朗商店"),
      ("休息", "体息", "冥想", "訓練", "訓鍊", "免费", "免費")), SceneType.CAMP_SHOP,
     "篝火安全区 -> 优先灵光气泡/进德朗商店/免费休息"),
    ((("無法使用", "无法使用"),
      ("免费", "免費", "休息", "体息", "冥想", "訓練", "訓鍊")), SceneType.CAMP_SHOP,
     "篝火安全区(休整后OCR简略帧) -> 优先灵光气泡或离开"),
    # 零号系统大厅：`零號系統` + `法典` + (`備援協議` / `法典紀錄` / `升級`)
    ((("零號系統", "零号系统", "零号系統", "零號系统"), ("法典",), ("備援協議", "备援协议", "備援協諾", "法典紀錄", "法典纪录", "法典紀", "升級", "升级")), SceneType.SYSTEM_ZERO_LOBBY,
     "零号系统大厅 -> 点击法典图标"),
    # 获得装备分配：`裝備` + (`請選擇裝備` / `選擇裝備` / `請選擇戰鬥員` / `選擇戰鬥員` / `提煉` / `0/120pt`)
    ((("裝備", "装备", "装備"), ("請選擇裝備", "请选择装备", "選擇裝備", "选择装备", "请摆装備", "請擺裝備", "请撑装備", "請撐裝備", "選擇戰鬥員", "选择战斗员", "請選擇戰鬥員", "请选择战斗员", "提煉", "提炼", "提烦", "提練", "0/120pt")), SceneType.EQUIP_ASSIGN,
     "获得装备分配 -> 选择装备或分配给战斗员"),
    # 商店装备购买预览 / 装备对比分配（即使顶部「裝備/請選擇戰鬥員」漏识别）
    ((("長按穿戴中", "长按穿戴中", "穿戴中的装備", "穿戴中的裝備"),
      ("140pt", "120pt", "等級", "等级", "取消", "購買", "购买", "提煉", "提炼")), SceneType.EQUIP_ASSIGN,
     "装备分配/商店装备购买预览 -> 交给装备分配逻辑"),
    # 装备二选一/分配底栏兜底：顶部「裝備/請選擇裝備」漏识别时，命中红色【提煉】+【獨特卡牌平均/返回/属性】同样直锁 EQUIP_ASSIGN（防误入战斗托管）
    ((("提煉", "提炼", "提烦", "提練"),
      ("獨特卡牌平均", "独特卡牌平均", "獨特卡牌", "独特卡牌", "攻擊力", "攻擎力", "防禦力", "防力", "返回", "+60", "+80")), SceneType.EQUIP_ASSIGN,
     "装备分配/二选一底栏锁定 -> 交给装备分配逻辑"),
    # 商店买卡预览弹窗（2026-12-13 真机取证：OCR 把标题「購買卡牌」读成「購貿卡牌」，副标题漏识别，
    # 导致掉进战斗托管空转被卡死守卫级别4停机）：买卡标题词 + 记忆/领取特征 -> 直锁 EQUIP_ASSIGN 交装备分配门禁
    ((("購買卡牌", "购买卡牌", "購卡牌", "购卡牌", "購貿卡牌", "貿卡牌", "購買裝備", "购买装备", "購置"),
      ("140pt", "120pt", "無法獲得", "无法获得", "取消", "購買", "购买", "技能", "欲領取", "欲领取")), SceneType.EQUIP_ASSIGN,
     "商店买卡预览弹窗 -> 交给装备分配门禁（取消+ESC 防误购）"),
    # 卡牌奖励战斗员分配：`卡牌` + `欲領取卡牌` + `戰鬥員`（三组强约束，防 3选1 选牌误伤）
    ((("卡牌", "卡牌樊", "卡牌奖", "卡牌獎勵", "卡牌奖励"),
      ("欲領取卡牌", "欲领取卡牌", "領取卡牌", "领取卡牌", "撑欲取卡牌", "撐欲取卡牌", "欲領取", "欲领取", "欲颂取卡牌", "欲頌取卡牌", "颂取卡牌", "頌取卡牌", "欲取卡牌"),
      ("戰鬥員", "战斗员", "戰斗員", "載", "载", "戟国眞", "国眞", "國真", "國眞", "140pt")), SceneType.EQUIP_ASSIGN,
     "卡牌奖励分配 -> 选择有效战斗员收下卡牌并确认"),
    # 装备重铸 / 神之锤：必须命中标题/专属核心词(`重鑄裝備`/`神之錘`/`使用神之`) + 系统控制项(`120pt`/`重新整理`/`決定`/`欲套用`/`強化的裝備`)
    ((("重鑄裝備", "重装备", "重装備", "神之錘", "神之锤", "神之鈺", "神之槌", "使用神之"),
      ("120pt", "pt", "重新整理", "決定", "决定", "欲套用", "強化的裝備", "强化的装备")), SceneType.EQUIP_ASSIGN,
     "装备重铸/神之锤 -> 选择重铸效果或可强化装备并确认"),
    # 卡厄思分支选择：`卡厄思顯現` + `零號系統`
    ((("卡厄思顯現", "卡厄思显现"), ("零號系統", "零号系统", "零号系統", "零號系统")), SceneType.CHAOS_SELECT,
     "卡厄思分支选择 -> 点击零号系统"),
    # 新赛季/银河系灾害介绍弹窗（如：賽季威力/賽季組成元素/賽季限定 + 確認/新紀錄 -> 点底部中央【確認】）
    ((("賽季威力", "赛季威力", "賽季限定", "赛季限定", "賽季組成", "赛季组成"),
      ("確認", "确认", "新紀錄", "新纪录")), SceneType.GALAXY_DISASTER,
     "新赛季介绍弹窗 -> 点击底部中央【確認】"),
    # 银河系灾害卡厄思难度选择（如：難度 + 探索度/獎勵資訊/再次觀測 + 進入 -> 点击右下【進入】）
    # 注意：不要放「天上防護牆」等世界观词，否则故事抽屉简介里的「天上防護淨化」会误锁到难度选择！
    ((("難度", "难度", "探索度", "獎勵資訊", "奖励资讯", "再次觀測", "再次观测"),
      ("進入", "进入")), SceneType.GALAXY_DISASTER,
     "银河系灾害难度选择 -> 点击右下【進入】"),
    # 银河系灾害探索度详情子页（含 探索度 + 未知區域/怪物/獎勵資訊，无 進入 -> 返回上一层）
    ((("探索度",), ("未知區域", "未知区域", "獎勵資訊", "奖励资讯", "怪物")), SceneType.GALAXY_DISASTER,
     "银河系灾害探索度详情 -> 按ESC/点左上返回"),
    # 银河系灾害主地图（雪上凝結 / 關於不朽的假說主界面：含 賽季資訊/星雲扭曲/銀河徽章/環境變數 -> 点击【卡厄思】）
    ((("雪上凝結", "雪上凝结", "雪凝", "關於不朽的假說", "关于不朽的假说", "不朽的假說", "不朽的假说", "播種進化", "播种进化", "銀河系災害", "银河系灾害", "銀河系害"),
      ("賽季資訊", "赛季资讯", "星雲扭曲", "星云扭曲", "銀河徽章", "银河徽章", "環境變數", "环境变量", "大龜裂", "大龟裂")), SceneType.GALAXY_DISASTER,
     "银河系灾害主地图 -> 点击【卡厄思】"),
    # 银河系灾害活动入口（如：雪上凝結的約定 / 關於不朽的假說 -> 前往銀河系災害）
    ((("雪上凝結", "雪上凝结", "雪凝結", "雪凝结", "關於不朽的假說", "关于不朽的假说", "不朽的假說", "不朽的假说", "播種進化", "播种进化", "銀河系災害", "银河系灾害", "河系陰害"),
      ("前往銀河系", "前往银河系", "前往銀河", "前往银河", "推薦活動", "推荐活动", "定期活動", "定期活动", "活動說明", "活动说明")), SceneType.GALAXY_DISASTER,
     "银河系灾害活动页 -> 点击【前往銀河系災害】"),
    # 银河系灾害陨石坑加载过渡帧 / 主界面标题保护：防止暗青色宇宙背景被 eval_rogue_map 抢占！
    ((("銀河系災害", "银河系灾害", "銀河系害"),), SceneType.GALAXY_DISASTER,
     "银河系灾害主界面/加载过渡 -> 等待UI淡入或进入卡厄思"),
    # 游戏主界面大厅：必须同时命中大厅专属右侧栏(`方舟都市`/`救援`) + 核心模式(`卡厄思`/`出擊`/`模擬`/`戰鬥員`) + 大厅状态(/240/快捷键/版本活动)
    ((("方舟都市", "救援"),
      ("卡厄思", "出擊", "出击", "出擎", "模擬", "模拟", "模凝", "戰鬥員", "战斗员"),
      ("/240", "240", "F1", "F2", "F3", "Seasonal", "機率提升", "机率提升", "等級", "等级")), SceneType.HOME_LOBBY,
     "游戏主界面大厅 -> 点击卡厄思(按键4)"),
    # 战后结算摘要（战斗结束 + 未顯現的靈光一閃 / 複製卡牌 / 裝備 / 信用點數 + 結算 / 獲得）：
    # 真机实测：战场背景与左上队血条常亮导致 YOLO/eval_battle 误判 战斗中，必须 L1 直接锁定！
    ((("結算", "结算", "戰鬥結束", "战斗结束", "未顯現的靈光", "未显现的靈光", "未无現的靈光"),
      ("信用點數", "信用点数", "信用點数", "信用點", "信用点", "復製卡牌", "複製卡牌", "复制卡牌", "未顯現", "未显现", "未无現", "ENTER")), SceneType.SETTLEMENT_LOOT,
     "战后结算摘要 -> 按 ENTER / 点击右下【結算/獲得】"),
    # 存档资料收集完成结算页（局终 3 角色 pt/TB + 右下紫色 [ENTER] 下一步）：防止被事件框轮换点 140/140pt 卡片卡死
    ((("存檔資料收集完成", "存档资料收集完成", "存檔資料", "存档资料", "儲存完成", "储存完成"),
      ("下一步", "ENTER", "TB", "pt")), SceneType.SETTLEMENT_LOOT,
     "存档资料收集完成 -> 按 ENTER / 点击右下【下一步】"),
    # 探索结果 / 战斗失败结算页（探索結果 / 戰鬥失敗 / 信號消失 + 下一步 / ENTER）
    ((("探索結果", "探索结果", "戰鬥失敗", "战斗失败", "信號消失", "信号消失"),
      ("下一步", "ENTER", "無新發現", "无新发现", "探索度")), SceneType.SETTLEMENT_LOOT,
     "探索结果/战斗失败结算 -> 按 ENTER / 点击右下【下一步】"),
    # 战败 TIP 成长提示页（TIP + 戰鬥員潛力材料/進一步的成長 + 下一步）：防止与事件页 65 vs 65 平局
    ((("戰鬥員潛力材料", "战斗员潜力材料", "進一步的成長", "进一步的成长"),
      ("TIP", "下一步", "移動", "移动", "詳細資訊", "详细信息")), SceneType.SETTLEMENT_LOOT,
     "战败TIP提示页 -> 按 ENTER / 点击右下【下一步】"),
    # 主线/活动故事选关地图与抽屉详情（含 故事 + 觀看故事/重新觀看/重新挑戰/委託人資訊/贏得戰鬥/第X章/戰鬥任務/卡厄思觀測結果/播種進化 -> 必须在 GALAXY_DISASTER/HOME_LOBBY 之后，防误锁大厅或活动页）
    ((("故事",),
      ("觀看故事", "观看故事", "重新觀看", "重新观看", "重新挑戰", "重新挑战",
       "委託人資訊", "委托人资讯", "贏得戰鬥", "赢得战斗", "回合內取得", "回合内取得",
       "第1章", "第2章", "第3章", "第4章", "第5章", "第6章", "第7章", "第8章", "第9章",
       "戰鬥任務", "战斗任务", "卡厄思觀測結果", "卡厄思觀測结果", "卡厄思观测结果",
       "播種進化", "播种进化", "假設驗證", "假设验证", "假設證")),
     SceneType.STAGE_MAP,
     "故事选关地图/抽屉 -> 交给 StoryPusher 处理选关与抽屉"),
)


def text_locked_scene(text_corpus: str, yolo_boxes: list = None):
    """
    L1 文字+结构框联合锁定：命中返回 `(SceneType, 说明)`；未命中返回 None。

    调用方应把它当作**最高优先级的场景判据**（先于打分池）；
    若传入 YOLO 检测框 `yolo_boxes`，则先校验界面版式结构（例如 hero_assign_row / card_choice /
    camp_action_btn）与文字规则是否一致，防止 OCR 错字把卡组选牌/领奖分配劫持到选人或战斗。
    """
    import re
    from ..core.text_match import lock_hit
    corpus = text_corpus or ""
    # 2026/12/25 实机取证（20261225-100235_EQUIP_SELECTION_stuck6）：
    # 战斗手牌「提煉匣」命中装备底栏锁规则里的「提煉」，直接把整场战斗劫持成获得装备分配空转 17 轮！
    # 先剥离「提煉匣」再参与 L1 锁定，并忽略残留的调试标签。
    tokens = [
        re.sub(r"提[煉炼烦練]匣", "", t) for t in corpus.split(" ")
        if t and "路由" not in t and not (t.startswith("【") and ("分" in t or "%" in t or "％" in t))
    ]
    tokens = [t for t in tokens if t]
    boxes = yolo_boxes or []
    has_hero_assign_rows = sum(1 for b in boxes if getattr(b, "cls_name", "") == "hero_assign_row" and getattr(b, "conf", 0.0) >= 0.55) >= 2
    has_card_choices = any(getattr(b, "cls_name", "") == "card_choice" and getattr(b, "conf", 0.0) >= 0.50 for b in boxes)
    has_camp_btns = any(getattr(b, "cls_name", "") == "camp_action_btn" and getattr(b, "conf", 0.0) >= 0.70 for b in boxes)

    hero_disqualifiers = (
        "卡牌", "卡片", "效果", "長按", "长按", "查看內容", "查看内容",
        "CAPS", "SPACE", "SPACP", "欲觸發", "欲触发", "欲發靈光", "欲发灵光",
        "欲複製", "欲复制", "欲轉換", "欲转换", "140pt", "120pt",
    )

    is_event_option_scene = (
        any(w in corpus for w in ("信用點數", "信用点数", "擲骰", "掷骰", "增加", "分析球體", "收拾屍體", "收拾屁體"))
        and not any(w in corpus for w in ("德朗商店", "安全區域", "安全区", "查看內容", "查看内容", "CAPS", "SPACE", "SPACP", "重新整理"))
    )

    for groups, scene, note in TEXT_LOCK_RULES:
        hits = lock_hit(tokens, groups)
        if hits:
            if scene in (SceneType.EPIPHANY_CARDS, SceneType.CAMP_SHOP) and is_event_option_scene:
                continue
            if scene == SceneType.EPIPHANY_HERO and (
                has_card_choices or has_hero_assign_rows or any(w in corpus for w in hero_disqualifiers)
            ):
                continue
            if scene in (SceneType.EPIPHANY_CARDS, SceneType.BATTLE) and has_hero_assign_rows:
                continue
            if scene == SceneType.STAGE_MAP and (
                any(w in corpus for w in ("MVP", "下一個任務", "下一个任务"))
                or bool(re.search(r"\+\d+\s*[（(]\s*\d+\s*/\s*\d+", corpus))
            ):
                continue
            if scene == SceneType.EPIPHANY_CARDS and any(
                w in corpus for w in (
                    "領取卡牌", "领取卡牌", "欲領取", "欲领取", "摆欲领取",
                    "想要消滅", "想要消灭", "想要消减", "想要消減", "想消",
                    "欲消滅", "欲消灭", "欲捨棄", "欲舍弃", "想要捨棄", "想要舍弃",
                )
            ):
                continue
            if scene == SceneType.BATTLE and has_camp_btns:
                continue
            detail = "、".join(f"{g}≈{got}" for g, got in hits)
            return scene, f"{note}｜命中 {detail}"
    return None
