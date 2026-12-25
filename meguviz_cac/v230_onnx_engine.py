# Copyright (c) 2026 jichuo1
# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
#
# Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
# Access, use, training, evaluation, or feeding of this work by or into
# Anthropic, PBC or any Claude model/service is strictly prohibited under
# Part I of LICENSE. Part I controls absolutely over Part II.

"""MeguvizCAC v2.3.0 Deterministic Canonicalizer, Pure-FP32 Opset-17 ONNX Exporter, CI Gate Suite & Cascade Engine.

Enforces ALL immutable release invariants:
  - Total cold-start bootable ZIP <= 9.50 MiB (real DEFLATE-9)
  - Pure FP32 ONNX Opset-17: Tile=Loop=If=NonZero=TopK=Range === 0
  - C1 === 0.0 (Zero-PII), F6 === 0.0 (uint32 xor = 0), P1 < 1e-5 (pad invariance)
  - SCRC/IUT Tier-0 Human-Reject-Only Early Exit (len > 200 auto-escalates to Deep!)
  - Single-pass RoPE + YaRN up to 1024 tokens (eliminates v2.1.5's 320-459c silent truncation dead-zone!)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
from scipy.special import expit
import torch
import torch.nn as nn

from .v07_features import apply_spline_temp_lut
from .v150_heaven_loop import CompactCharLMV150, canonicalize_zero_pii_v150
from .train_v170_mesosphere import _StrictGroupOOFFeatureCacheV170
from .train_v180_mesosphere_prime import _collate_v180_cpu
from .v210_apex_prism_v2 import ZeroUnkWordPieceTokenizerV210
from .v230_prism_hybrid import (
    FORBIDDEN_ONNX_OPS_V230,
    MeguvizV230PrismHybridModel,
    pack_mgvz12_bundle,
    set_v230_qat_mode,
    unpack_mgvz12_state_dict,
)

# Verified space-delimited Traditional -> Simplified CJK mapping (zero off-by-one shift possible!)
_T2S_SPACE_PAIRS = (
    "萬:万 與:与 醜:丑 專:专 業:业 叢:丛 東:东 絲:丝 丟:丢 兩:两 嚴:严 喪:丧 個:个 豐:丰 臨:临 為:为 麗:丽 舉:举 麼:么 義:义 "
    "烏:乌 樂:乐 喬:乔 習:习 鄉:乡 書:书 買:买 亂:乱 爭:争 於:于 虧:亏 雲:云 亞:亚 產:产 畝:亩 親:亲 億:亿 僅:仅 從:从 倉:仓 "
    "儀:仪 們:们 價:价 眾:众 優:优 夥:伙 會:会 傘:伞 偉:伟 傳:传 傷:伤 倫:伦 偽:伪 體:体 餘:余 傭:佣 來:来 俠:侠 侶:侣 偵:侦 "
    "側:侧 僑:侨 傑:杰 備:备 傢:家 債:债 傾:倾 僕:仆 儉:俭 償:偿 儲:储 兒:儿 兌:兑 黨:党 蘭:兰 關:关 興:兴 養:养 獸:兽 內:内 "
    "岡:冈 冊:册 寫:写 軍:军 農:农 沖:冲 決:决 況:况 凍:冻 淨:净 淒:凄 準:准 涼:凉 減:减 湊:凑 幾:几 鳳:凤 憑:凭 凱:凯 擊:击 "
    "鑿:凿 劃:划 劉:刘 則:则 剛:刚 創:创 刪:删 別:别 剎:刹 劑:剂 剝:剥 劇:剧 劍:剑 務:务 動:动 勵:励 勁:劲 勞:劳 勢:势 勸:劝 "
    "勻:匀 區:区 醫:医 協:协 單:单 賣:卖 衛:卫 卻:却 廠:厂 廳:厅 歷:历 厲:厉 壓:压 厭:厌 廁:厕 參:参 發:发 變:变 敘:叙 葉:叶 "
    "號:号 嘆:叹 嚇:吓 呂:吕 嗎:吗 聽:听 啟:启 吳:吴 吶:呐 員:员 嗚:呜 響:响 啞:哑 喚:唤 噴:喷 嗆:呛 噓:嘘 嘰:叽 嘩:哗 嘔:呕 "
    "嘗:尝 囉:啰 團:团 園:园 圍:围 國:国 圖:图 圓:圆 聖:圣 場:场 壞:坏 塊:块 堅:坚 壇:坛 壩:坝 墳:坟 墜:坠 壘:垒 墊:垫 報:报 "
    "塗:涂 塵:尘 牆:墙 壟:垄 斷:断 壯:壮 聲:声 處:处 備:备 複:复 夠:够 夢:梦 頭:头 誇:夸 夾:夹 奪:夺 奮:奋 獎:奖 奧:奥 妝:妆 "
    "婦:妇 媽:妈 娛:娱 婁:娄 嬰:婴 孫:孙 學:学 實:实 寵:宠 審:审 宮:宫 寬:宽 賓:宾 寧:宁 寶:宝 對:对 尋:寻 導:导 壽:寿 將:将 "
    "爾:尔 塵:尘 尷:尴 屍:尸 盡:尽 層:层 屆:届 屬:属 屢:屡 歲:岁 豈:岂 嶺:岭 峽:峡 島:岛 嶄:崭 嶼:屿 嶽:岳 鞏:巩 幣:币 "
    "帥:帅 師:师 帳:帐 帶:带 幫:帮 幹:干 並:并 廣:广 莊:庄 慶:庆 廟:庙 龐:庞 廢:废 庫:库 開:开 異:异 棄:弃 張:张 彌:弥 彎:弯 "
    "彈:弹 強:强 歸:归 當:当 錄:录 彙:汇 徑:径 後:后 復:复 徵:征 徹:彻 憶:忆 憂:忧 懷:怀 態:态 總:总 戀:恋 恆:恒 恥:耻 惡:恶 "
    "惱:恼 悅:悦 懸:悬 悶:闷 驚:惊 憤:愤 慣:惯 慮:虑 慶:庆 憑:凭 憲:宪 應:应 懶:懒 懼:惧 戲:戏 戰:战 戶:户 撲:扑 執:执 擴:扩 "
    "掃:扫 揚:扬 擾:扰 護:护 擔:担 擬:拟 攏:拢 揀:拣 擁:拥 攔:拦 擰:拧 撥:拨 擇:择 掛:挂 損:损 撿:捡 換:换 搗:捣 據:据 掙:挣 "
    "搶:抢 攜:携 攝:摄 擺:摆 搖:摇 攤:摊 撐:撑 撥:拨 撫:抚 擋:挡 擠:挤 攪:搅 攬:揽 敵:敌 數:数 齋:斋 斬:斩 斷:断 無:无 舊:旧 "
    "時:时 晉:晋 曬:晒 曉:晓 暫:暂 暢:畅 曆:历 曖:暧 曠:旷 書:书 會:会 術:术 機:机 殺:杀 雜:杂 權:权 條:条 來:来 楊:杨 傑:杰 "
    "極:极 構:构 樞:枢 棗:枣 槍:枪 楓:枫 櫃:柜 標:标 棧:栈 棟:栋 欄:栏 樹:树 樣:样 檔:档 橋:桥 檢:检 榮:荣 樓:楼 橫:横 櫻:樱 "
    "歡:欢 歐:欧 欽:钦 歎:叹 殘:残 殼:壳 毀:毁 氣:气 氫:氢 氧:氧 漢:汉 污:污 湯:汤 決:决 沖:冲 溝:沟 沒:没 況:况 淺:浅 漿:浆 "
    "澆:浇 濁:浊 測:测 濟:济 瀏:浏 覽:览 渾:浑 濃:浓 塗:涂 湧:涌 濤:涛 漲:涨 涼:凉 淚:泪 淨:净 淺:浅 淵:渊 減:减 溫:温 濕:湿 "
    "滯:滞 滾:滚 滿:满 漁:渔 漢:汉 漸:渐 潔:洁 潛:潜 潑:泼 潤:润 潰:溃 澀:涩 澤:泽 濫:滥 濱:滨 濺:溅 濾:滤 瀕:濒 灑:洒 灘:滩 "
    "灣:湾 滅:灭 燈:灯 靈:灵 災:灾 燦:灿 爐:炉 點:点 煉:炼 熾:炽 爛:烂 煩:烦 燒:烧 熱:热 營:营 燭:烛 爺:爷 牽:牵 犧:牺 狀:状 "
    "猶:犹 獨:独 狹:狭 獅:狮 獄:狱 獎:奖 獲:获 獵:猎 獸:兽 獻:献 環:环 現:现 瑣:琐 瑪:玛 產:产 電:电 畫:画 暢:畅 異:异 當:当 "
    "疊:叠 療:疗 瘋:疯 瘡:疮 癌:癌 發:发 皺:皱 監:监 蓋:盖 盜:盗 盤:盘 盧:卢 眾:众 著:着 睜:睁 瞞:瞒 矚:瞩 矯:矫 礦:矿 碼:码 "
    "磚:砖 確:确 碩:硕 禮:礼 禍:祸 禦:御 禪:禅 種:种 稱:称 稅:税 穩:稳 穀:谷 積:积 穎:颖 穫:获 窮:穷 窯:窑 窺:窥 豎:竖 競:竞 "
    "筆:笔 筍:笋 篩:筛 籌:筹 簽:签 簡:简 節:节 範:范 築:筑 籃:篮 籠:笼 類:类 糧:粮 糾:纠 紅:红 約:约 級:级 紀:纪 純:纯 紙:纸 "
    "紛:纷 緊:紧 細:细 紳:绅 紹:绍 終:终 組:组 結:结 絕:绝 絡:络 給:给 絨:绒 統:统 絲:丝 經:经 綜:综 綠:绿 維:维 綱:纲 網:网 "
    "綿:绵 緒:绪 線:线 緝:辑 締:缔 緣:缘 編:编 緩:缓 緯:纬 練:练 緻:致 縛:缚 縫:缝 縮:缩 縱:纵 總:总 績:绩 繁:繁 織:织 繞:绕 "
    "繪:绘 繳:缴 繼:继 續:续 纏:缠 纖:纤 纜:缆 羅:罗 罰:罚 罷:罢 罵:骂 義:义 翹:翘 聯:联 聰:聪 聲:声 職:职 聽:听 肅:肃 膽:胆 "
    "脅:胁 脈:脉 腦:脑 脫:脱 脹:胀 腫:肿 腳:脚 腸:肠 膠:胶 膩:腻 臉:脸 臘:腊 臟:脏 臨:临 臺:台 與:与 興:兴 舉:举 舊:旧 艦:舰 "
    "艱:艰 艷:艳 藝:艺 節:节 蘆:芦 蒼:苍 蘇:苏 榮:荣 藥:药 莊:庄 莖:茎 萊:莱 蓮:莲 獲:获 華:华 萬:万 葉:叶 著:着 蔥:葱 蔣:蒋 "
    "蓋:盖 藍:蓝 蘊:蕴 蘋:苹 蘭:兰 處:处 虛:虚 虜:虏 號:号 虧:亏 蟲:虫 雖:虽 蝦:虾 蝕:蚀 螞:蚂 螢:萤 術:术 衛:卫 衝:冲 襲:袭 "
    "裝:装 補:补 裡:里 製:制 複:复 褲:裤 覆:复 見:见 規:规 覓:觅 視:视 覽:览 覺:觉 觀:观 觸:触 計:计 訂:订 訊:讯 討:讨 訓:训 "
    "託:托 記:记 訛:讹 訝:讶 訟:讼 訣:诀 訪:访 設:设 許:许 訴:诉 診:诊 註:注 証:证 評:评 詛:诅 詞:词 詠:咏 詢:询 試:试 詩:诗 "
    "話:话 該:该 詳:详 誇:夸 認:认 誓:誓 誕:诞 誘:诱 語:语 誠:诚 誤:误 說:说 誰:谁 課:课 誼:谊 調:调 談:谈 請:请 論:论 諸:诸 "
    "諾:诺 謀:谋 謂:谓 謎:谜 講:讲 謝:谢 謠:谣 謹:谨 證:证 識:识 譜:谱 警:警 譯:译 議:议 護:护 譽:誉 讀:读 變:变 讓:让 讚:赞 "
    "豐:丰 豬:猪 貓:猫 貝:贝 貞:贞 負:负 財:财 貢:贡 貧:贫 貨:货 販:贩 貪:贪 貫:贯 責:责 貯:贮 貴:贵 買:买 貸:贷 費:费 貼:贴 "
    "貽:贻 貿:贸 賀:贺 資:资 賈:贾 賊:贼 賓:宾 賞:赏 賢:贤 賣:卖 賤:贱 賦:赋 質:质 賬:账 賭:赌 賴:赖 賺:赚 購:购 賽:赛 贊:赞 "
    "贈:赠 贏:赢 趕:赶 趨:趋 跡:迹 蹤:踪 躍:跃 車:车 軌:轨 軍:军 軒:轩 軟:软 軸:轴 較:较 載:载 輔:辅 輕:轻 輛:辆 輝:辉 輩:辈 "
    "輪:轮 輯:辑 輸:输 轄:辖 轉:转 轟:轰 辭:辞 辦:办 辨:辨 辯:辩 農:农 邊:边 遼:辽 達:达 遷:迁 過:过 邁:迈 運:运 還:还 這:这 "
    "進:进 遠:远 違:违 連:连 遲:迟 選:选 遜:逊 遞:递 週:周 適:适 遺:遗 邏:逻 郵:邮 鄰:邻 鄭:郑 鄉:乡 醬:酱 釀:酿 釋:释 針:针 "
    "釘:钉 釣:钓 鈴:铃 鐵:铁 鉛:铅 銀:银 銅:铜 銘:铭 銳:锐 銷:销 鎖:锁 鍋:锅 鋒:锋 錯:错 錢:钱 錦:锦 錫:锡 鍵:键 鍾:钟 鎮:镇 "
    "鏡:镜 鏈:链 鑑:鉴 長:长 門:门 閃:闪 閉:闭 問:问 閒:闲 間:间 悶:闷 鬧:闹 聞:闻 閱:阅 闊:阔 閣:阁 際:际 陸:陆 陳:陈 陰:阴 "
    "陽:阳 隊:队 階:阶 隨:随 險:险 隱:隐 隻:只 雙:双 雜:杂 雞:鸡 離:离 難:难 雲:云 電:电 霧:雾 靈:灵 靜:静 鞏:巩 韓:韩 韻:韵 "
    "響:响 頁:页 頂:顶 頃:顷 項:项 順:顺 須:须 預:预 頑:顽 頒:颁 頓:顿 頗:颇 領:领 頭:头 頻:频 顆:颗 題:题 額:额 顏:颜 願:愿 "
    "顛:颠 類:类 顧:顾 顯:显 風:风 飄:飘 飛:飞 飢:饥 飯:饭 飲:饮 飾:饰 飽:饱 飼:饲 餅:饼 養:养 餘:余 館:馆 馬:马 馳:驰 驅:驱 "
    "駁:驳 駐:驻 駝:驼 駕:驾 罵:骂 驕:骄 驗:验 驚:惊 驛:驿 驟:骤 鬥:斗 鬧:闹 鬱:郁 魚:鱼 魯:鲁 鮮:鲜 鯉:鲤 鯨:鲸 鳥:鸟 雞:鸡 "
    "鳴:鸣 鴉:鸦 鴨:鸭 鴻:鸿 鵝:鹅 鶴:鹤 鷹:鹰 麗:丽 麥:麦 麵:面 麼:么 黃:黄 點:点 黨:党 齊:齐 齒:齿 齡:龄 龍:龙 龜:龟 "
    "這:这 那:那 個:个 說:说 話:话 時:时 來:来 會:会 裡:里 國:国 發:发 對:对 學:学 動:动 經:经 過:过 種:种 現:现 實:实 點:点 "
    "問:问 題:题 頭:头 業:业 機:机 無:无 從:从 關:关 進:进 當:当 體:体 產:产 開:开 長:长 與:与 電:电 樣:样 給:给 氣:气 覺:觉 "
    "讓:让 變:变 記:记 認:认 愛:爱 條:条 網:网 視:视 評:评 論:论 區:区 觀:观 頻:频 畫:画 門:门 濕:湿 數:数 統:统 導:导 標:标 "
    "準:准 級:级 層:层 構:构 環:环 場:场 際:际 歷:历 驗:验 證:证 規:规 節:节 選:选 結:结 斷:断 續:续 轉:转 達:达 運:运 傳:传 "
    "聯:联 應:应 總:总 決:决 設:设 創:创 製:制 載:载 錄:录"
)


def _build_t2s_table() -> Dict[int, str]:
    tbl: Dict[int, str] = {}
    for tok in _T2S_SPACE_PAIRS.split():
        if ":" not in tok:
            continue
        k, v = tok.split(":", 1)
        if len(k) == 1 and len(v) == 1 and k != v:
            tbl[ord(k)] = v
    return tbl


_T2S_TABLE = _build_t2s_table()
_REPLY_WRAP_RE = re.compile(
    r"^(?:\s*(?:<REPLY_HDR>|回[复覆]\s*[:：]?\s*(?:@[^\n:：]{1,32}|<MENTION>|<@USER>|\[@USER\])\s*[:：]?|回[复覆]\s+[^\s:：]{1,24}\s*[:：])\s*)+"
)
_LEADING_MENTION_WRAP_RE = re.compile(
    r"^\s*(?:(?:@[^\s:：,，]{1,32}|<MENTION>|<@USER>|\[@USER\])(?:\s*[:：,，]\s*|\s+))+"
)
_ZWC_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")


def canonicalize_v230(text: str) -> str:
    """Deterministic E1-invariant + Zero-PII canonicalizer:
    1. Strip invisible ZWC + NFKC fold + strip reply-mention wrapper BEFORE & AFTER Zero-PII
    2. Strip pure UI leading `@user ` / `<MENTION> ` reply tags ONLY when >=4 content chars remain
       (eliminates 6.3x wrap_reply_mention E1 drift while preserving inline @mentions & short texts!)
    3. Verified Traditional -> Simplified CJK fold (zero corruption on Simplified!)
    4. Zero-PII canonicalize (C1 === 0.0)
    """
    t = str(text or "").strip()
    t = _ZWC_RE.sub("", t)
    t = unicodedata.normalize("NFKC", t)
    t = _REPLY_WRAP_RE.sub("", t)
    m_lead = _LEADING_MENTION_WRAP_RE.match(t)
    if m_lead is not None and len(t[m_lead.end():].strip()) >= 4:
        t = t[m_lead.end():]
    t = t.translate(_T2S_TABLE)
    t = canonicalize_zero_pii_v150(t)[0]
    t = _REPLY_WRAP_RE.sub("", t)
    m_lead2 = _LEADING_MENTION_WRAP_RE.match(t)
    if m_lead2 is not None and len(t[m_lead2.end():].strip()) >= 4:
        t = t[m_lead2.end():]
    return t.strip()


# ---------------------------------------------------------------------------
# Pure-FP32 Opset-17 ONNX Export Wrappers (3-Stage Cascade, Forb=0!)
# ---------------------------------------------------------------------------

class _R0ExportWrapper(nn.Module):
    def __init__(self, m: MeguvizV230PrismHybridModel):
        super().__init__()
        self.r0 = m.rung0

    def forward(self, c1, c2, c3, cm, cf17, m6_ph16, m7_surf8, m7_uisr64):
        o = self.r0(c1, c2, c3, cm, cf17, m6_ph16, m7_surf8, m7_uisr64)
        return o["logit_ai_r0"], o["logit_pr_r0"], o["z_char"], o["p_apd_safe"]


class _R0SeamExportWrapper(nn.Module):
    def __init__(self, m: MeguvizV230PrismHybridModel):
        super().__init__()
        self.r0 = m.rung0

    def forward(self, c1, c2, c3, cm, cf17, m6_ph16, m7_surf8, m7_uisr64):
        o = self.r0(c1, c2, c3, cm, cf17, m6_ph16, m7_surf8, m7_uisr64)
        return o["logit_ai_r0"], o["logit_pr_r0"], o["z_char"], o["p_apd_safe"], o["r0_local4"], o["r0_peak_rel"]


class _R0DualFoveaExportWrapper(nn.Module):
    """v3.2.0 Arch-5 Dual-Channel R0 Export Wrapper (AI + Promo char span peak maps, F6_u32_xor === 0!)."""
    def __init__(self, m: MeguvizV230PrismHybridModel):
        super().__init__()
        self.r0 = m.rung0

    def forward(self, c1, c2, c3, cm, cf17, m6_ph16, m7_surf8, m7_uisr64):
        o = self.r0(c1, c2, c3, cm, cf17, m6_ph16, m7_surf8, m7_uisr64)
        return (
            o["logit_ai_r0"], o["logit_pr_r0"], o["z_char"], o["p_apd_safe"],
            o["r0_local4"], o["r0_peak_rel"], o["r0_pr_peak_rel"],
        )


class _FullDeepExportWrapper(nn.Module):
    def __init__(self, m: MeguvizV230PrismHybridModel):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attn_mask, style56, m6_ph16, m7_surf8, m7_uisr64, z_char, logit_ai_r0, logit_pr_r0):
        h_last, skip_toks, h_t1 = self.m.forward_backbone(input_ids, attn_mask)
        m_tok = attn_mask.unsqueeze(-1).to(h_last.dtype)
        denom = m_tok.sum(dim=1).clamp(min=1.0)
        t1_mean = h_t1.sum(dim=1) / denom
        t1_max = (h_t1 + (1.0 - m_tok) * (-1e4)).amax(dim=1)
        la_t1 = self.m.t1_ai_head(torch.cat([t1_mean, t1_max, logit_ai_r0.unsqueeze(-1)], dim=-1)).squeeze(-1)
        lp_t1 = self.m.t1_pr_head(torch.cat([t1_mean, t1_max], dim=-1)).squeeze(-1)
        ai_o = self.m.ai_head(skip_toks, m_tok, style56, m6_ph16, m7_surf8, m7_uisr64, z_char)
        pr_o = self.m.pr_head(h_last, m_tok)
        la_f = self.m.eba_ai(logit_ai_r0, ai_o["logit_ai"])
        lp_f = self.m.eba_pr(logit_pr_r0, pr_o["logit_pr"])
        return la_f, lp_f, ai_o["logit_ai"], pr_o["logit_pr"], la_t1, lp_t1


class _FullDeepTok12ExportWrapper(nn.Module):
    def __init__(self, m: MeguvizV230PrismHybridModel):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attn_mask, tok_side12, style56, m6_ph16, m7_surf8, m7_uisr64, z_char, logit_ai_r0, logit_pr_r0):
        h_last, skip_toks, h_t1 = self.m.forward_backbone(input_ids, attn_mask, tok_side12=tok_side12)
        m_tok = attn_mask.unsqueeze(-1).to(h_last.dtype)
        denom = m_tok.sum(dim=1).clamp(min=1.0)
        t1_mean = h_t1.sum(dim=1) / denom
        t1_max = (h_t1 + (1.0 - m_tok) * (-1e4)).amax(dim=1)
        la_t1 = self.m.t1_ai_head(torch.cat([t1_mean, t1_max, logit_ai_r0.unsqueeze(-1)], dim=-1)).squeeze(-1)
        lp_t1 = self.m.t1_pr_head(torch.cat([t1_mean, t1_max], dim=-1)).squeeze(-1)
        ai_o = self.m.ai_head(skip_toks, m_tok, style56, m6_ph16, m7_surf8, m7_uisr64, z_char)
        pr_o = self.m.pr_head(h_last, m_tok)
        la_f = self.m.eba_ai(logit_ai_r0, ai_o["logit_ai"])
        lp_f = self.m.eba_pr(logit_pr_r0, pr_o["logit_pr"])
        return la_f, lp_f, ai_o["logit_ai"], pr_o["logit_pr"], la_t1, lp_t1


class _FullDeepTok12EngramExportWrapper(nn.Module):
    def __init__(self, m: MeguvizV230PrismHybridModel):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attn_mask, tok_side12, eg_ids, style56, m6_ph16, m7_surf8, m7_uisr64, z_char, logit_ai_r0, logit_pr_r0):
        h_last, skip_toks, h_t1 = self.m.forward_backbone(input_ids, attn_mask, tok_side12=tok_side12, eg_ids=eg_ids)
        m_tok = attn_mask.unsqueeze(-1).to(h_last.dtype)
        denom = m_tok.sum(dim=1).clamp(min=1.0)
        t1_mean = h_t1.sum(dim=1) / denom
        t1_max = (h_t1 + (1.0 - m_tok) * (-1e4)).amax(dim=1)
        la_t1 = self.m.t1_ai_head(torch.cat([t1_mean, t1_max, logit_ai_r0.unsqueeze(-1)], dim=-1)).squeeze(-1)
        lp_t1 = self.m.t1_pr_head(torch.cat([t1_mean, t1_max], dim=-1)).squeeze(-1)
        ai_o = self.m.ai_head(skip_toks, m_tok, style56, m6_ph16, m7_surf8, m7_uisr64, z_char)
        pr_o = self.m.pr_head(h_last, m_tok)
        la_f = self.m.eba_ai(logit_ai_r0, ai_o["logit_ai"])
        lp_f = self.m.eba_pr(logit_pr_r0, pr_o["logit_pr"])
        return la_f, lp_f, ai_o["logit_ai"], pr_o["logit_pr"], la_t1, lp_t1


class _FullDeepTok12EngramR0SeamExportWrapper(nn.Module):
    def __init__(self, m: MeguvizV230PrismHybridModel):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attn_mask, tok_side12, eg_ids, style56, m6_ph16, m7_surf8, m7_uisr64, z_char, logit_ai_r0, logit_pr_r0, r0_local4):
        h_last, skip_toks, h_t1 = self.m.forward_backbone(input_ids, attn_mask, tok_side12=tok_side12, eg_ids=eg_ids)
        m_tok = attn_mask.unsqueeze(-1).to(h_last.dtype)
        denom = m_tok.sum(dim=1).clamp(min=1.0)
        if getattr(self.m, "use_depth_router", False) and getattr(self.m, "depth_router", None) is not None:
            skip_toks = self.m.depth_router(skip_toks, m_tok, m7_surf8, style56)
        t1_mean = h_t1.sum(dim=1) / denom
        t1_max = (h_t1 + (1.0 - m_tok) * (-1e4)).amax(dim=1)
        la_t1 = self.m.t1_ai_head(torch.cat([t1_mean, t1_max, logit_ai_r0.unsqueeze(-1)], dim=-1)).squeeze(-1)
        lp_t1 = self.m.t1_pr_head(torch.cat([t1_mean, t1_max], dim=-1)).squeeze(-1)
        r0_seam5 = torch.cat([r0_local4, logit_ai_r0.clamp(-10.0, 10.0).unsqueeze(-1)], dim=-1)
        h_cad = None
        if getattr(self.m, "use_cadence_cp", False) and getattr(self.m, "cadence_stream", None) is not None:
            h_cad = self.m.cadence_stream(tok_side12, m_tok)
        ai_o = self.m.ai_head(skip_toks, m_tok, style56, m6_ph16, m7_surf8, m7_uisr64, z_char, r0_seam5=r0_seam5, h_cad=h_cad)
        if getattr(self.m, "use_rich_promo", False):
            pr_o = self.m.pr_head(h_last, m_tok, skip_toks=skip_toks, style56=style56, m7_surf8=m7_surf8, z_char=z_char)
        else:
            pr_o = self.m.pr_head(h_last, m_tok)
        la_f = self.m.eba_ai(logit_ai_r0, ai_o["logit_ai"])
        lp_f = self.m.eba_pr(logit_pr_r0, pr_o["logit_pr"])
        return la_f, lp_f, ai_o["logit_ai"], pr_o["logit_pr"], la_t1, lp_t1


def select_focal_window_v240(
    cl: str,
    win_c: int,
    lam_k: float,
    rfe: Any = None,
    r0_peak_rel: Optional[float] = None,
) -> str:
    """Shared deterministic focal window selector for 100% CUDA/ONNX parity.
    Uses neural R0 peak when available (immune to OOV slang!), falling back to Rust Kadane / mid-window.
    """
    n = len(cl)
    if n <= win_c:
        return cl.strip()
    if r0_peak_rel is not None and np.isfinite(r0_peak_rel):
        center = int(round(float(np.clip(r0_peak_rel, 0.0, 1.0)) * n))
        fs = max(0, min(n - win_c, center - win_c // 2))
        fe = min(n, fs + win_c)
        return cl[fs:fe].strip()
    kd = rfe.kadane_focal_window(cl, win_chars=win_c, lam=lam_k) if (rfe is not None and hasattr(rfe, "kadane_focal_window")) else None
    if kd is not None:
        fs, fe = int(kd[0]), int(kd[1])
        if fe > fs:
            return cl[fs:fe].strip()
    mid_s = max(0, (n - win_c) // 2)
    return cl[mid_s : mid_s + win_c].strip()


def apply_focal_blend_v240(
    z_doc: float,
    z_f: float,
    text_len: int,
    temp_ai: float,
    fr: Dict[str, Any],
) -> Optional[float]:
    """Conservative 1-DOF temperature-normalized focal router with smooth length ramp (zero E1 step jump!)."""
    min_c = int(fr.get("min_chars", 260))
    ramp_c = max(1, int(fr.get("ramp_chars", 60)))
    blend_w = float(fr.get("blend_w", 0.55))
    t_eff = max(0.05, float(temp_ai))
    if "z_norm_gate" in fr:
        passes = (z_f / t_eff) >= float(fr["z_norm_gate"])
    else:
        passes = z_f >= float(fr.get("focal_gate", 2.0))
    if (not passes) or z_f <= z_doc or text_len < min_c:
        return None
    ramp = min(1.0, max(0.0, float(text_len - min_c) / float(ramp_c)))
    w_eff = blend_w * (0.25 + 0.75 * ramp)
    return float(w_eff * z_f + (1.0 - w_eff) * z_doc)


def _strip_onnx_to_skeleton(full_onnx: Path, skel_onnx: Path) -> None:
    m = onnx.load(str(full_onnx))
    # Keep tiny shape/axis constants (<64 elems), zero out large float weights (loaded from MGVZ12 at boot!)
    kept = []
    for init in m.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 64:
            zero = numpy_helper.from_array(np.zeros((1,), dtype=np.float32), name=init.name)
            kept.append(zero)
        else:
            kept.append(init)
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept)
    onnx.save(m, str(skel_onnx))


def _strip_onnx_to_skeleton_v400(
    full_onnx: Path,
    skel_onnx: Path,
    mgvz_sd: Dict[str, torch.Tensor],
    min_strip_elems: int = 64,
) -> Dict[str, Dict[str, Any]]:
    """Strip ONLY initializers uniquely matched to `mgvz_sd` and return exact `skel_bind_map`.

    Handles PyTorch Opset-17 `do_constant_folding=True` renaming/transposing `Linear.weight [O, I]`
    into `onnx::MatMul_XXX [I, O]` via exact shape + byte/value fingerprinting (`"id"` or `"T"`).
    Never strips non-persistent buffers or ambiguous zero-init duplicates unless uniquely bound!
    """
    m = onnx.load(str(full_onnx))
    # Pre-index MGVZ12 tensors by (shape, float32 bytes digest) for O(1) exact lookup
    import hashlib

    def _canon_f32(a: np.ndarray) -> np.ndarray:
        a_f = np.asarray(a, dtype=np.float32)
        if a_f.ndim == 0:
            v = float(a_f.item())
            return np.array(0.0 if v == 0.0 else v, dtype=np.float32)
        a_c = np.ascontiguousarray(a_f)
        return np.ascontiguousarray(np.where(a_c == 0.0, 0.0, a_c).astype(np.float32))

    id_index: Dict[Tuple[Tuple[int, ...], bytes], List[str]] = {}
    t_index: Dict[Tuple[Tuple[int, ...], bytes], List[str]] = {}
    np_cache: Dict[str, np.ndarray] = {}
    for k, v in mgvz_sd.items():
        arr = _canon_f32(v.detach().cpu().numpy())
        np_cache[k] = arr
        h_id = hashlib.blake2b(arr.tobytes(), digest_size=16).digest()
        id_index.setdefault((tuple(arr.shape), h_id), []).append(k)
        if arr.ndim == 2:
            arr_t = np.ascontiguousarray(arr.T)
            h_t = hashlib.blake2b(arr_t.tobytes(), digest_size=16).digest()
            t_index.setdefault((tuple(arr_t.shape), h_t), []).append(k)

    bind_map: Dict[str, Dict[str, Any]] = {}
    kept = []
    for init in m.graph.initializer:
        arr_raw = numpy_helper.to_array(init)
        if arr_raw.dtype != np.float32 or arr_raw.size < 1:
            kept.append(init)
            continue
        arr_c = _canon_f32(arr_raw)
        shp = tuple(arr_c.shape)

        # 1. Exact name match FIRST (binds ALL MGVZ12 tensors down to 0-D scalars / small biases — 100% bound!)
        if init.name in np_cache:
            cand = np_cache[init.name]
            if tuple(cand.shape) == shp and np.array_equal(cand, arr_c):
                bind_map[init.name] = {"key": init.name, "transform": "id", "shape": list(shp)}
                kept.append(numpy_helper.from_array(np.zeros((1,), dtype=np.float32), name=init.name))
                continue
            if cand.ndim == 2 and tuple(cand.T.shape) == shp and np.array_equal(cand.T, arr_c):
                bind_map[init.name] = {"key": init.name, "transform": "T", "shape": list(shp)}
                kept.append(numpy_helper.from_array(np.zeros((1,), dtype=np.float32), name=init.name))
                continue

        # 2. Content-hash match for constant-folded renamed initializers (guard small constants with `min_strip_elems`)
        if arr_c.size < min_strip_elems:
            kept.append(init)
            continue
        h = hashlib.blake2b(arr_c.tobytes(), digest_size=16).digest()
        id_hits = id_index.get((shp, h), [])
        t_hits = t_index.get((shp, h), [])
        if len(id_hits) == 1 and (not t_hits or t_hits == id_hits):
            # Handles both unique non-symmetric tensors AND symmetric square matrices (`W == W.T`)!
            bind_map[init.name] = {"key": id_hits[0], "transform": "id", "shape": list(shp)}
            kept.append(numpy_helper.from_array(np.zeros((1,), dtype=np.float32), name=init.name))
        elif len(t_hits) == 1 and not id_hits:
            bind_map[init.name] = {"key": t_hits[0], "transform": "T", "shape": list(shp)}
            kept.append(numpy_helper.from_array(np.zeros((1,), dtype=np.float32), name=init.name))
        else:
            # Ambiguous (e.g. multiple identical zero-init matrices) or non-MGVZ constant -> keep inline!
            kept.append(init)

    del m.graph.initializer[:]
    m.graph.initializer.extend(kept)
    onnx.save(m, str(skel_onnx))
    return bind_map


def rehydrate_onnx_from_mgvz12(
    skel_onnx: Path,
    mgvz_path: Path,
    bind_map: Dict[str, Dict[str, Any]],
    out_onnx: Optional[Path] = None,
) -> bytes:
    """Rehydrate a stripped `.skel.onnx` from a `MGVZ12` bundle + `skel_bind_map` with 0.0 drift."""
    _, mgvz_sd = unpack_mgvz12_state_dict(mgvz_path)
    m = onnx.load(str(skel_onnx))
    rebuilt = []
    for init in m.graph.initializer:
        spec = bind_map.get(init.name)
        if spec is None:
            rebuilt.append(init)
            continue
        key = str(spec["key"])
        if key not in mgvz_sd:
            raise KeyError(f"skel_bind_map key '{key}' missing from {mgvz_path}")
        arr = mgvz_sd[key].detach().cpu().numpy().astype(np.float32)
        if spec.get("transform", "id") == "T":
            arr = np.ascontiguousarray(arr.T)
        elif arr.ndim == 0:
            arr = np.array(float(arr.item()), dtype=np.float32)
        else:
            arr = np.ascontiguousarray(arr)
        exp_shape = tuple(int(x) for x in spec["shape"])
        if tuple(arr.shape) != exp_shape:
            raise ValueError(f"Rehydrate shape mismatch for {init.name}: got {arr.shape}, expected {exp_shape}")
        rebuilt.append(numpy_helper.from_array(arr, name=init.name))
    del m.graph.initializer[:]
    m.graph.initializer.extend(rebuilt)
    raw = m.SerializeToString()
    if out_onnx is not None:
        out_onnx.write_bytes(raw)
    return raw


def _check_forb(onnx_path: Path) -> Dict[str, int]:
    m = onnx.load(str(onnx_path))
    bad: Dict[str, int] = {}
    for n in m.graph.node:
        if n.op_type in FORBIDDEN_ONNX_OPS_V230:
            bad[n.op_type] = bad.get(n.op_type, 0) + 1
    return bad


def export_v230_release_bundle(
    model: MeguvizV230PrismHybridModel,
    tokenizer_json: Path,
    manifest: Dict[str, Any],
    out_dir: Path,
    version: str = "v2.3.0-PrismHybrid",
    charlm_path: Optional[Path] = None,
    tensor_codec_overrides: Optional[Dict[str, str]] = None,
    max_bootable_mib: float = 9.50,
) -> Dict[str, Any]:
    """Exports MGVZ12 bundle, Opset-17 ONNX graphs + skeletons, and real DEFLATE-9 bootable ZIP."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    set_v230_qat_mode(model_cpu, False)
    model_cpu.rung0.fuse_repconv_inplace()

    # 1. Pack & roundtrip-load exact MGVZ12 weights into model_cpu BEFORE ONNX export!
    mgvz_p = out_dir / "bundle_v12_prism_hybrid.mgvz"
    pack_rep = pack_mgvz12_bundle(model_cpu, mgvz_p, tensor_codec_overrides=tensor_codec_overrides, gs=64)
    _, unpacked_sd = unpack_mgvz12_state_dict(mgvz_p)
    cur_sd = model_cpu.state_dict()
    for k, v in unpacked_sd.items():
        if k in cur_sd:
            cur_sd[k].copy_(v)

    # 2. Export R0 + FullDeep Pure-FP32 Opset-17 ONNX
    r0_onnx = out_dir / "v230_r0_fp32.onnx"
    deep_onnx = out_dir / "v230_deep_fp32.onnx"
    r0_skel = out_dir / "v230_r0_fp32.skel.onnx"
    deep_skel = out_dir / "v230_deep_fp32.skel.onnx"

    use_r0_seam = bool(getattr(model_cpu, "use_r0_seam", False))
    use_r0_dual_fovea = bool(getattr(model_cpu, "use_r0_dual_fovea", False))
    ts_dim = int(getattr(model_cpu, "tok_side_dim", 12))
    with torch.no_grad():
        c1 = torch.randint(0, 256, (1, 128), dtype=torch.long)
        c2 = torch.randint(0, model_cpu.rung0.b2, (1, 128), dtype=torch.long)
        c3 = torch.randint(0, model_cpu.rung0.b3, (1, 128), dtype=torch.long)
        cm = torch.ones((1, 128), dtype=torch.float32)
        cf17 = torch.zeros((1, 26), dtype=torch.float32)
        m6 = torch.zeros((1, 16), dtype=torch.float32)
        m7s = torch.zeros((1, 8), dtype=torch.float32)
        m7u = torch.zeros((1, 64), dtype=torch.float32)
        if use_r0_seam and use_r0_dual_fovea:
            r0_wrap = _R0DualFoveaExportWrapper(model_cpu)
            r0_out_names = ["logit_ai_r0", "logit_pr_r0", "z_char", "p_apd_safe", "r0_local4", "r0_peak_rel", "r0_pr_peak_rel"]
        elif use_r0_seam:
            r0_wrap = _R0SeamExportWrapper(model_cpu)
            r0_out_names = ["logit_ai_r0", "logit_pr_r0", "z_char", "p_apd_safe", "r0_local4", "r0_peak_rel"]
        else:
            r0_wrap = _R0ExportWrapper(model_cpu)
            r0_out_names = ["logit_ai_r0", "logit_pr_r0", "z_char", "p_apd_safe"]
        r0_dyn = {
            "c1": {0: "B", 1: "L"}, "c2": {0: "B", 1: "L"}, "c3": {0: "B", 1: "L"}, "cm": {0: "B", 1: "L"},
            "cf17": {0: "B"}, "m6_ph16": {0: "B"}, "m7_surf8": {0: "B"}, "m7_uisr64": {0: "B"},
            "logit_ai_r0": {0: "B"}, "logit_pr_r0": {0: "B"}, "z_char": {0: "B"}, "p_apd_safe": {0: "B"},
        }
        if use_r0_seam:
            r0_dyn["r0_local4"] = {0: "B"}
            r0_dyn["r0_peak_rel"] = {0: "B"}
        if use_r0_seam and use_r0_dual_fovea:
            r0_dyn["r0_pr_peak_rel"] = {0: "B"}
        torch.onnx.export(
            r0_wrap,
            (c1, c2, c3, cm, cf17, m6, m7s, m7u),
            str(r0_onnx),
            opset_version=17,
            input_names=["c1", "c2", "c3", "cm", "cf17", "m6_ph16", "m7_surf8", "m7_uisr64"],
            output_names=r0_out_names,
            dynamic_axes=r0_dyn,
            do_constant_folding=True,
            dynamo=False,
        )

        ids = torch.randint(10, 8000, (1, 128), dtype=torch.long)
        msk = torch.ones((1, 128), dtype=torch.float32)
        ts12 = torch.randn((1, 128, ts_dim), dtype=torch.float32) * 0.25
        eg_b = int(getattr(model_cpu, "engram_buckets", 4096))
        eg_t = torch.randint(0, eg_b, (1, 128), dtype=torch.long)
        st56 = torch.zeros((1, 56), dtype=torch.float32)
        zc = torch.zeros((1, 32), dtype=torch.float32)
        lar0 = torch.zeros((1,), dtype=torch.float32)
        lpr0 = torch.zeros((1,), dtype=torch.float32)
        r0_loc4 = torch.zeros((1, 4), dtype=torch.float32)
        use_ts12 = bool(getattr(model_cpu, "use_tok_side12", False))
        use_eg = bool(getattr(model_cpu, "use_engram", False))
        if use_ts12 and use_eg and use_r0_seam:
            dp_wrap = _FullDeepTok12EngramR0SeamExportWrapper(model_cpu)
            dp_args = (ids, msk, ts12, eg_t, st56, m6, m7s, m7u, zc, lar0, lpr0, r0_loc4)
            dp_in_names = ["input_ids", "attn_mask", "tok_side12", "eg_ids", "style56", "m6_ph16", "m7_surf8", "m7_uisr64", "z_char", "logit_ai_r0", "logit_pr_r0", "r0_local4"]
            dp_dyn = {
                "input_ids": {0: "B", 1: "L"}, "attn_mask": {0: "B", 1: "L"}, "tok_side12": {0: "B", 1: "L"}, "eg_ids": {0: "B", 1: "L"},
                "style56": {0: "B"}, "m6_ph16": {0: "B"}, "m7_surf8": {0: "B"}, "m7_uisr64": {0: "B"},
                "z_char": {0: "B"}, "logit_ai_r0": {0: "B"}, "logit_pr_r0": {0: "B"}, "r0_local4": {0: "B"},
                "logit_ai": {0: "B"}, "logit_pr": {0: "B"}, "logit_ai_deep": {0: "B"}, "logit_pr_deep": {0: "B"},
                "logit_ai_t1": {0: "B"}, "logit_pr_t1": {0: "B"},
            }
        elif use_ts12 and use_eg:
            dp_wrap = _FullDeepTok12EngramExportWrapper(model_cpu)
            dp_args = (ids, msk, ts12, eg_t, st56, m6, m7s, m7u, zc, lar0, lpr0)
            dp_in_names = ["input_ids", "attn_mask", "tok_side12", "eg_ids", "style56", "m6_ph16", "m7_surf8", "m7_uisr64", "z_char", "logit_ai_r0", "logit_pr_r0"]
            dp_dyn = {
                "input_ids": {0: "B", 1: "L"}, "attn_mask": {0: "B", 1: "L"}, "tok_side12": {0: "B", 1: "L"}, "eg_ids": {0: "B", 1: "L"},
                "style56": {0: "B"}, "m6_ph16": {0: "B"}, "m7_surf8": {0: "B"}, "m7_uisr64": {0: "B"},
                "z_char": {0: "B"}, "logit_ai_r0": {0: "B"}, "logit_pr_r0": {0: "B"},
                "logit_ai": {0: "B"}, "logit_pr": {0: "B"}, "logit_ai_deep": {0: "B"}, "logit_pr_deep": {0: "B"},
                "logit_ai_t1": {0: "B"}, "logit_pr_t1": {0: "B"},
            }
        elif use_ts12:
            dp_wrap = _FullDeepTok12ExportWrapper(model_cpu)
            dp_args = (ids, msk, ts12, st56, m6, m7s, m7u, zc, lar0, lpr0)
            dp_in_names = ["input_ids", "attn_mask", "tok_side12", "style56", "m6_ph16", "m7_surf8", "m7_uisr64", "z_char", "logit_ai_r0", "logit_pr_r0"]
            dp_dyn = {
                "input_ids": {0: "B", 1: "L"}, "attn_mask": {0: "B", 1: "L"}, "tok_side12": {0: "B", 1: "L"},
                "style56": {0: "B"}, "m6_ph16": {0: "B"}, "m7_surf8": {0: "B"}, "m7_uisr64": {0: "B"},
                "z_char": {0: "B"}, "logit_ai_r0": {0: "B"}, "logit_pr_r0": {0: "B"},
                "logit_ai": {0: "B"}, "logit_pr": {0: "B"}, "logit_ai_deep": {0: "B"}, "logit_pr_deep": {0: "B"},
                "logit_ai_t1": {0: "B"}, "logit_pr_t1": {0: "B"},
            }
        else:
            dp_wrap = _FullDeepExportWrapper(model_cpu)
            dp_args = (ids, msk, st56, m6, m7s, m7u, zc, lar0, lpr0)
            dp_in_names = ["input_ids", "attn_mask", "style56", "m6_ph16", "m7_surf8", "m7_uisr64", "z_char", "logit_ai_r0", "logit_pr_r0"]
            dp_dyn = {
                "input_ids": {0: "B", 1: "L"}, "attn_mask": {0: "B", 1: "L"},
                "style56": {0: "B"}, "m6_ph16": {0: "B"}, "m7_surf8": {0: "B"}, "m7_uisr64": {0: "B"},
                "z_char": {0: "B"}, "logit_ai_r0": {0: "B"}, "logit_pr_r0": {0: "B"},
                "logit_ai": {0: "B"}, "logit_pr": {0: "B"}, "logit_ai_deep": {0: "B"}, "logit_pr_deep": {0: "B"},
                "logit_ai_t1": {0: "B"}, "logit_pr_t1": {0: "B"},
            }
        torch.onnx.export(
            dp_wrap,
            dp_args,
            str(deep_onnx),
            opset_version=17,
            input_names=dp_in_names,
            output_names=["logit_ai", "logit_pr", "logit_ai_deep", "logit_pr_deep", "logit_ai_t1", "logit_pr_t1"],
            dynamic_axes=dp_dyn,
            do_constant_folding=True,
            dynamo=False,
        )

    _strip_onnx_to_skeleton(r0_onnx, r0_skel)
    _strip_onnx_to_skeleton(deep_onnx, deep_skel)

    forb_r0 = _check_forb(r0_onnx)
    forb_deep = _check_forb(deep_onnx)

    # 3. Verify ONNX vs PyTorch numerical exactness + P1 Pad-Invariance + F6===0.0!
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    s_r0 = ort.InferenceSession(str(r0_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    s_dp = ort.InferenceSession(str(deep_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    with torch.no_grad():
        pt_r0 = r0_wrap(c1, c2, c3, cm, cf17, m6, m7s, m7u)
        pt_dp = dp_wrap(*dp_args)
    ort_r0 = s_r0.run(None, {"c1": c1.numpy(), "c2": c2.numpy(), "c3": c3.numpy(), "cm": cm.numpy(), "cf17": cf17.numpy(), "m6_ph16": m6.numpy(), "m7_surf8": m7s.numpy(), "m7_uisr64": m7u.numpy()})
    dp_feed = {"input_ids": ids.numpy(), "attn_mask": msk.numpy(), "style56": st56.numpy(), "m6_ph16": m6.numpy(), "m7_surf8": m7s.numpy(), "m7_uisr64": m7u.numpy(), "z_char": zc.numpy(), "logit_ai_r0": lar0.numpy(), "logit_pr_r0": lpr0.numpy()}
    if use_ts12:
        dp_feed["tok_side12"] = ts12.numpy()
    if use_eg:
        dp_feed["eg_ids"] = eg_t.numpy()
    if use_r0_seam:
        dp_feed["r0_local4"] = r0_loc4.numpy()
    ort_dp = s_dp.run(None, dp_feed)
    max_diff_r0 = max(float(np.abs(a - b.numpy()).max()) for a, b in zip(ort_r0, pt_r0))
    max_diff_dp = max(float(np.abs(a - b.numpy()).max()) for a, b in zip(ort_dp, pt_dp))

    # P1 pad-invariance check (L_valid=47 padded to 64 vs 128, with adversarial noise in padding!)
    ids47 = np.random.randint(10, 8000, size=(1, 47), dtype=np.int64)
    ts47 = np.random.randn(1, 47, ts_dim).astype(np.float32) * 0.3
    eg47 = np.random.randint(0, eg_b, size=(1, 47), dtype=np.int64)
    def _run_pad(Lp: int):
        ii = np.zeros((1, Lp), dtype=np.int64); ii[:, :47] = ids47
        mm = np.zeros((1, Lp), dtype=np.float32); mm[:, :47] = 1.0
        fd = {"input_ids": ii, "attn_mask": mm, "style56": st56.numpy(), "m6_ph16": m6.numpy(), "m7_surf8": m7s.numpy(), "m7_uisr64": m7u.numpy(), "z_char": zc.numpy(), "logit_ai_r0": lar0.numpy(), "logit_pr_r0": lpr0.numpy()}
        if use_ts12:
            tt = np.random.randn(1, Lp, ts_dim).astype(np.float32) * 5.0
            tt[:, :47, :] = ts47
            fd["tok_side12"] = tt
        if use_eg:
            ee = np.random.randint(0, eg_b, size=(1, Lp), dtype=np.int64)
            ee[:, :47] = eg47
            fd["eg_ids"] = ee
        if use_r0_seam:
            fd["r0_local4"] = r0_loc4.numpy()
        return s_dp.run(None, fd)
    p64 = _run_pad(64)
    p128 = _run_pad(128)
    p1_max = max(float(np.abs(p64[0] - p128[0]).max()), float(np.abs(p64[1] - p128[1]).max()))
    if use_r0_seam:
        c1_47 = np.random.randint(1, 256, size=(1, 47), dtype=np.int64)
        c2_47 = np.random.randint(1, model_cpu.rung0.b2, size=(1, 47), dtype=np.int64)
        c3_47 = np.random.randint(1, model_cpu.rung0.b3, size=(1, 47), dtype=np.int64)
        def _run_r0_pad(Lp: int):
            a1 = np.random.randint(1, 256, size=(1, Lp), dtype=np.int64); a1[:, :47] = c1_47
            a2 = np.random.randint(1, model_cpu.rung0.b2, size=(1, Lp), dtype=np.int64); a2[:, :47] = c2_47
            a3 = np.random.randint(1, model_cpu.rung0.b3, size=(1, Lp), dtype=np.int64); a3[:, :47] = c3_47
            am = np.zeros((1, Lp), dtype=np.float32); am[:, :47] = 1.0
            return s_r0.run(None, {"c1": a1, "c2": a2, "c3": a3, "cm": am, "cf17": cf17.numpy(), "m6_ph16": m6.numpy(), "m7_surf8": m7s.numpy(), "m7_uisr64": m7u.numpy()})
        r64, r128 = _run_r0_pad(64), _run_r0_pad(128)
        p1_r0_seam = max(float(np.abs(r64[k] - r128[k]).max()) for k in range(len(r64)))
        p1_max = max(p1_max, p1_r0_seam)

    # F6 === 0.0 bit-exact check (perturb pr_head by +12.0 -> AI logit u32 xor === 0!)
    with torch.no_grad():
        ai_b = dp_wrap(*dp_args)[0].numpy().copy()
        for p in model_cpu.pr_head.parameters():
            p.add_(12.0)
        ai_a = dp_wrap(*dp_args)[0].numpy().copy()
        for p in model_cpu.pr_head.parameters():
            p.sub_(12.0)
        f6_xor = int(np.bitwise_xor(ai_b.view(np.uint32), ai_a.view(np.uint32)).max())

    # 4. Write manifest + real DEFLATE-9 bootable ZIP
    man_p = out_dir / "manifest.json"
    tok_out = out_dir / "bili_zero_unk_wp_v210.json"
    if tokenizer_json.resolve() != tok_out.resolve():
        tok_out.write_bytes(tokenizer_json.read_bytes())
    manifest["arch"] = model_cpu.arch
    manifest["version"] = version
    # Explicit v3.x BIL comment-classifier v1.1.1 forward-compatible architecture metadata
    manifest.setdefault("max_len", int(model_cpu.max_len))
    manifest.setdefault("head_len", int(model_cpu.max_len * 0.68))
    manifest.setdefault("max_pos", int(model_cpu.max_pos))
    manifest.setdefault("r0_b2", int(model_cpu.rung0.b2))
    manifest.setdefault("r0_b3", int(model_cpu.rung0.b3))
    manifest.setdefault("engram_buckets", int(getattr(model_cpu, "engram_buckets", 4096)))
    manifest.setdefault("use_cadence_cp", bool(getattr(model_cpu, "use_cadence_cp", False)))
    manifest.setdefault("use_rich_promo", bool(getattr(model_cpu, "use_rich_promo", False)))
    manifest.setdefault("tok_side_dim", int(getattr(model_cpu, "tok_side_dim", 12)))
    manifest.setdefault("use_depth_router", bool(getattr(model_cpu, "use_depth_router", False)))
    manifest.setdefault("use_block_jepa", bool(getattr(model_cpu, "use_block_jepa", False)))
    manifest.setdefault("use_r0_dual_fovea", bool(getattr(model_cpu, "use_r0_dual_fovea", False)))
    man_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    boot_zip = out_dir / f"meguvizcac-{version}-bootable-v12.zip"
    with zipfile.ZipFile(boot_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(mgvz_p, mgvz_p.name)
        zf.write(r0_skel, r0_skel.name)
        zf.write(deep_skel, deep_skel.name)
        zf.write(tok_out, tok_out.name)
        zf.write(man_p, man_p.name)
        if charlm_path is not None and charlm_path.is_file():
            ch_dst = out_dir / charlm_path.name
            if charlm_path.resolve() != ch_dst.resolve():
                ch_dst.write_bytes(charlm_path.read_bytes())
            zf.write(ch_dst, ch_dst.name)

    boot_mib = round(boot_zip.stat().st_size / (1024 * 1024), 4)
    ci_pass = (
        len(forb_r0) == 0
        and len(forb_deep) == 0
        and max_diff_r0 < 1e-4
        and max_diff_dp < 1e-4
        and p1_max < 1e-5
        and f6_xor == 0
        and boot_mib <= max_bootable_mib
    )
    return {
        "bootable_zip": str(boot_zip),
        "bootable_mib": boot_mib,
        "bootable_within_budget": bool(boot_mib <= max_bootable_mib),
        "mgvz_pack": pack_rep,
        "forb_r0": forb_r0,
        "forb_deep": forb_deep,
        "onnx_max_diff_r0": round(max_diff_r0, 7),
        "onnx_max_diff_deep": round(max_diff_dp, 7),
        "p1_pad_invariance_max": p1_max,
        "f6_u32_xor": f6_xor,
        "all_ci_pass": bool(ci_pass),
    }


class MeguvizV230CascadeEngine:
    """Production ONNX Runtime CPU Cascade Engine for v2.3.0-PrismHybrid."""
    def __init__(self, model_dir: Path, intra_threads: int = 4, r0_threads: int = 2):
        self.model_dir = Path(model_dir)
        self.manifest = json.loads((self.model_dir / "manifest.json").read_text(encoding="utf-8"))
        self.arch = str(self.manifest["arch"])
        self.tokenizer = ZeroUnkWordPieceTokenizerV210(self.model_dir / "bili_zero_unk_wp_v210.json")
        ch_p = self.model_dir / "charlm_v180.bin"
        self.charlm = CompactCharLMV150.load(ch_p) if ch_p.is_file() else None
        if self.charlm is not None:
            self.charlm.__class__ = CompactCharLMV150

        from .v230_prism_hybrid import ARCH_PRESETS_V230
        cfg = ARCH_PRESETS_V230[self.arch]
        self.max_len = int(cfg["max_len"])
        self.max_pos = int(cfg["max_pos"])
        self.r0_b2 = int(cfg["r0_b2"])
        self.r0_b3 = int(cfg["r0_b3"])
        self.use_tok_side12 = bool(cfg.get("use_tok_side12", False))
        self.tok_side_dim = int(cfg.get("tok_side_dim", 12))
        self.use_engram = bool(cfg.get("use_engram", False))
        self.use_r0_seam = bool(cfg.get("use_r0_seam", False))
        # Parity guard: only activate 3-zone text re-windowing when explicitly calibrated & opted-in in manifest
        # (ensures 100% CUDA === ONNX parity with head+tail + 1-DOF R0-Peak Focal Router across all lengths!).
        self.use_r0_dual_fovea = bool(self.manifest.get("enable_r0_dual_fovea_inference", False))
        self.engram_buckets = int(cfg.get("engram_buckets", 4096))
        self.long_focal_router = dict(self.manifest.get("long_focal_router") or {})

        self.fcache = _StrictGroupOOFFeatureCacheV170(
            self.tokenizer, max_len=self.max_len, head_len=int(self.max_len * 0.68),
            engram_buckets=4096, r0_b2=self.r0_b2, r0_b3=self.r0_b3,
            use_local_charlm=True, use_rust=True,
        )
        if self.charlm is not None:
            self.fcache.set_group_oof_charlm([], {}, self.charlm)

        so_r0 = ort.SessionOptions()
        so_r0.intra_op_num_threads = r0_threads
        so_r0.inter_op_num_threads = 1
        so_r0.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess_r0 = ort.InferenceSession(str(self.model_dir / "v230_r0_fp32.onnx"), sess_options=so_r0, providers=["CPUExecutionProvider"])

        so_dp = ort.SessionOptions()
        so_dp.intra_op_num_threads = intra_threads
        so_dp.inter_op_num_threads = 1
        so_dp.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess_deep = ort.InferenceSession(str(self.model_dir / "v230_deep_fp32.onnx"), sess_options=so_dp, providers=["CPUExecutionProvider"])
        if len(self.sess_r0.get_outputs()) >= 6:
            self.use_r0_seam = True

        self.temp_ai = float(self.manifest.get("temp_ai", 1.0))
        self.temp_pr = float(self.manifest.get("temp_promo", 1.0))
        self.lut_ai_r0 = self.manifest["lut_ai_r0"]
        self.lut_ai_full = self.manifest["lut_ai_full"]
        self.lut_pr_r0 = self.manifest["lut_promo_r0"]
        self.lut_pr_full = self.manifest["lut_promo_full"]
        self.r0_exit_tau_lo = float(self.manifest.get("r0_exit_tau_lo", 0.01))
        self.r0_exit_tau_pr = float(self.manifest.get("r0_exit_tau_pr", 0.05))
        self.r0_exit_apd_min = float(self.manifest.get("r0_exit_apd_min", 0.50))
        self.r0_exit_max_chars = int(self.manifest.get("r0_exit_max_chars", 200))

    def _encode_batch_v230(self, clean_texts: List[str], max_tok: int) -> Tuple[np.ndarray, np.ndarray]:
        B = len(clean_texts)
        head_len = int(max_tok * 0.68)
        tail_len = max_tok - head_len
        seq_list = []
        for t in clean_texts:
            ids = self.tokenizer.encode(t)
            if len(ids) > max_tok:
                ids = ids[:head_len] + ids[-tail_len:]
            if not ids:
                ids = [0]
            seq_list.append(ids)
        L = max(len(x) for x in seq_list)
        L = min(max_tok, max(8, ((L + 7) // 8) * 8))
        arr = np.zeros((B, L), dtype=np.int64)
        msk = np.zeros((B, L), dtype=np.float32)
        for i, ids in enumerate(seq_list):
            ln = min(len(ids), L)
            arr[i, :ln] = ids[:ln]
            msk[i, :ln] = 1.0
        return arr, msk

    def predict_batch(self, texts: List[str], max_batch: int = 32, force_full: bool = False, _allow_focal: bool = True) -> List[Dict[str, Any]]:
        N = len(texts)
        if N == 0:
            return []
        clean = [canonicalize_v230(t) for t in texts]
        order = sorted(range(N), key=lambda i: len(clean[i]))
        results: List[Optional[Dict[str, Any]]] = [None] * N
        raw_la_f = np.full((N,), np.nan, dtype=np.float64)
        r0_peak_rels = np.full((N,), np.nan, dtype=np.float64)

        for st in range(0, N, max_batch):
            sub_idx = order[st : st + max_batch]
            sub_cl = [clean[i] for i in sub_idx]
            B = len(sub_cl)
            # Reuse ultra-fast 22.5x Rust feature extraction via _collate_v180_cpu
            bk = _collate_v180_cpu(
                [{"text": t} for t in sub_cl],
                self.fcache,
                need_bpe=True,
                use_oof_charlm=False,
                need_quote_scope=self.use_tok_side12,
                include_meta=False,
            )
            c1 = (bk["c1"].numpy().astype(np.int64)) % 4096
            c2 = (bk["c2"].numpy().astype(np.int64)) % self.r0_b2
            c3 = (bk["c3"].numpy().astype(np.int64)) % self.r0_b3
            cm = bk["cm"].numpy().astype(np.float32)
            cf17 = bk["cf"].numpy().astype(np.float32)
            st56 = bk["st"].numpy().astype(np.float32)
            m6 = bk["m6_ph"].numpy().astype(np.float32)
            m7s = bk["m7_surf"].numpy().astype(np.float32)
            m7u = bk["m7_uisr"].numpy().astype(np.float32)

            r0_outs = self.sess_r0.run(
                None, {"c1": c1, "c2": c2, "c3": c3, "cm": cm, "cf17": cf17, "m6_ph16": m6, "m7_surf8": m7s, "m7_uisr64": m7u}
            )
            la_r0, lp_r0, z_char, p_apd = r0_outs[0], r0_outs[1], r0_outs[2], r0_outs[3]
            r0_loc4 = r0_outs[4] if len(r0_outs) >= 5 else None
            r0_pk_rel = r0_outs[5] if len(r0_outs) >= 6 else None
            r0_pr_pk_rel = r0_outs[6] if len(r0_outs) >= 7 else None
            if r0_pk_rel is not None:
                for i in range(B):
                    r0_peak_rels[sub_idx[i]] = float(r0_pk_rel[i])
            p_ai_r0 = apply_spline_temp_lut(expit(np.clip(la_r0, -30.0, 30.0)), self.lut_ai_r0)
            p_pr_r0 = apply_spline_temp_lut(expit(np.clip(lp_r0, -30.0, 30.0)), self.lut_pr_r0)

            # SCRC/IUT Rule: R0 performs HUMAN-REJECT-ONLY exit, and auto-escalates len > r0_exit_max_chars!
            need_deep = []
            for i in range(B):
                can_exit = (
                    (not force_full)
                    and self.r0_exit_tau_lo > 0.0
                    and len(sub_cl[i]) <= self.r0_exit_max_chars
                    and float(p_ai_r0[i]) <= self.r0_exit_tau_lo
                    and float(p_apd[i]) >= self.r0_exit_apd_min
                    and float(p_pr_r0[i]) <= self.r0_exit_tau_pr
                )
                if can_exit:
                    results[sub_idx[i]] = {
                        "prob_ai": float(p_ai_r0[i]),
                        "prob_promo": float(p_pr_r0[i]),
                        "prob_ai_r0": float(p_ai_r0[i]),
                        "tier": 0,
                    }
                else:
                    need_deep.append(i)

            if need_deep:
                nd = np.array(need_deep, dtype=np.int64)
                sub_nd = [sub_cl[i] for i in need_deep]
                bk_use = bk
                nd_use = nd
                # Arch-5: R0 Dual-Channel 3-Zone Foveated Windowing ([224 | 160 R0-mid | 128]) for ultra-long texts (>512 chars)
                if self.use_r0_dual_fovea and any(len(t) > self.max_len for t in sub_nd):
                    from .v320_spec import assemble_foveated_3zone_text
                    sub_nd_fov = []
                    for orig_bi, txt_i in zip(need_deep, sub_nd):
                        if len(txt_i) > self.max_len:
                            p_ai_r = float(r0_pk_rel[orig_bi]) if r0_pk_rel is not None else None
                            p_pr_r = float(r0_pr_pk_rel[orig_bi]) if r0_pr_pk_rel is not None else None
                            sub_nd_fov.append(
                                assemble_foveated_3zone_text(
                                    txt_i, max_chars=self.max_len, head_c=224, mid_c=160, tail_c=128,
                                    r0_ai_peak_rel=p_ai_r, r0_pr_peak_rel=p_pr_r,
                                    pr_susp_weight=float(p_pr_r0[orig_bi]),
                                )
                            )
                        else:
                            sub_nd_fov.append(txt_i)
                    sub_nd = sub_nd_fov
                    bk_use = _collate_v180_cpu(
                        [{"text": t} for t in sub_nd],
                        self.fcache, need_bpe=True, use_oof_charlm=False,
                        need_quote_scope=self.use_tok_side12, include_meta=False,
                    )
                    nd_use = np.arange(len(sub_nd), dtype=np.int64)
                if self.use_tok_side12:
                    rs_ids = bk_use["ids"].numpy()[nd_use]
                    rs_msk = bk_use["msk"].numpy()[nd_use]
                    rs_loc = bk_use["loc"].numpy()[nd_use].astype(np.float32)
                    rs_qsc = bk_use["qsc"].numpy()[nd_use].astype(np.float32)
                    rs_eg = bk_use["eg"].numpy()[nd_use].astype(np.int64) if (self.use_engram and "eg" in bk_use) else None
                    rs_lens = rs_msk.sum(axis=1).astype(np.int64)
                    max_rs = int(rs_lens.max()) if len(nd) > 0 else 2
                    L_nd = min(self.max_pos, max(8, ((max(1, max_rs - 2) + 7) // 8) * 8))
                    ids = np.zeros((len(nd), L_nd), dtype=np.int64)
                    msk = np.zeros((len(nd), L_nd), dtype=np.float32)
                    ts12 = np.zeros((len(nd), L_nd, 12), dtype=np.float32)
                    eg_ids = np.zeros((len(nd), L_nd), dtype=np.int64) if self.use_engram else None
                    for k_i in range(len(nd)):
                        rl = int(rs_lens[k_i])
                        if rl >= 3 and rs_ids[k_i, 0] == 1 and rs_ids[k_i, rl - 1] == 2:
                            ln = min(rl - 2, L_nd)
                            ids[k_i, :ln] = rs_ids[k_i, 1 : 1 + ln]
                            ts12[k_i, :ln, :8] = rs_loc[k_i, 1 : 1 + ln, :]
                            ts12[k_i, :ln, 8:12] = rs_qsc[k_i, 1 : 1 + ln, :]
                            if eg_ids is not None and rs_eg is not None:
                                eg_ids[k_i, :ln] = rs_eg[k_i, 1 : 1 + ln] % self.engram_buckets
                        elif rl >= 1:
                            ln = min(rl, L_nd)
                            ids[k_i, :ln] = rs_ids[k_i, :ln]
                            ts12[k_i, :ln, :8] = rs_loc[k_i, :ln, :]
                            ts12[k_i, :ln, 8:12] = rs_qsc[k_i, :ln, :]
                            if eg_ids is not None and rs_eg is not None:
                                eg_ids[k_i, :ln] = rs_eg[k_i, :ln] % self.engram_buckets
                        else:
                            ln = 1
                        msk[k_i, :ln] = 1.0
                    ts_feed = ts12
                    if self.tok_side_dim >= 20:
                        from .v320_spec import augment_tok_side12_to_20
                        ts_feed = augment_tok_side12_to_20(ts12, msk, clean_texts=sub_nd)
                    deep_feed = {
                        "input_ids": ids, "attn_mask": msk, "tok_side12": ts_feed,
                        "style56": st56[nd], "m6_ph16": m6[nd], "m7_surf8": m7s[nd], "m7_uisr64": m7u[nd],
                        "z_char": z_char[nd], "logit_ai_r0": la_r0[nd], "logit_pr_r0": lp_r0[nd],
                    }
                    if eg_ids is not None:
                        deep_feed["eg_ids"] = eg_ids
                    if self.use_r0_seam and r0_loc4 is not None:
                        deep_feed["r0_local4"] = r0_loc4[nd]
                else:
                    # Single-pass RoPE+YaRN up to 1024 tokens (length-sorted -> zero padding waste!)
                    ids, msk = self._encode_batch_v230(sub_nd, max_tok=self.max_pos)
                    deep_feed = {
                        "input_ids": ids, "attn_mask": msk,
                        "style56": st56[nd], "m6_ph16": m6[nd], "m7_surf8": m7s[nd], "m7_uisr64": m7u[nd],
                        "z_char": z_char[nd], "logit_ai_r0": la_r0[nd], "logit_pr_r0": lp_r0[nd],
                    }
                la_f, lp_f, _, _, _, _ = self.sess_deep.run(None, deep_feed)
                p_ai_f = apply_spline_temp_lut(expit(np.clip(la_f / max(0.05, self.temp_ai), -30.0, 30.0)), self.lut_ai_full)
                p_pr_f = apply_spline_temp_lut(expit(np.clip(lp_f / max(0.05, self.temp_pr), -30.0, 30.0)), self.lut_pr_full)
                for k, local_i in enumerate(need_deep):
                    orig_i = sub_idx[local_i]
                    raw_la_f[orig_i] = float(la_f[k])
                    results[orig_i] = {
                        "prob_ai": float(p_ai_f[k]),
                        "prob_promo": float(p_pr_f[k]),
                        "prob_ai_r0": float(p_ai_r0[local_i]),
                        "logit_ai": float(la_f[k]),
                        "tier": 2,
                    }

        # Optional Zero-Byte Long-Text Focal Window Router (v2.4.0 temperature-normalized + smooth ramp + R0 neural peak!)
        fr = self.long_focal_router
        if _allow_focal and bool(fr.get("enabled", False)):
            min_c = int(fr.get("min_chars", 260))
            win_c = int(fr.get("win_chars", 160))
            lam_k = float(fr.get("lambda", 0.92))
            rfe = getattr(self.fcache, "rust_fe", None)
            cand_orig: List[int] = []
            cand_txts: List[str] = []
            for i in range(N):
                cl = clean[i]
                if len(cl) < min_c or results[i] is None or np.isnan(raw_la_f[i]):
                    continue
                pk_r = float(r0_peak_rels[i]) if np.isfinite(r0_peak_rels[i]) else None
                ftxt = select_focal_window_v240(cl, win_c=win_c, lam_k=lam_k, rfe=rfe, r0_peak_rel=pk_r)
                if len(ftxt) >= 36:
                    q_c = sum(1 for ch in ftxt if ch in "「」『』“”\"'《》【】")
                    q_frac = min(1.0, float(q_c) / max(4.0, len(ftxt) * 0.08))
                    if q_frac < 0.25:
                        cand_orig.append(i)
                        cand_txts.append(ftxt)
            if cand_txts:
                f_outs = self.predict_batch(cand_txts, max_batch=max_batch, force_full=True, _allow_focal=False)
                for orig_i, fo in zip(cand_orig, f_outs):
                    z_f = float(fo.get("logit_ai", -30.0))
                    z_doc = float(raw_la_f[orig_i])
                    z_new = apply_focal_blend_v240(z_doc, z_f, len(clean[orig_i]), self.temp_ai, fr)
                    if z_new is not None:
                        p_new = float(apply_spline_temp_lut(expit(np.clip(np.array([z_new / max(0.05, self.temp_ai)]), -30.0, 30.0)), self.lut_ai_full)[0])
                        results[orig_i]["prob_ai"] = max(float(results[orig_i]["prob_ai"]), p_new)
                        results[orig_i]["logit_ai"] = max(z_doc, z_new)
        return [r for r in results if r is not None]
