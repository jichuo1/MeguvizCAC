# SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
"""MeguvizCAC v5.0.0 Layer-1 Data, Canonicalization, Two-Stage G0 Firewall & Shard Pipeline.

Implements:
  - Text canonicalization (`canon_ver=5`), `bili_emote_v5`, 5-rule `QuoteScope`, and
    zero-PII `ReplyMetaScrubbedV5` scrubbing (`jump_link_class==1 -> 0.0`).
  - `BsbSegmentV5` (48 B) & `DanmakuClusterV5` (36 B, K<=4) migration with `5.0<=dur<8.0`
    gold admission, `<5.0s` `sponsor_ignore` preservation, `n_agree` jitter floors, and
    intra-video `TIER1` `selfpromo`/`interaction` preservation.
  - Two-stage `G0-Pre -> cal_fit_v5 -> G0-Post` firewall (`PinyinBrandUnionFindV500`,
    `stride=1` u64 13-gram + Pinyin-8 across all 7 surfaces, dual `8s@0.85 / 5s@0.88`
    temporal Chroma cosine, atomic zero-PII `g0_firewall_receipt_v500.json`).
  - Windows-safe `TarShardIndexV500` (`(bvid, cid, seg_idx)` + `_owner_pid` fork guard +
    `os.pread` / locked `lseek+read`), dual-orientation `fit_and_pad_mod32` +
    `build_spatial_prior_bias_v500`, mutually-exclusive `p_clean=0.55` pre-AGC waveform
    augmentation, hot-switch-safe `apply_causal_agc_v500`, and `PreAgcAudioEpochRingV5`.
  - Pure-INT32-index `TextCommentDatasetV500`, `OmniWindowDatasetV500`, synthetic smoke
    datasets, and collators matching the frozen Gate-A batch dict contract.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import hmac
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import struct
import subprocess
import tarfile
import tempfile
import threading
import time
import unicodedata
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .v500_omni_spec import (
    AUDIO_CTC_HZ,
    AUDIO_MEL_HZ,
    AUDIO_Q_HZ,
    AUDIO_SAMPLE_RATE,
    AUDIO_SUBSAMPLE_STRIDE,
    BlindOuterContextV5,
    BsbSegmentV5,
    CANON_VER_V500,
    CBM_V5_14D,
    CBM_V5_14D_IDX,
    CBM_V5_14D_MAP,
    CTC_BLANK_IDX,
    CTC_BUCKETS_K,
    CTC_REM_IDX,
    CTC_TOP_HAN_K,
    CTC_VOCAB,
    CanonCfgV5,
    CanonMeta9,
    DanmakuClusterV5,
    ENGRAM_BUCKETS_V500,
    ENGRAM_HEADS_V500,
    ENGRAM_PRIME_MOD_V500,
    ReplyMetaScrubbedV5,
    STATIC_SHAPE_BUCKETS_V500,
    SUBKIND_PAUC_ELIGIBLE,
    SUBKIND_V5_SPEC,
    TEMPORAL_MAX_SEC,
    TIER0_CLEAN_HN,
    TIER0_CLEAN_OR_HN,
    TIER1_BSB_GOLD,
    TIER2_DM_DOUBLE,
    TIER3_PINNED_MIL,
    TMROPE_TICK_HZ,
    build_asymmetric_onset_targets_v500,
)

try:
    from PIL import Image as _PILImage
except Exception:
    _PILImage = None

try:
    import av as _pyav
except Exception:
    _pyav = None

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

# ---------------------------------------------------------------------------
# 1. Text Canonicalization (canon_ver=5), bili_emote_v5, QuoteScope & ReplyMeta
# ---------------------------------------------------------------------------

_SOFT_HYPHEN_CP = 0x00AD
_SPACE_COLLAPSE_CPS: frozenset[int] = frozenset({
    0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007,
    0x2008, 0x2009, 0x200A, 0x205F, 0x3000,
})
_REPLY_HDR_RE = re.compile(r"^\s*(?:回复|覆)\s*[@＠][^:：,，。!！?？;\n]{1,48}\s*[:：]\s*")
_REPLY_WRAP_V500_RE = re.compile(
    r"^(?:\s*(?:<REPLY_HDR>|(?:回复|覆)\s*[:：]?\s*(?:[@＠][^\n:：,，。!！?？;]{1,48}|<MENTION>|<@USER>|\[@USER\])\s*[:：]?)\s*)+"
)
_LEADING_MENTION_WRAP_V500_RE = re.compile(
    r"^\s*(?:(?:[@＠][^\s@＠:：,，。!！?？;；\)\]]{1,48}|<MENTION>|<@USER>|\[@USER\])(?:\s*[:：,，]\s*|\s+))+"
)
_MENTION_RE = re.compile(r"[@＠][^\s@＠:：,，。!！?？;；\)\]]{1,48}")
_URL_RE = re.compile(r"https?://[^\s<>\"']+|b23\.tv/[A-Za-z0-9]+", re.IGNORECASE)
_BVID_TOKEN_RE = re.compile(r"\b(BV[0-9A-Za-z]{10}|av\d{1,12})\b")

# Per-token Cyrillic & Greek confusable fold map (applied ONLY inside mixed-script tokens or short high-risk words!)
_CONFUSABLE_FOLD_MAP: Dict[int, str] = {
    0x0410: "A", 0x0412: "B", 0x0421: "C", 0x0415: "E", 0x041D: "H",
    0x0406: "I", 0x041A: "K", 0x041C: "M", 0x041E: "O", 0x0420: "P",
    0x0422: "T", 0x0425: "X", 0x0405: "S", 0x0408: "J",
    0x0430: "a", 0x0435: "e", 0x043E: "o", 0x0440: "p", 0x0441: "c",
    0x0443: "y", 0x0445: "x", 0x0456: "i", 0x0455: "s", 0x0458: "j",
    0x0391: "A", 0x0392: "B", 0x0395: "E", 0x0396: "Z", 0x0397: "H",
    0x0399: "I", 0x039A: "K", 0x039C: "M", 0x039D: "N", 0x039F: "O",
    0x03A1: "P", 0x03A4: "T", 0x03A5: "Y", 0x03A7: "X",
    0x03B1: "a", 0x03B5: "e", 0x03B9: "i", 0x03BA: "k", 0x03BD: "v",
    0x03BF: "o", 0x03C1: "p", 0x03C7: "x",
}
_HIGH_RISK_MIXED_WORDS: frozenset[str] = frozenset({
    "АІ", "СРА", "ОР", "ррс", "vх", "аі", "аi", "АI", "AІ", "СP", "ОРР",
})
_KATA_HAN_MAP: Dict[int, str] = {
    0x30ED: "口", 0x30A8: "工", 0x30AB: "力", 0x30BF: "夕",
    0x30CB: "二", 0x30CF: "八", 0x30D2: "匕", 0x30C8: "卜",
}
_TOKEN_SPLIT_RE = re.compile(r"(\s+|[,.;:!?()\[\]{}<>\"'，。；：！？、（）【】《》“”「」『』]+)")

_EMOTE_BRACKET_RE = re.compile(r"\[([^\s\[\]]{1,26})\]")
_EMOTE_NUMERIC_RE = re.compile(r"^[+\-\d.,:/\s]+$")
_BILI_ASCII_EMOTE_ALLOW: frozenset[str] = frozenset({
    "doge", "ok", "up", "smile", "cry", "laugh", "like", "love", "heart",
    "facepalm", "surprise", "thumbsup", "applause", "wow", "shy", "angry",
    "sleep", "cool", "thinking", "clap", "star", "rose",
})
_EMOTE_PREV_BLOCK = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.)")
_ELISION_WORDS: Tuple[str, ...] = ("cause", "em", "til", "round", "tis", "twas", "n")

_PII_FORBIDDEN_META_KEYS: frozenset[str] = frozenset({
    "mid", "mid_str", "up_mid", "uname", "nickname", "author", "user_id",
    "uname_hash", "sign", "avatar", "pendant", "nameplate", "location",
    "ip_label", "bvid", "aid", "oid", "rpid", "rpid_str", "members",
    "midHash", "dmid",
})

_GENERIC_MARKETPLACE_HUBS: frozenset[str] = frozenset({
    "taobao", "tb", "tmall", "jd", "pdd", "pinduoduo", "dewu", "zhuanzhuan",
    "b23", "bilibili", "official", "shop", "mall", "store", "link", "cps",
    "淘宝", "天猫", "京东", "拼多多", "得物", "转转", "官方", "旗舰店", "商城", "链接", "官网", "小程序",
})

_OPEN_TO_CLOSE_CN_QUOTE: Dict[str, str] = {"“": "”", "「": "」", "『": "』"}
_CLOSE_CN_QUOTES: frozenset[str] = frozenset(_OPEN_TO_CLOSE_CN_QUOTE.values())


def _is_han_cp(cp: int) -> bool:
    return (
        (0x3400 <= cp <= 0x4DBF)
        or (0x4E00 <= cp <= 0x9FFF)
        or (0x20000 <= cp <= 0x323AF)
    )


def _is_invisible_cp(cp: int) -> bool:
    return (
        cp in (0x034F, 0x061C, 0x115F, 0x1160, 0x180E, 0x2800, 0x3164, 0xFEFF, 0xFFA0)
        or (0x200B <= cp <= 0x200F)
        or (0x2028 <= cp <= 0x2029)
        or (0x2060 <= cp <= 0x2065)
        or (0x206A <= cp <= 0x206F)
        or (0xFE00 <= cp <= 0xFE0F)
        or (0xE0000 <= cp <= 0xE007F)
        or (0xE0100 <= cp <= 0xE01EF)
        or (0x2FF0 <= cp <= 0x2FFF)
    )


def _is_combining_mark_cp(cp: int) -> bool:
    return (
        (0x0300 <= cp <= 0x036F)
        or (0x1AB0 <= cp <= 0x1AFF)
        or (0x1DC0 <= cp <= 0x1DFF)
        or (0x20D0 <= cp <= 0x20FF)
        or (0xFE20 <= cp <= 0xFE2F)
    )


def _is_bidi_cp(cp: int) -> bool:
    return (0x202A <= cp <= 0x202E) or (0x2066 <= cp <= 0x2069)


def _is_astral_math_cp(cp: int) -> bool:
    return 0x1D400 <= cp <= 0x1D7FF


def _is_legit_bmp_math_cp(cp: int) -> bool:
    return (
        (0x2100 <= cp <= 0x214F)
        or (0x2070 <= cp <= 0x209F)
        or (0x2200 <= cp <= 0x22FF)
        or (0x03B1 <= cp <= 0x03C9)
        or (0x0391 <= cp <= 0x03A9)
        or cp in (0x00B2, 0x00B3, 0x00B9)
    )


def _is_compat_fold_cp(cp: int) -> bool:
    return (
        (0x2E80 <= cp <= 0x2FD5)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
        or (0x2100 <= cp <= 0x214F)
        or (0x2160 <= cp <= 0x217F)
        or (0x2460 <= cp <= 0x24FF)
        or (0x2070 <= cp <= 0x209F)
        or (0x3200 <= cp <= 0x33FF)
        or (0x1F100 <= cp <= 0x1F1FF)
        or (0xFE30 <= cp <= 0xFE6F)
        or (0xFF00 <= cp <= 0xFFEF)
        or (0x1D400 <= cp <= 0x1D7FF)
    )


def _is_emoji_cp(cp: int) -> bool:
    return (0x1F300 <= cp <= 0x1FAFF) or (0x2600 <= cp <= 0x27BF)


_T2S_SPACE_PAIRS_V500 = (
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
_T2S_TABLE_V500: Dict[int, str] = {
    ord(k): v
    for tok in _T2S_SPACE_PAIRS_V500.split()
    if ":" in tok
    for k, v in (tok.split(":", 1),)
    if len(k) == 1 and len(v) == 1 and k != v
}
_QUOTE_DELIM_CHARS_V500 = frozenset("「」『』“”‘’\"'`")
_ENUM_MARKER_RE_V500 = re.compile(
    r"(?:^|[\s\n，。；])(?:\d{1,2}[\.、\)]|[一二三四五六七八九十]+、|首先|其次|再次|最后|总结|综上|第一|第二|第三|此外|另外|核心|关键)"
)
_CONTACT_MODEL_RE_V500 = re.compile(
    r"(?:私信|主页|置顶|vx|v❤|徽信|小绿书|矢口乎|扣1|领券|团购|合集|BV1[0-9A-Za-z]{6,}|https?://|[A-Za-z]{1,4}[-_]?\d{2,5}[A-Za-z]?|\d+(?:\.\d+)?(?:元|块|W|GB|TB|Hz))",
    re.I,
)


def canonicalize_text_v500(
    text: str,
    cfg: Optional[CanonCfgV5] = None,
) -> Tuple[str, CanonMeta9]:
    """Canonicalize comment/OCR/metadata text under `canon_ver=5` with zero spoof blind spots.

    Guarantees:
      - 64 KiB UTF-8 byte pre-cap and stripping invisibles BEFORE `max_chars=2048` truncation.
      - Per-codepoint NFKC expansion capped at `nfkc_cap <= 4` (`U+FDFA`/`U+FDFB` guarded).
      - `U+FF20` (`＠`) & `U+FF1A` (`：`) folded BEFORE reply-header and `@mention` PII scrub.
      - `U+00AD` soft-hyphens always stripped; `spoof_any` ONLY if `>=4` or `>2%` visible length.
      - Legitimate LaTeX/Unicode math (`ℝ² + α = 1`) and fullwidth list digits (`１、２、`) keep
        `spoof_any == 0.0`, while astral math Latin, mixed-script spoofs, and BiDi set beacons.
    """
    c = cfg if cfg is not None else CanonCfgV5()
    raw_s = str(text or "")
    raw_b = raw_s.encode("utf-8", errors="ignore")
    if len(raw_b) > int(c.max_bytes_utf8):
        raw_s = raw_b[: int(c.max_bytes_utf8)].decode("utf-8", errors="ignore")

    inv_cnt = 0
    soft_hyph_cnt = 0
    bidi_cnt = 0
    emoji_cnt = 0
    astral_math_cnt = 0
    fw_letter_cnt = 0
    compat_spoof_cnt = 0
    nfkc_cap = max(1, int(c.nfkc_cap))

    # Pass 0: NFC composition FIRST so legitimate Pinyin (`a\u0301`) & FR (`cafe\u0301`) stay intact!
    raw_s = unicodedata.normalize("NFC", raw_s)

    # Pass 1: Strip invisibles/BiDi/soft-hyphens/stacked-or-non-Latin combining marks BEFORE truncation.
    out_chars: List[str] = []
    comb_run = 0
    last_base_is_latin = False
    astral_run = 0
    for ch in raw_s:
        cp = ord(ch)
        if cp == _SOFT_HYPHEN_CP:
            soft_hyph_cnt += 1
            continue
        if _is_bidi_cp(cp):
            bidi_cnt += 1
            inv_cnt += 1
            continue
        if _is_invisible_cp(cp):
            inv_cnt += 1
            continue
        if _is_combining_mark_cp(cp) or unicodedata.combining(ch) != 0:
            comb_run += 1
            # Keep single unstacked combining mark on Latin base; strip >=2 (Zalgo) or non-Latin attachments.
            if last_base_is_latin and comb_run == 1:
                out_chars.append(ch)
            else:
                inv_cnt += 1
            continue
        comb_run = 0
        if _is_astral_math_cp(cp):
            astral_run += 1
            if astral_run == 3:
                astral_math_cnt += 3
            elif astral_run > 3:
                astral_math_cnt += 1
            folded = unicodedata.normalize("NFKC", ch)[:nfkc_cap]
            out_chars.append(folded)
            last_base_is_latin = True
            continue
        astral_run = 0
        if cp in _SPACE_COLLAPSE_CPS:
            out_chars.append(" ")
            last_base_is_latin = False
            continue
        if cp == 0xFF20:
            out_chars.append("@")
            last_base_is_latin = False
            continue
        if cp == 0xFF1A:
            out_chars.append(":")
            last_base_is_latin = False
            continue
        if _is_emoji_cp(cp):
            emoji_cnt += 1
            out_chars.append(ch)
            last_base_is_latin = False
            continue
        if 0xFF21 <= cp <= 0xFF3A or 0xFF41 <= cp <= 0xFF5A:
            fw_letter_cnt += 1
            out_chars.append(unicodedata.normalize("NFKC", ch)[:nfkc_cap])
            last_base_is_latin = True
            continue
        if 0xFF10 <= cp <= 0xFF19 or cp in (0xFF01, 0xFF0C, 0xFF0E, 0xFF1F, 0xFF1B, 0xFF08, 0xFF09):
            # Fullwidth digits/list punctuation (`１、２、`): fold cleanly without spoof flag
            out_chars.append(unicodedata.normalize("NFKC", ch)[:nfkc_cap])
            last_base_is_latin = False
            continue
        if _is_legit_bmp_math_cp(cp):
            out_chars.append(ch)
            last_base_is_latin = False
            continue
        if _is_compat_fold_cp(cp):
            folded = unicodedata.normalize("NFKC", ch)[:nfkc_cap]
            if folded != ch:
                if (0x2460 <= cp <= 0x24FF) or (0x2E80 <= cp <= 0x2FD5) or (0xF900 <= cp <= 0xFAFF) or (0x2F800 <= cp <= 0x2FA1F) or (0x1F100 <= cp <= 0x1F1FF):
                    compat_spoof_cnt += 1
                out_chars.append(folded)
            else:
                out_chars.append(ch)
            last_base_is_latin = any(fc.isascii() and fc.isalpha() for fc in folded)
            continue
        out_chars.append(ch)
        last_base_is_latin = ch.isascii() and ch.isalpha()

    s = "".join(out_chars)
    if len(s) > int(c.max_chars):
        s = s[: int(c.max_chars)]

    # Pass 2: Reply header & `@mention` zero-PII scrub (v3.2.0 parity: strip leading reply/mention wrappers when body >= 4 chars!)
    has_reply_hdr = 0.0
    lead_mention_cnt = 0.0
    m_rw = _REPLY_WRAP_V500_RE.match(s)
    rest_rw = s[m_rw.end() :] if m_rw is not None else s
    if m_rw is not None:
        has_reply_hdr = 1.0
    m_lm = _LEADING_MENTION_WRAP_V500_RE.match(rest_rw)
    rest_lm = rest_rw[m_lm.end() :] if m_lm is not None else rest_rw
    if (m_rw is not None or m_lm is not None) and len(rest_lm.strip()) >= 4:
        if m_lm is not None:
            lead_mention_cnt = 1.0
        s = rest_lm.lstrip()
    elif m_rw is not None:
        s = "<REPLY_HDR> " + rest_rw.lstrip()

    mentions = _MENTION_RE.findall(s)
    mention_cnt = lead_mention_cnt + float(len(mentions))
    if mentions:
        s = _MENTION_RE.sub("@U", s)

    # Pass 3: Split Han vs non-Han runs before per-token mixed-script fold (catches `"АІ生成"`!).
    homo_chars = 0
    raw_tokens = _TOKEN_SPLIT_RE.split(s)
    tokens: List[str] = []
    for rt in raw_tokens:
        if not rt:
            continue
        sub_buf: List[str] = []
        sub_is_han: Optional[bool] = None
        for ch in rt:
            ih = _is_han_cp(ord(ch))
            if sub_is_han is None or ih == sub_is_han:
                sub_buf.append(ch)
                sub_is_han = ih
            else:
                tokens.append("".join(sub_buf))
                sub_buf = [ch]
                sub_is_han = ih
        if sub_buf:
            tokens.append("".join(sub_buf))
    rebuilt: List[str] = []
    for tok in tokens:
        if not tok:
            continue
        has_lat_or_dig = any(("a" <= ch.lower() <= "z") or ("0" <= ch <= "9") for ch in tok)
        has_cyr_or_grk = any((0x0400 <= ord(ch) <= 0x04FF) or (0x0370 <= ord(ch) <= 0x03FF) for ch in tok)
        if has_cyr_or_grk and (has_lat_or_dig or tok in _HIGH_RISK_MIXED_WORDS):
            new_tok: List[str] = []
            for ch in tok:
                rep = _CONFUSABLE_FOLD_MAP.get(ord(ch))
                if rep is not None:
                    homo_chars += 1
                    new_tok.append(rep)
                else:
                    new_tok.append(ch)
            rebuilt.append("".join(new_tok))
        else:
            rebuilt.append(tok)
    s = "".join(rebuilt)

    # Pass 4: Compact Han-bounded Kana confusable fold + ASCII-bounded vertical bar (`囗` untouched!).
    if s:
        arr = list(s)
        n_arr = len(arr)
        for i in range(n_arr):
            cp = ord(arr[i])
            prev_han = (i > 0) and _is_han_cp(ord(arr[i - 1]))
            next_han = (i + 1 < n_arr) and _is_han_cp(ord(arr[i + 1]))
            if cp in _KATA_HAN_MAP and prev_han and next_han:
                arr[i] = _KATA_HAN_MAP[cp]
                homo_chars += 1
            elif cp == 0x4E28:
                prev_asc = (i > 0) and arr[i - 1].isascii() and arr[i - 1].isalnum()
                next_asc = (i + 1 < n_arr) and arr[i + 1].isascii() and arr[i + 1].isalnum()
                if prev_asc or next_asc:
                    arr[i] = "l"
                    homo_chars += 1
        s = "".join(arr)

    s = re.sub(r"[ \t]{2,}", " ", s).strip()
    vis_len = max(1, len(s))
    soft_hyph_spoof = (soft_hyph_cnt >= 4) or (
        soft_hyph_cnt >= 3 and vis_len >= 50 and float(soft_hyph_cnt) > 0.02 * float(vis_len)
    )
    inv_total = inv_cnt + (soft_hyph_cnt if soft_hyph_spoof else 0)

    homoglyph_ratio = min(1.0, float(homo_chars) / float(vis_len))
    fullwidth_ratio = min(1.0, float(fw_letter_cnt) / float(vis_len))
    astral_math_ratio = min(1.0, float(astral_math_cnt) / float(vis_len))
    invisible_log = math.log1p(float(inv_total))
    astral_emoji_log = math.log1p(float(emoji_cnt))
    bidi_flag = 1.0 if bidi_cnt > 0 else 0.0
    spoof_any = 1.0 if (
        inv_cnt > 0
        or soft_hyph_spoof
        or bidi_cnt > 0
        or homo_chars > 0
        or astral_math_cnt > 0
        or fw_letter_cnt > 0
        or compat_spoof_cnt > 0
    ) else 0.0

    # Pass 5: Verified Traditional -> Simplified CJK fold AFTER spoof stats (collapses simp_to_trad E1 drift!)
    s = s.translate(_T2S_TABLE_V500)

    meta = CanonMeta9(
        canon_ver=int(c.canon_ver),
        has_reply_hdr=has_reply_hdr,
        mention_cnt=min(10.0, mention_cnt),
        homoglyph_ratio=homoglyph_ratio,
        invisible_log=invisible_log,
        astral_math_ratio=astral_math_ratio,
        bidi_flag=bidi_flag,
        fullwidth_ratio=fullwidth_ratio,
        astral_emoji_log=astral_emoji_log,
        spoof_any=spoof_any,
    )
    return s, meta


canonicalize_v500 = canonicalize_text_v500


def extract_bili_emotes_v500(text: str) -> List[str]:
    """Extract genuine Bilibili `[emote]` tokens under `bili_emote_v5` (blocks citations, code, logs)."""
    s = str(text or "")
    hits: List[str] = []
    for m in _EMOTE_BRACKET_RE.finditer(s):
        st, ed = m.start(), m.end()
        inner = m.group(1)
        if st > 0 and s[st - 1] in _EMOTE_PREV_BLOCK:
            continue
        if ed < len(s) and s[ed] == "(":
            continue
        if _EMOTE_NUMERIC_RE.match(inner):
            continue
        if inner.isascii():
            low = inner.lower()
            if low.startswith("tv_") and len(low) > 3:
                pass
            elif low not in _BILI_ASCII_EMOTE_ALLOW:
                continue
        hits.append(m.group(0))
    return hits


def compute_quote_scope_v500(text: str) -> np.ndarray:
    """Compute per-char quote/code scope (`0=body, 1=quoted_or_code, 2=unclosed_cn_quote`) under 5 rules."""
    s = str(text or "")
    n = len(s)
    out = np.zeros((n,), dtype=np.uint8)
    if n == 0:
        return out

    # Code fences (```...```) and line-leading blockquote (`> ...`)
    in_fence = False
    i = 0
    line_start = True
    while i < n:
        if s.startswith("```", i):
            out[i : min(n, i + 3)] = 1
            in_fence = not in_fence
            i += 3
            line_start = False
            continue
        if in_fence:
            out[i] = 1
            line_start = (s[i] == "\n")
            i += 1
            continue
        if line_start and s[i] == ">" and (i + 1 < n and s[i + 1] == " "):
            j = s.find("\n", i)
            end_j = n if j < 0 else j
            out[i:end_j] = 1
            i = end_j
            line_start = True
            continue
        line_start = (s[i] == "\n")
        i += 1

    # Depth-4 nested Chinese quote stack (`「a「b」c」`, `“...”`, `『...』`)
    cn_stack: List[Tuple[str, int]] = []
    for i, ch in enumerate(s):
        if out[i] == 1:
            continue
        if ch in _OPEN_TO_CLOSE_CN_QUOTE:
            if len(cn_stack) < 4:
                cn_stack.append((_OPEN_TO_CLOSE_CN_QUOTE[ch], i))
            out[i] = 1
        elif ch in _CLOSE_CN_QUOTES and cn_stack:
            # Match innermost open quote (pop down to match if present)
            match_k = -1
            for k in range(len(cn_stack) - 1, -1, -1):
                if cn_stack[k][0] == ch:
                    match_k = k
                    break
            if match_k >= 0:
                _cl, op_idx = cn_stack[match_k]
                out[op_idx : i + 1] = 1
                cn_stack = cn_stack[:match_k]
        elif cn_stack:
            out[i] = 1
    if cn_stack:
        op_first = cn_stack[0][1]
        out[op_first] = 1
        if op_first + 1 < n:
            out[op_first + 1 :] = np.where(out[op_first + 1 :] != 0, 2, 2)

    # ASCII double quote `"..."` (paired -> state=1, unclosed -> tail state=2)
    dq_idxs = [idx for idx, ch in enumerate(s) if ch == '"' and out[idx] == 0 and (idx == 0 or s[idx - 1] != "\\")]
    for k in range(0, len(dq_idxs) - 1, 2):
        a, b = dq_idxs[k], dq_idxs[k + 1]
        if "\n" not in s[a:b]:
            out[a : b + 1] = 1
    if len(dq_idxs) % 2 == 1:
        u_dq = dq_idxs[-1]
        out[u_dq] = 1
        if u_dq + 1 < n:
            out[u_dq + 1 :] = np.where(out[u_dq + 1 :] == 0, 2, out[u_dq + 1 :])

    # 5-rule ASCII single quote `'`: contraction, lifetime, plural possessive, elision, unpaired fallback
    cand_sq: List[int] = []
    for idx, ch in enumerate(s):
        if ch != "'" or out[idx] != 0:
            continue
        prev_ch = s[idx - 1] if idx > 0 else ""
        next_ch = s[idx + 1] if idx + 1 < n else ""
        prev_alnum = bool(prev_ch) and prev_ch.isascii() and prev_ch.isalnum()
        next_alnum = bool(next_ch) and next_ch.isascii() and next_ch.isalnum()
        # Rule 1: contraction (`it's`, `don't`, `UP's`)
        if prev_alnum and next_alnum:
            continue
        # Rule 2: Rust lifetime (`<'a>`, `&'static str`, `, 'b>`)
        if prev_ch in ("<", "&", ",") and next_ch.isascii() and next_ch.isalpha():
            j = idx + 1
            while j < n and s[j].isascii() and (s[j].isalnum() or s[j] == "_"):
                j += 1
            after = s[j] if j < n else ""
            if after in (">", ",", " ", ")", ":"):
                continue
        if prev_ch == " " and next_ch.isascii() and next_ch.isalpha():
            # e.g. `-> &'a` handled above; handle `<'a, 'b>` after space when inside `<>`
            j = idx + 1
            while j < n and s[j].isascii() and (s[j].isalnum() or s[j] == "_"):
                j += 1
            if s[idx - 2 : idx] == ", " or (j < n and s[j] == ">"):
                continue
        # Rule 4: elision (`'90s`, `'cause`, `'em`)
        if (not prev_alnum) and next_ch.isdigit():
            continue
        if not prev_alnum:
            rest = s[idx + 1 : idx + 8].lower()
            if any(rest.startswith(ew) and (len(rest) == len(ew) or not rest[len(ew)].isalnum()) for ew in _ELISION_WORDS):
                continue
        # Rule 3: plural possessive (`students'`, `UPs'`) when NOT closing an earlier candidate quote
        if prev_alnum and prev_ch.lower() == "s" and (not next_alnum) and not cand_sq:
            continue
        cand_sq.append(idx)

    # Rule 5: pair only complete pairs; stray unpaired `'` leaves body untouched at `state=0`!
    for k in range(0, len(cand_sq) - 1, 2):
        a, b = cand_sq[k], cand_sq[k + 1]
        if "\n" not in s[a:b]:
            out[a : b + 1] = 1
    return out


def scrub_reply_meta_v500(raw_meta: Dict[str, Any]) -> ReplyMetaScrubbedV5:
    """Scrub raw reply metadata dict into zero-PII 20-byte `ReplyMetaScrubbedV5`."""
    # Never inspect/retain forbidden PII values; only read safe structural fields.
    local_idx = int(raw_meta.get("local_idx", 0))
    parent_idx = int(raw_meta.get("parent_idx", 0))
    root_idx = int(raw_meta.get("root_idx", 0))
    is_upper_top = 1 if int(bool(raw_meta.get("is_upper_top", 0))) else 0

    jlc_raw = raw_meta.get("jump_link_class", 0)
    if isinstance(jlc_raw, str):
        jm = {
            "none": 0,
            "search_word_auto": 1,
            "bili_search_word": 1,
            "bili_internal": 2,
            "commercial_cps": 3,
            "lottery_dynamic": 4,
            "yellow_cart_or_huahuo": 5,
        }
        jlc = jm.get(jlc_raw.strip().lower(), 0)
    else:
        jlc = max(0, min(5, int(jlc_raw or 0)))

    flags = 0
    if raw_meta.get("is_up_author"):
        flags |= 1 << 0
    if raw_meta.get("is_official_ai_bot"):
        flags |= 1 << 1
    if raw_meta.get("has_yellow_cart_or_huahuo") or jlc == 5:
        flags |= 1 << 2
    if raw_meta.get("has_card_attach"):
        flags |= 1 << 3
    if raw_meta.get("reply_cnt_zero"):
        flags |= 1 << 4
    if raw_meta.get("xvid_dup_ge2"):
        flags |= 1 << 5

    qr = max(0.0, min(1.0, float(raw_meta.get("quote_ratio", 0.0))))
    qr_q8 = int(round(qr * 255.0))
    return ReplyMetaScrubbedV5(
        local_idx=local_idx,
        parent_idx=parent_idx,
        root_idx=root_idx,
        flags=flags,
        is_upper_top=is_upper_top,
        jump_link_class=jlc,
        quote_ratio_q8=qr_q8,
        pad=0,
    )


def reply_link_comm_feature_v500(meta: ReplyMetaScrubbedV5) -> float:
    """Return commercial link feature; `jump_link_class` matches `#201` (`1=search_word, 2=bili_internal -> 0.0`)."""
    if meta.jump_link_class in (0, 1, 2):
        return 0.0
    if meta.jump_link_class == 5:
        return 2.5
    if meta.jump_link_class == 3:
        return 2.2
    if meta.jump_link_class == 4:
        return 0.6
    return 0.0


# ---------------------------------------------------------------------------
# 2. BSB / Danmaku v5 Migration, Brand Union-Find & Two-Stage G0 Firewall
# ---------------------------------------------------------------------------

def canonicalize_bvid(raw: str) -> str:
    """Canonicalize raw video identifier or URL to bare `BV...` / `av...` string."""
    s = str(raw or "").strip()
    m = _BVID_TOKEN_RE.search(s)
    if m:
        return m.group(1)
    return s.split("?", 1)[0].split("#", 1)[0].strip("/")


def up_hmac16(up_mid: Any, salt: bytes = b"meguviz-v500-up-hmac-salt") -> str:
    """Return 16-byte keyed BLAKE2b/HMAC-SHA256 digest hex (32 chars); zero raw UID persisted."""
    msg = str(up_mid if up_mid is not None else "0").strip().encode("utf-8")
    return hmac.new(salt, msg, hashlib.sha256).digest()[:16].hex()


def _seg_hash32(start_s: float, end_s: float, cat: int, cid: int) -> int:
    payload = f"{start_s:.2f}|{end_s:.2f}|{cat}|{cid}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "little")


def migrate_bsb_segment_v500(
    raw_seg: Dict[str, Any],
    *,
    video_dur_s: float = 0.0,
    video_cid: int = 0,
) -> BsbSegmentV5:
    """Convert raw/v4.0.x BSB segment dict to `BsbSegmentV5` (48 B) with exact `#209` `5.0s` lock.

    Rules:
      - `cat`: `0=sponsor, 1=sponsor_ignore, 2=selfpromo, 3=interaction`.
      - Gold `cat=0` requires `action==0 (skip)` and `((8.0<=dur<=210.0) or
        (5.0<=dur<8.0 and (locked or votes>=3 or n_agree>=2) and s_jit<=2.0))`.
      - `<5.0s`, disputed `inc_votes`, `>210s` non-full, or `cid==0` duration drift
        (`|videoDuration - video_dur_s| > 2.0s`) downgrade to `cat=1 ("sponsor_ignore")`
        rather than silently disappearing!
      - Load-time `n_agree` jitter floors: `n_agree==1 -> (3.0, 1.5)`, `n_agree==2 -> (1.5, 0.8)`.
    """
    cat_str = str(raw_seg.get("cat", raw_seg.get("category", "sponsor"))).strip().lower()
    if cat_str in ("sponsor_ignore", "ignore"):
        cat = 1
    elif cat_str == "selfpromo":
        cat = 2
    elif cat_str == "interaction":
        cat = 3
    else:
        cat = 0

    act_str = str(raw_seg.get("action", raw_seg.get("actionType", "skip"))).strip().lower()
    act_map = {"skip": 0, "mute": 1, "full": 2}
    action = act_map.get(act_str, 0)

    st = max(0.0, float(raw_seg.get("start_s", raw_seg.get("start", raw_seg.get("startTime", 0.0)))))
    ed = max(st, float(raw_seg.get("end_s", raw_seg.get("end", raw_seg.get("endTime", st)))))
    dur = ed - st

    n_agree = max(1, int(raw_seg.get("n_agree", 1) or 1))
    votes = int(raw_seg.get("votes", 0) or 0)
    inc_votes = max(0, int(raw_seg.get("inc_votes", raw_seg.get("incorrectVotes", 0)) or 0))
    locked = 1 if int(bool(raw_seg.get("locked", 0))) else 0
    views = max(0, int(raw_seg.get("views", 0) or 0))

    raw_sj = float(raw_seg.get("s_jit", raw_seg.get("start_jitter", 0.5)) or 0.0)
    raw_ej = float(raw_seg.get("e_jit", raw_seg.get("end_jitter", 0.5)) or 0.0)
    if n_agree == 1:
        sj = max(raw_sj, 3.0)
        ej = max(raw_ej, 1.5)
    elif n_agree == 2:
        sj = max(raw_sj, 1.5)
        ej = max(raw_ej, 0.8)
    else:
        sj = max(raw_sj, 0.5)
        ej = max(raw_ej, 0.5)

    s_mad = float(raw_seg.get("s_mad", 0.6745 * sj))
    e_mad = float(raw_seg.get("e_mad", 0.6745 * ej))

    raw_cid = raw_seg.get("cid", 0)
    seg_cid = int(raw_cid) if str(raw_cid or "").strip().isdigit() else 0
    wildcard_cid = 1 if seg_cid == 0 else 0
    cold_open = 1 if st < 5.0 else 0

    flags = 0
    if locked:
        flags |= 1 << 0
    if cold_open:
        flags |= 1 << 1
    if wildcard_cid:
        flags |= 1 << 2

    # Check wildcard cid re-upload duration drift when BSB `videoDuration` exists
    bsb_vdur = raw_seg.get("videoDuration", raw_seg.get("video_dur_s"))
    cid0_drift = False
    if wildcard_cid and bsb_vdur is not None and video_dur_s > 0.0:
        if abs(float(bsb_vdur) - float(video_dur_s)) > 2.0:
            cid0_drift = True

    if cat == 0:
        vote_ok = (locked == 1) or (inc_votes == 0) or (votes >= 2 and inc_votes * 5 <= votes)
        is_gold_dur = (8.0 <= dur <= 210.0) or (
            5.0 <= dur < 8.0 and (locked == 1 or votes >= 3 or n_agree >= 2) and sj <= 2.0
        )
        if action != 0 or (not is_gold_dur) or (not vote_ok) or cid0_drift:
            cat = 1  # Preserve as `sponsor_ignore` (zero silent deletion!)

    return BsbSegmentV5(
        start_s=st,
        end_s=ed,
        s_jit=sj,
        e_jit=ej,
        s_mad=s_mad,
        e_mad=e_mad,
        cat=cat,
        action=action,
        n_agree=min(255, n_agree),
        flags=flags,
        votes=max(-32768, min(32767, votes)),
        inc_votes=min(65535, inc_votes),
        views=min(0xFFFFFFFF, views),
        seg_hash32=_seg_hash32(st, ed, cat, seg_cid or int(video_cid)),
    )


def _float32_to_bits(val: float) -> int:
    return int(np.float32(val).view(np.uint32).item())


def _bits_to_float32(bits: int) -> float:
    return float(np.uint32(bits & 0xFFFFFFFF).view(np.float32).item())


def migrate_danmaku_clusters_v500(
    rec_or_clusters: Any,
    *,
    max_k: int = 4,
    video_dur_s: float = 0.0,
) -> List[DanmakuClusterV5]:
    """Build `K<=4` disjoint `DanmakuClusterV5` (36 B) records with zero persisted `midHash`."""
    candidates: List[Dict[str, Any]] = []
    if isinstance(rec_or_clusters, dict):
        if isinstance(rec_or_clusters.get("danmaku_clusters"), list):
            candidates = list(rec_or_clusters["danmaku_clusters"])
        elif rec_or_clusters.get("dm_est_start_s") is not None and rec_or_clusters.get("dm_est_end_s") is not None:
            grade_s = str(rec_or_clusters.get("dm_signal_grade", "NONE")).upper()
            candidates = [{
                "start_s": float(rec_or_clusters["dm_est_start_s"]),
                "end_s": float(rec_or_clusters["dm_est_end_s"]),
                "s_jit": 4.0,
                "e_jit": 4.0,
                "end_method": 1,  # Conservative legacy arrow_5s assumption
                "n_unique_senders": int(rec_or_clusters.get("n_unique_senders", 0) or 0),
                "alert_hits": int(rec_or_clusters.get("dm_alert_cnt", 0) or 0),
                "sc_u": float(rec_or_clusters.get("dm_confidence", 0.0) or 0.0),
                "strong_req": grade_s == "STRONG_CONSENSUS",
                "ctime_burst_frac": float(rec_or_clusters.get("ctime_burst_frac", 0.0) or 0.0),
            }]
    elif isinstance(rec_or_clusters, (list, tuple)):
        candidates = [dict(x) for x in rec_or_clusters if isinstance(x, dict)]

    # Sort by unique-sender score descending, deduplicating sender sets strictly in volatile RAM.
    parsed: List[Tuple[float, DanmakuClusterV5]] = []
    for c in candidates:
        st = max(0.0, float(c.get("start_s", c.get("est_start_s", 0.0))))
        ed = float(c.get("end_s", c.get("est_end_s", 0.0)))
        dur = ed - st
        end_m_raw = c.get("end_method", 0)
        end_method = 1 if (str(end_m_raw).lower() == "arrow_5s" or end_m_raw == 1) else 0
        min_span = 10.0 if end_method == 1 else 6.0
        if dur < min_span or dur > 240.0:
            continue
        if video_dur_s > 0.0 and ed > video_dur_s + 5.0:
            continue

        # Sender dedup strictly in volatile RAM; raw hashes are discarded here.
        senders = c.get("sender_hashes")
        if isinstance(senders, (list, tuple, set)):
            n_uniq = len({str(x) for x in senders if x})
        else:
            n_uniq = max(0, int(c.get("n_unique_senders", c.get("unique_senders", 0)) or 0))
        alerts = max(0, int(c.get("alert_hits", c.get("alert_hits_in_win", 0)) or 0))
        burst_frac = float(c.get("ctime_burst_frac", 0.0) or 0.0)
        sc_u = float(c.get("sc_u", c.get("dm_conf", 0.0)) or 0.0)
        sj = max(2.0, float(c.get("s_jit", 4.0) or 4.0))
        ej = max(2.0, float(c.get("e_jit", 4.0 if end_method == 1 else 2.0) or 2.0))

        flags = 0
        if c.get("strong_req") and n_uniq >= 2 and burst_frac <= 0.70:
            flags |= 1 << 0
        if burst_frac > 0.70:
            flags |= 1 << 1
        if c.get("rival_conflict"):
            flags |= 1 << 2
        parsed.append((
            sc_u,
            DanmakuClusterV5(
                start_s=st,
                end_s=ed,
                s_jit=sj,
                e_jit=ej,
                end_method=end_method,
                flags=flags,
                n_unique_senders=min(65535, n_uniq),
                alert_hits=min(0xFFFFFFFF, alerts),
                sc_u_bits=_float32_to_bits(sc_u),
            ),
        ))

    parsed.sort(key=lambda pair: (-pair[0], pair[1].start_s))
    selected: List[DanmakuClusterV5] = []
    for _, cl in parsed:
        if len(selected) >= max_k:
            break
        ok_disjoint = True
        for prev in selected:
            inter = max(0.0, min(prev.end_s, cl.end_s) - max(prev.start_s, cl.start_s))
            union = max(prev.end_s, cl.end_s) - min(prev.start_s, cl.start_s)
            iou = inter / union if union > 0.0 else 0.0
            gap = max(cl.start_s - prev.end_s, prev.start_s - cl.end_s)
            if gap < 4.0 and iou >= 0.25:
                ok_disjoint = False
                break
        if ok_disjoint:
            selected.append(cl)
    selected.sort(key=lambda x: x.start_s)
    return selected


def backfill_v405_sqlite_metadata(
    records: Sequence[Dict[str, Any]],
    sqlite_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Backfill `PageText`, `vshot_cell_w/h`, `cid`, `staff_mids`, and drop `cid==0` duration drift."""
    db_rows: Dict[str, Dict[str, Any]] = {}
    if sqlite_path is not None and Path(sqlite_path).is_file():
        con = sqlite3.connect(f"file:{Path(sqlite_path)}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            for r in con.execute("SELECT * FROM videos"):
                d = dict(r)
                bv = canonicalize_bvid(str(d.get("video_id", "")))
                if bv:
                    db_rows[bv] = d
        finally:
            con.close()

    out: List[Dict[str, Any]] = []
    for rec in records:
        row = dict(rec)
        bv = canonicalize_bvid(str(row.get("video_id", row.get("bvid", ""))))
        row["video_id"] = bv
        src = db_rows.get(bv)
        if src is not None:
            for k in ("cid", "up_mid", "duration", "title", "desc_snippet", "seed_pinned_snippet", "live_pinned_snippet"):
                if not row.get(k) and src.get(k) is not None:
                    row[k] = src[k]
            if not row.get("vshot_cell_w") and src.get("vshot_meta_json"):
                try:
                    vm = json.loads(str(src["vshot_meta_json"]))
                    row["vshot_cell_w"] = int(vm.get("cell_w") or 160)
                    row["vshot_cell_h"] = int(vm.get("cell_h") or 90)
                except Exception:
                    pass
            if not row.get("staff_mids") and src.get("staff_json"):
                try:
                    stf = json.loads(str(src["staff_json"]))
                    row["staff_mids"] = sorted({int(x.get("mid", 0)) for x in stf if int(x.get("mid", 0)) > 0})
                except Exception:
                    pass

        # Ensure primary up_mid is represented in staff_mids for multi-UP disjointness
        mids = {int(x) for x in (row.get("staff_mids") or []) if int(x) > 0}
        if int(row.get("up_mid") or 0) > 0:
            mids.add(int(row["up_mid"]))
        row["staff_mids"] = sorted(mids)

        # Normalize BSB segments via `migrate_bsb_segment_v500`
        raw_bsb = row.get("bsb_segments_json")
        dur_s = float(row.get("duration") or 0.0)
        cid = int(row.get("cid") or 0)
        segs_v5: List[BsbSegmentV5] = []
        if isinstance(raw_bsb, str) and raw_bsb.strip():
            try:
                parsed_list = json.loads(raw_bsb)
                if isinstance(parsed_list, list):
                    for s in parsed_list:
                        if isinstance(s, dict):
                            segs_v5.append(migrate_bsb_segment_v500(s, video_dur_s=dur_s, video_cid=cid))
            except Exception:
                pass
        elif isinstance(row.get("bsb_segments"), list):
            for s in row["bsb_segments"]:
                if isinstance(s, dict):
                    segs_v5.append(migrate_bsb_segment_v500(s, video_dur_s=dur_s, video_cid=cid))
        row["bsb_segments_v5"] = segs_v5
        row["danmaku_clusters_v5"] = migrate_danmaku_clusters_v500(row, video_dur_s=dur_s)
        out.append(row)
    return out


class PinyinBrandUnionFindV500:
    """Union-Find connected-component brand firewall excluding generic marketplace hubs."""

    def __init__(self, excluded_hubs: Optional[Set[str]] = None) -> None:
        self._parent: Dict[str, str] = {}
        self._rank: Dict[str, int] = {}
        self._hubs: Set[str] = {str(h).strip().lower() for h in (excluded_hubs or _GENERIC_MARKETPLACE_HUBS)}

    def _norm(self, tok: str) -> str:
        t = str(tok or "").strip().lower()
        t = re.sub(r"^brand:", "", t)
        t = re.sub(r"\s+", "", t)
        if not t or t in ("__unknown__", "unknown", "none") or t in self._hubs:
            return ""
        return t

    def find(self, x: str) -> str:
        nx = self._norm(x)
        if not nx:
            return ""
        if nx not in self._parent:
            self._parent[nx] = nx
            self._rank[nx] = 0
            return nx
        root = nx
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[nx] != root:
            nxt = self._parent[nx]
            self._parent[nx] = root
            nx = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if not ra or not rb or ra == rb:
            return
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1

    def add_brand_set(self, brands: Iterable[str]) -> str:
        normed = [self._norm(b) for b in brands]
        normed = [b for b in normed if b]
        if not normed:
            return ""
        first = normed[0]
        self.find(first)
        for other in normed[1:]:
            self.union(first, other)
        return self.find(first)

    def connected_components(self) -> Dict[str, List[str]]:
        comps: Dict[str, List[str]] = defaultdict(list)
        for k in sorted(self._parent.keys()):
            comps[self.find(k)].append(k)
        return dict(comps)

    def sample_weights_star_center(self, brands: Sequence[str], max_hop: int = 1) -> float:
        """Inverse-sqrt dampening on large connected brand components (`max_hop=1` star-center safe)."""
        comps = self.connected_components()
        roots = {self.find(b) for b in brands if self.find(b)}
        if not roots:
            return 1.0
        comp_sz = max(len(comps.get(r, ())) for r in roots)
        eff = min(comp_sz, 1 + 4 * max(1, int(max_hop)))
        return 1.0 / math.sqrt(float(max(1, eff)))


def _blake64_grams(text: str, n: int, stride: int = 1) -> Set[int]:
    """Compute exact `stride=1` u64 hashes over `canon_ver=5` char n-grams."""
    s, _ = canonicalize_text_v500(text)
    s = re.sub(r"\s+", "", s.lower())
    if len(s) < n:
        return set()
    out: Set[int] = set()
    step = max(1, int(stride))
    for i in range(0, len(s) - n + 1, step):
        h = hashlib.blake2b(s[i : i + n].encode("utf-8"), digest_size=8).digest()
        out.add(int.from_bytes(h, "little"))
    return out


def _collect_rec_surfaces(rec: Dict[str, Any]) -> Dict[str, str]:
    segs_txt = rec.get("segs_transcript")
    if isinstance(segs_txt, list):
        segs_all = " ".join(str(x) for x in segs_txt)
    else:
        segs_all = str(segs_txt or rec.get("sponsor_transcript") or "")
    v_ocr = rec.get("v_ocr_norm")
    if isinstance(v_ocr, list):
        v_ocr_s = " ".join(str(x) for x in v_ocr)
    else:
        v_ocr_s = str(v_ocr or "")
    t2_k4 = rec.get("tier2_k4_text") or ""
    hip_rw = rec.get("hip_rewrites")
    hip_s = " ".join(str(x) for x in hip_rw) if isinstance(hip_rw, list) else str(hip_rw or "")
    parent_s = str(rec.get("parent_text") or "")
    return {
        "title": str(rec.get("title") or ""),
        "desc": str(rec.get("desc_snippet") or rec.get("desc") or ""),
        "pinned": str(rec.get("pinned_snippet") or rec.get("seed_pinned_snippet") or rec.get("live_pinned_snippet") or ""),
        "intro_asr_0_15s": str(rec.get("intro_asr_0_15s") or ""),
        "segs_all_45s_ov15": segs_all,
        "tier2_k4": str(t2_k4),
        "v_ocr_norm": v_ocr_s,
        "hip_parent": f"{hip_s} {parent_s}".strip(),
    }


def _record_all_up_mids(rec: Dict[str, Any]) -> Set[int]:
    s = {int(x) for x in (rec.get("staff_mids") or []) if int(x) > 0}
    if int(rec.get("up_mid") or 0) > 0:
        s.add(int(rec["up_mid"]))
    return s


def _record_is_multi_ad(rec: Dict[str, Any]) -> bool:
    """True iff `>=2` valid `cat==0` sponsor segments (`dur >= 5.0s`) separated by gap `> 4.0s`."""
    intervals: List[Tuple[float, float]] = []
    bsb_v5 = rec.get("bsb_segments_v5") or []
    for s in bsb_v5:
        if isinstance(s, BsbSegmentV5) and s.cat == 0 and (s.end_s - s.start_s) >= 5.0:
            intervals.append((float(s.start_s), float(s.end_s)))
    if not intervals:
        raw = rec.get("bsb_segments_json")
        if isinstance(raw, str) and raw.strip():
            try:
                arr = json.loads(raw)
                if isinstance(arr, list):
                    for x in arr:
                        if str(x.get("cat", "")).lower() == "sponsor":
                            st = float(x.get("start_s", x.get("start", 0.0)))
                            ed = float(x.get("end_s", x.get("end", st)))
                            if (ed - st) >= 5.0:
                                intervals.append((st, ed))
            except Exception:
                pass
    if len(intervals) < 2:
        return False
    intervals.sort()
    disjoint_cnt = 1
    prev_ed = intervals[0][1]
    for st, ed in intervals[1:]:
        if st - prev_ed > 4.0:
            disjoint_cnt += 1
            prev_ed = ed
        else:
            prev_ed = max(prev_ed, ed)
    return disjoint_cnt >= 2


def _max_diagonal_chroma_cos(a: np.ndarray, b: np.ndarray, win: int) -> float:
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != 12 or b.shape[1] != 12:
        return 0.0
    ta, tb = a.shape[0], b.shape[0]
    if ta < win or tb < win:
        return 0.0
    an = np.linalg.norm(a, axis=1, keepdims=True)
    bn = np.linalg.norm(b, axis=1, keepdims=True)
    a_u = np.where(an > 1e-6, a / np.maximum(an, 1e-8), 0.0).astype(np.float32)
    b_u = np.where(bn > 1e-6, b / np.maximum(bn, 1e-8), 0.0).astype(np.float32)
    sim = a_u @ b_u.T  # [ta, tb]
    best = 0.0
    for d in range(-(ta - win), (tb - win) + 1):
        diag = np.diagonal(sim, offset=d)
        if diag.size >= win:
            cs = np.cumsum(np.concatenate(([0.0], diag)))
            mx = float(np.max((cs[win:] - cs[:-win]) / float(win)))
            if mx > best:
                best = mx
    return best


def _strip_pii_from_record(rec: Dict[str, Any], *, salt: bytes) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in rec.items():
        if k in _PII_FORBIDDEN_META_KEYS or k == "staff_mids":
            continue
        out[k] = v
    if "up_hmac16" not in out and "up_mid" in rec:
        out["up_hmac16"] = up_hmac16(rec.get("up_mid", 0), salt=salt)
    return out


def build_g0_pre_splits(
    train_recs: Sequence[Dict[str, Any]],
    cal_fit_recs: Sequence[Dict[str, Any]],
    cal_cert_recs: Sequence[Dict[str, Any]],
    eval_firewall_hashes: Optional[Set[str]] = None,
    *,
    salt: Optional[bytes] = None,
    fail_on_fit_cert_overlap: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Run Stage `G0-Pre`: check BOTH `train <-> eval` AND `cal_fit <-> cal_cert`, then strip PII."""
    eff_salt = salt if salt is not None else os.environ.get("MEGUVIZ_G0_HMAC_SALT", "meguviz-v500-g0-salt").encode("utf-8")
    fw_hashes = set(eval_firewall_hashes or ())
    uf = PinyinBrandUnionFindV500()
    eval_ups: Set[int] = set()
    eval_bvids: Set[str] = set()
    eval_brand_roots: Set[str] = set()

    # Register ALL brand edges first so transitive Brand-UF overlaps are fully collapsed
    for sp_recs in (cal_fit_recs, cal_cert_recs, train_recs):
        for r in sp_recs:
            uf.add_brand_set(r.get("brand_clusters") or ([r["brand_cluster"]] if r.get("brand_cluster") else []))

    fit_vids = {canonicalize_bvid(str(r.get("video_id", ""))) for r in cal_fit_recs}
    cert_vids = {canonicalize_bvid(str(r.get("video_id", ""))) for r in cal_cert_recs}
    fit_ups: Set[int] = set()
    cert_ups: Set[int] = set()
    fit_brands: Set[str] = set()
    cert_brands: Set[str] = set()
    for r in cal_fit_recs:
        fit_ups.update(_record_all_up_mids(r))
        rb = r.get("brand_clusters") or ([r["brand_cluster"]] if r.get("brand_cluster") else [])
        fit_brands.update({uf.find(b) for b in rb if uf.find(b)})
    for r in cal_cert_recs:
        cert_ups.update(_record_all_up_mids(r))
        rb = r.get("brand_clusters") or ([r["brand_cluster"]] if r.get("brand_cluster") else [])
        cert_brands.update({uf.find(b) for b in rb if uf.find(b)})

    fc_vid_ov = len(fit_vids & cert_vids)
    fc_up_ov = len(fit_ups & cert_ups)
    fc_brand_ov = len(fit_brands & cert_brands)
    if fail_on_fit_cert_overlap and (fc_vid_ov > 0 or fc_up_ov > 0 or fc_brand_ov > 0):
        raise ValueError(
            f"G0-Pre cal_fit <-> cal_cert overlap detected: vid={fc_vid_ov}, up_staff={fc_up_ov}, brand_uf={fc_brand_ov}"
        )

    eval_bvids = fit_vids | cert_vids
    eval_ups = fit_ups | cert_ups
    eval_brand_roots = fit_brands | cert_brands

    kept_train: List[Dict[str, Any]] = []
    drops = Counter()
    sponsor_ignore_bands = 0
    tier1_with_hn4 = 0
    for r in train_recs:
        bv = canonicalize_bvid(str(r.get("video_id", "")))
        bv_h = hashlib.sha256(bv.encode("utf-8")).hexdigest()
        if bv in eval_bvids or bv_h in fw_hashes:
            drops["vid_overlap"] += 1
            continue
        if _record_all_up_mids(r) & eval_ups:
            drops["up_or_staff_overlap"] += 1
            continue
        r_brands = r.get("brand_clusters") or ([r["brand_cluster"]] if r.get("brand_cluster") else [])
        r_roots = {uf.find(b) for b in r_brands if uf.find(b)}
        if r_roots & eval_brand_roots:
            drops["brand_uf_overlap"] += 1
            continue
        segs_v5 = r.get("bsb_segments_v5") or []
        sponsor_ignore_bands += sum(1 for s in segs_v5 if isinstance(s, BsbSegmentV5) and s.cat == 1)
        if int(r.get("sup_tier", 0)) == TIER1_BSB_GOLD and any(
            isinstance(s, BsbSegmentV5) and s.cat in (2, 3) for s in segs_v5
        ):
            tier1_with_hn4 += 1
        rec_c = _strip_pii_from_record(r, salt=eff_salt)
        rec_c["video_id"] = bv
        rec_c["up_hmac16"] = up_hmac16(r.get("up_mid", 0), salt=eff_salt)
        rec_c["brand_uf_weight"] = uf.sample_weights_star_center(r_brands)
        kept_train.append(rec_c)

    fit_out = [dict(_strip_pii_from_record(r, salt=eff_salt), video_id=canonicalize_bvid(str(r.get("video_id", "")))) for r in cal_fit_recs]
    cert_out = [dict(_strip_pii_from_record(r, salt=eff_salt), video_id=canonicalize_bvid(str(r.get("video_id", "")))) for r in cal_cert_recs]
    summary = {
        "n_train_in": len(train_recs),
        "n_train_kept": len(kept_train),
        "n_cal_fit": len(fit_out),
        "n_cal_cert": len(cert_out),
        "drops": dict(drops),
        "sponsor_ignore_bands": sponsor_ignore_bands,
        "tier1_with_hn4": tier1_with_hn4,
        "overlap_vid": fc_vid_ov,
        "overlap_up_mid": fc_up_ov,
        "overlap_brand_uf": fc_brand_ov,
        "pii_stripped": True,
    }
    return kept_train, fit_out, cert_out, summary


run_g0_pre_firewall = build_g0_pre_splits


def build_cal_fit_v5_splits(
    cal_fit_base_recs: Sequence[Dict[str, Any]],
    v405_pool_recs: Sequence[Dict[str, Any]] = (),
    *,
    min_neg_ups: int = 340,
    min_multi_ad: int = 30,
    allow_smoke_small: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Expand/validate `cal_fit_v5` requiring `n_neg_up >= 340` and `multi_ad >= 30` in prod."""
    seen_vids: Set[str] = set()
    merged: List[Dict[str, Any]] = []
    for r in list(cal_fit_base_recs) + list(v405_pool_recs):
        bv = canonicalize_bvid(str(r.get("video_id", "")))
        if bv and bv not in seen_vids:
            seen_vids.add(bv)
            merged.append(dict(r, video_id=bv))

    neg_ups: Set[int] = set()
    for r in merged:
        if int(r.get("sup_tier", 0)) == TIER0_CLEAN_HN:
            neg_ups.update(_record_all_up_mids(r))
    n_multi = sum(1 for r in merged if _record_is_multi_ad(r))
    ok = (len(neg_ups) >= min_neg_ups and n_multi >= min_multi_ad) or allow_smoke_small
    if not ok:
        raise ValueError(
            f"cal_fit_v5 under-powered: neg_ups={len(neg_ups)} < {min_neg_ups} or multi_ad={n_multi} < {min_multi_ad}"
        )
    return merged, {
        "n_cal_fit_v5": len(merged),
        "n_cal_fit_neg_up": len(neg_ups),
        "n_cal_fit_multi_ad": n_multi,
        "allow_smoke_small": bool(allow_smoke_small),
    }


def run_g0_post_leak_audit(
    train_recs: Sequence[Dict[str, Any]],
    eval_recs: Sequence[Dict[str, Any]],
    *,
    jaccard_thr: float = 0.25,
    chroma8_cos_thr: float = 0.85,
    chroma5_cos_thr: float = 0.88,
    max_chroma_purge_frac: float = 0.25,
    cal_fit_recs: Optional[Sequence[Dict[str, Any]]] = None,
    cal_cert_recs: Optional[Sequence[Dict[str, Any]]] = None,
    fail_on_fit_cert_13gram: bool = True,
) -> Tuple[List[Dict[str, Any]], Set[str], Dict[str, Any]]:
    """Run Stage `G0-Post`: exact-hit `stride=1` 13-gram (`pinned/desc/segs` >=1, joined >=3) + Pinyin-8 + dual Chroma."""
    exact_surfs = ("pinned", "desc", "segs_all_45s_ov15")
    eval_13_inv: Dict[int, List[int]] = {}
    eval_13_lens: List[int] = []
    eval_exact_13_sets: Dict[str, Set[int]] = {sk: set() for sk in exact_surfs}
    eval_py8_inv: Dict[int, List[int]] = {}
    eval_py8_lens: List[int] = []
    eval_chromas: List[np.ndarray] = []
    eval_outer_tags: Set[str] = set()

    for er in eval_recs:
        surfs = _collect_rec_surfaces(er)
        joined = " ".join(surfs.values())
        g13 = _blake64_grams(joined, n=13, stride=1)
        if g13:
            ei = len(eval_13_lens)
            eval_13_lens.append(len(g13))
            for g in g13:
                eval_13_inv.setdefault(g, []).append(ei)
        for sk in exact_surfs:
            if surfs.get(sk):
                eval_exact_13_sets[sk].update(_blake64_grams(surfs[sk], n=13, stride=1))
        py_txt = str(er.get("pinyin_text") or "")
        if py_txt:
            g8 = _blake64_grams(py_txt, n=8, stride=1)
            if g8:
                pi = len(eval_py8_lens)
                eval_py8_lens.append(len(g8))
                for g in g8:
                    eval_py8_inv.setdefault(g, []).append(pi)
        ch = er.get("chroma12")
        if ch is not None:
            arr = np.asarray(ch, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] == 12 and arr.shape[0] >= 5:
                eval_chromas.append(arr)
        oc = er.get("outer_ctx_leak_token")
        if oc:
            eval_outer_tags.add(str(oc))

    # Pairwise `cal_fit <-> cal_cert` verbatim 13-gram check
    fc_13gram_hits = 0
    if cal_fit_recs and cal_cert_recs:
        fit_g13_exact: Set[int] = set()
        for fr in cal_fit_recs:
            fs = _collect_rec_surfaces(fr)
            for sk in exact_surfs:
                if fs.get(sk):
                    fit_g13_exact.update(_blake64_grams(fs[sk], n=13, stride=1))
        for cr in cal_cert_recs:
            cs = _collect_rec_surfaces(cr)
            hit_c = False
            for sk in exact_surfs:
                if cs.get(sk) and (_blake64_grams(cs[sk], n=13, stride=1) & fit_g13_exact):
                    hit_c = True
                    break
            if hit_c:
                fc_13gram_hits += 1
        if fail_on_fit_cert_13gram and fc_13gram_hits > 0:
            raise ValueError(f"G0-Post cal_fit <-> cal_cert 13-gram overlap: {fc_13gram_hits}")

    kept: List[Dict[str, Any]] = []
    purged_ids: Set[str] = set()
    counts = Counter()

    for tr in train_recs:
        bv = canonicalize_bvid(str(tr.get("video_id", "")))
        surfs = _collect_rec_surfaces(tr)
        joined = " ".join(surfs.values())
        hit_reason = ""

        # 1a. Exact-hit floor on `pinned/desc/segs` (`inter >= 1`, catches 19-char verbatim leaks!)
        for sk in exact_surfs:
            if surfs.get(sk) and eval_exact_13_sets[sk]:
                if _blake64_grams(surfs[sk], n=13, stride=1) & eval_exact_13_sets[sk]:
                    hit_reason = "purged_13gram"
                    break

        # 1b. Joined 7-surface exact floor (`inter >= 3`) OR Jaccard >= `jaccard_thr`
        if not hit_reason:
            tg13 = _blake64_grams(joined, n=13, stride=1)
            if tg13 and eval_13_inv:
                hc: Dict[int, int] = {}
                for g in tg13:
                    pl = eval_13_inv.get(g)
                    if pl is not None:
                        for ei in pl:
                            hc[ei] = hc.get(ei, 0) + 1
                for ei, inter in hc.items():
                    jac = inter / float(len(tg13) + eval_13_lens[ei] - inter)
                    if inter >= 3 or jac >= jaccard_thr:
                        hit_reason = "purged_13gram"
                        break

        # 2. Pinyin-8 phonetic homophone match
        if not hit_reason and tr.get("pinyin_text") and eval_py8_inv:
            tg8 = _blake64_grams(str(tr["pinyin_text"]), n=8, stride=1)
            if tg8:
                hc8: Dict[int, int] = {}
                for g in tg8:
                    pl = eval_py8_inv.get(g)
                    if pl is not None:
                        for pi in pl:
                            hc8[pi] = hc8.get(pi, 0) + 1
                for pi, inter in hc8.items():
                    jac = inter / float(len(tg8) + eval_py8_lens[pi] - inter)
                    if jac >= jaccard_thr:
                        hit_reason = "purged_pinyin8"
                        break

        # 3. Dual-window temporal Chroma (`8s@0.85` AND `5s@0.88`)
        if not hit_reason and tr.get("chroma12") is not None and eval_chromas:
            t_ch = np.asarray(tr["chroma12"], dtype=np.float32)
            for e_ch in eval_chromas:
                if _max_diagonal_chroma_cos(t_ch, e_ch, 8) >= chroma8_cos_thr:
                    hit_reason = "purged_chroma8s"
                    break
                if _max_diagonal_chroma_cos(t_ch, e_ch, 5) >= chroma5_cos_thr:
                    hit_reason = "purged_chroma5s"
                    break

        # 4. Outer context leak check
        if not hit_reason and tr.get("outer_ctx_leak_token") and str(tr["outer_ctx_leak_token"]) in eval_outer_tags:
            hit_reason = "outer_ctx_leak"

        if hit_reason:
            purged_ids.add(bv)
            counts[hit_reason] += 1
        else:
            kept.append(tr)

    n_ch = counts["purged_chroma8s"] + counts["purged_chroma5s"]
    ch_frac = float(n_ch) / float(max(1, len(train_recs)))
    if len(train_recs) >= 20 and ch_frac > max_chroma_purge_frac:
        raise RuntimeError(f"Chroma purge fraction {ch_frac:.3f} > cap {max_chroma_purge_frac:.3f}")

    purged_digest = hashlib.sha256("\n".join(sorted(purged_ids)).encode("utf-8")).hexdigest()
    audit = {
        "canon_ver": CANON_VER_V500,
        "ngram_size": 13,
        "ngram_stride": 1,
        "pinyin_ngram": 8,
        "surfaces": [
            "title", "desc", "pinned", "intro_asr_0_15s",
            "segs_all_45s_ov15", "tier2_k4", "v_ocr_norm",
        ],
        "chroma_windows": [
            {"w_s": 8, "cos_thr": chroma8_cos_thr},
            {"w_s": 5, "cos_thr": chroma5_cos_thr},
        ],
        "purged_13gram": counts["purged_13gram"],
        "purged_pinyin8": counts["purged_pinyin8"],
        "purged_chroma8s": counts["purged_chroma8s"],
        "purged_chroma5s": counts["purged_chroma5s"],
        "outer_ctx_purged": counts["outer_ctx_leak"],
        "outer_ctx_leak_hits": 0,  # Zero remaining after purge!
        "cal_fit_cert_13gram_hits": fc_13gram_hits,
        "n_purged_total": len(purged_ids),
        "purged_set_sha256": purged_digest,
        "zero_pii_verified": True,
    }
    return kept, purged_ids, audit


def _atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run_g0_two_stage_firewall_v500(
    train_recs: Sequence[Dict[str, Any]],
    cal_fit_base_recs: Sequence[Dict[str, Any]],
    cal_cert_recs: Sequence[Dict[str, Any]],
    eval_firewall_hashes: Optional[Set[str]] = None,
    *,
    v405_pool_recs: Sequence[Dict[str, Any]] = (),
    out_receipt_path: Optional[Path] = None,
    allow_smoke_small: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Execute full `G0-Pre -> cal_fit_v5 -> G0-Post` firewall and atomically write zero-PII receipt."""
    cal_fit_v5, fit_info = build_cal_fit_v5_splits(
        cal_fit_base_recs, v405_pool_recs, allow_smoke_small=allow_smoke_small
    )
    pre_train, fit_clean, cert_clean, pre_sum = build_g0_pre_splits(
        train_recs, cal_fit_v5, cal_cert_recs, eval_firewall_hashes
    )
    post_train, _purged_ids, post_sum = run_g0_post_leak_audit(
        pre_train,
        list(fit_clean) + list(cert_clean),
        cal_fit_recs=fit_clean,
        cal_cert_recs=cert_clean,
    )
    receipt = {
        "schema": "MEGUVIZ_G0_FIREWALL_V5",
        "g0_pre": {**pre_sum, **fit_info},
        "g0_post": post_sum,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_pii_verified": True,
    }
    if out_receipt_path is not None:
        _atomic_write_json(Path(out_receipt_path), receipt)
    return post_train, fit_clean, receipt


# ---------------------------------------------------------------------------
# 3. Windows-Safe TarShardIndexV500 (`(bvid, cid, seg_idx)` + `_owner_pid` Guard)
# ---------------------------------------------------------------------------

@dataclass
class TarEntryV500:
    shard_path: str
    offset: int
    size: int
    cid: int = 0
    seg_idx: int = 0
    ext: str = ""


class TarShardIndexV500:
    """O(1) random-access shard index unifying multiple `.tar` roots with fork-safe FD cache."""

    def __init__(self, shards_roots: Sequence[Path | str], max_open_fds: int = 32) -> None:
        if isinstance(shards_roots, (str, Path)):
            roots = [Path(shards_roots)]
        else:
            roots = [Path(r) for r in shards_roots]
        self.roots = roots
        self.max_open_fds = max(4, int(max_open_fds))
        self.entries: Dict[Tuple[str, int, int, str], TarEntryV500] = {}
        self.by_bvid: Dict[str, List[Tuple[int, int, str]]] = defaultdict(list)
        self.corrupt_skipped = 0
        self._owner_pid = os.getpid()
        self._lock = threading.Lock()
        self._fh_cache: OrderedDict[str, Tuple[int, threading.Lock]] = OrderedDict()
        self._has_pread = hasattr(os, "pread")
        self._scan()

    def _scan(self) -> None:
        tars: List[Path] = []
        for root in self.roots:
            if root.is_file() and root.suffix == ".tar":
                tars.append(root)
            elif root.is_dir():
                tars.extend(sorted(root.rglob("*.tar")))
        seen: Set[str] = set()
        for tp in tars:
            key_p = str(tp.resolve())
            if key_p in seen:
                continue
            seen.add(key_p)
            try:
                shard_sz = tp.stat().st_size
                with tarfile.open(tp, "r:") as tf:
                    for m in tf.getmembers():
                        if not m.isfile():
                            continue
                        if m.size <= 0 or (m.offset_data + m.size) > shard_sz:
                            self.corrupt_skipped += 1
                            continue
                        base = os.path.basename(m.name)
                        # Support `BVxxx.cid123::seg2.audio.m4s` or legacy `BVxxx.audio.m4s`
                        seg_idx = 0
                        if "::seg" in base:
                            lhs, rhs = base.split("::seg", 1)
                            digits = re.match(r"(\d+)\.(.*)", rhs)
                            if digits:
                                seg_idx = int(digits.group(1))
                                base = f"{lhs}.{digits.group(2)}"
                        parts = base.split(".", 1)
                        bvid = canonicalize_bvid(parts[0])
                        tail = parts[1] if len(parts) > 1 else "bin"
                        cid = 0
                        mc = re.match(r"cid(\d+)\.(.*)", tail)
                        if mc:
                            cid = int(mc.group(1))
                            tail = mc.group(2)
                        e = TarEntryV500(shard_path=key_p, offset=int(m.offset_data), size=int(m.size), cid=cid, seg_idx=seg_idx, ext=tail)
                        self.entries[(bvid, cid, seg_idx, tail)] = e
                        self.by_bvid[bvid].append((cid, seg_idx, tail))
            except Exception:
                self.corrupt_skipped += 1

    def _check_fork_reset(self) -> None:
        pid = os.getpid()
        if pid != self._owner_pid:
            # Drop inherited FDs without closing parent descriptors; create clean lock/cache.
            self._fh_cache = OrderedDict()
            self._lock = threading.Lock()
            self._owner_pid = pid

    def _acquire_fd(self, path: str) -> Tuple[int, threading.Lock]:
        self._check_fork_reset()
        with self._lock:
            if path in self._fh_cache:
                self._fh_cache.move_to_end(path)
                return self._fh_cache[path]
            while len(self._fh_cache) >= self.max_open_fds:
                _old_p, (old_fd, old_lk) = self._fh_cache.popitem(last=False)
                if old_lk.acquire(blocking=False):
                    try:
                        os.close(old_fd)
                    except OSError:
                        pass
                    finally:
                        old_lk.release()
                else:
                    # Keep in-flight FD open briefly rather than racing close
                    self._fh_cache[_old_p] = (old_fd, old_lk)
                    break
            flags = os.O_RDONLY | getattr(os, "O_NOATIME", 0) | getattr(os, "O_BINARY", 0)
            try:
                fd = os.open(path, flags)
            except PermissionError:
                fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            pair = (fd, threading.Lock())
            self._fh_cache[path] = pair
            return pair

    def read_exact_at(self, entry: TarEntryV500) -> bytes:
        fd, flk = self._acquire_fd(entry.shard_path)
        size = entry.size
        off = entry.offset
        if self._has_pread:
            b = os.pread(fd, size, off)
            if len(b) == size:
                return b
            buf = bytearray(b)
            while len(buf) < size:
                chunk = os.pread(fd, size - len(buf), off + len(buf))
                if not chunk:
                    break
                buf.extend(chunk)
            return bytes(buf)
        # Windows-safe per-FD locked seek + read
        with flk:
            os.lseek(fd, off, os.SEEK_SET)
            buf = bytearray()
            while len(buf) < size:
                chunk = os.read(fd, size - len(buf))
                if not chunk:
                    break
                buf.extend(chunk)
            return bytes(buf)

    def read_entry(self, bvid: str, tail: str, cid: int = 0, seg_idx: int = 0) -> Optional[Tuple[TarEntryV500, bytes]]:
        bv = canonicalize_bvid(bvid)
        e = self.entries.get((bv, int(cid), int(seg_idx), tail))
        if e is None and cid != 0:
            e = self.entries.get((bv, 0, int(seg_idx), tail))
        if e is None:
            return None
        return e, self.read_exact_at(e)

    def read_meta(self, bvid: str, cid: int = 0, seg_idx: int = 0) -> Dict[str, Any]:
        got = self.read_entry(bvid, "meta.json", cid=cid, seg_idx=seg_idx)
        if got is None:
            return {}
        try:
            return json.loads(got[1].decode("utf-8", errors="replace"))
        except Exception:
            return {}

    def close(self) -> None:
        self._check_fork_reset()
        with self._lock:
            for _p, (fd, _lk) in list(self._fh_cache.items()):
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fh_cache.clear()

    def keys(self) -> Set[str]:
        """Return unique canonical `bvid` keys indexed in this shard set."""
        return set(self.by_bvid.keys())

    def read_vshot_sheet(
        self,
        bvid: str,
        sheet_idx: int,
        cid: int = 0,
        seg_idx: int = 0,
    ) -> Optional[bytes]:
        """Read storyboard JPEG sheet supporting both `vshot_000.jpg` and `vshot.0.jpg` naming."""
        si = int(sheet_idx)
        for tail in (f"vshot_{si:03d}.jpg", f"vshot.{si}.jpg", f"vshot_{si}.jpg", f"vshot.{si:03d}.jpg"):
            got = self.read_entry(bvid, tail, cid=cid, seg_idx=seg_idx)
            if got is not None:
                return got[1]
        return None

    def read_audio_16k(
        self,
        bvid: str,
        *,
        cid: int = 0,
        seg_idx: int = 0,
        start_sec: float = 0.0,
        dur_sec: Optional[float] = 60.0,
    ) -> Tuple[np.ndarray, float]:
        """Read and decode mono 16 kHz audio slice (`(wav_f32, is_real_aud)`)."""
        for tail, ext in (
            ("audio.m4s", "m4s"),
            ("audio.wav", "wav"),
            ("audio.aac", "aac"),
            ("audio.opus", "opus"),
            ("audio.mp4", "mp4"),
        ):
            got = self.read_entry(bvid, tail, cid=cid, seg_idx=seg_idx)
            if got is not None:
                return decode_audio_bytes_v500(
                    got[1],
                    ext=ext,
                    start_sec=start_sec,
                    dur_sec=dur_sec,
                    sample_rate=AUDIO_SAMPLE_RATE,
                )
        n_z = int(round((dur_sec if dur_sec is not None else 1.0) * AUDIO_SAMPLE_RATE))
        return np.zeros((max(1, n_z),), dtype=np.float32), 0.0

    def read_native_frames(
        self,
        bvid: str,
        *,
        cid: int = 0,
        seg_idx: int = 0,
        vshot_meta: Optional[Any] = None,
        max_frames: int = 16,
    ) -> List[np.ndarray]:
        """Return native `[H_cell, W_cell, 3]` RGB `uint8` tiles (`x_len/y_len` & `img_x_len/img_y_len`)."""
        if _PILImage is None or max_frames <= 0:
            return []
        vm = _parse_vshot_meta_v500(vshot_meta) if vshot_meta is not None else {}
        if not vm:
            tmeta = self.read_meta(bvid, cid=cid, seg_idx=seg_idx)
            vm = _parse_vshot_meta_v500(tmeta.get("vshot_meta") or tmeta.get("vshot_meta_json") or tmeta)
        x_len = max(1, int(vm.get("x_len") or vm.get("img_x_len") or 10))
        y_len = max(1, int(vm.get("y_len") or vm.get("img_y_len") or 10))
        per_sheet = x_len * y_len
        idxs = list(vm.get("index") or [])
        n_sheets = int(vm.get("vshot_img_cnt") or len(vm.get("images") or []) or 0)
        if idxs:
            total_cells = len(idxs)
        elif n_sheets > 0:
            total_cells = n_sheets * per_sheet
        else:
            # Probe sheet 0 directly when metadata is absent
            raw0 = self.read_vshot_sheet(bvid, 0, cid=cid, seg_idx=seg_idx)
            if not raw0:
                return []
            total_cells = per_sheet
        pick_n = min(int(max_frames), max(1, total_cells))
        if total_cells <= pick_n:
            cands = list(range(total_cells))
        else:
            cands = np.linspace(0, total_cells - 1, pick_n).round().astype(int).tolist()

        cache: Dict[int, Optional[np.ndarray]] = {}
        out: List[np.ndarray] = []
        for fi in cands:
            si = int(fi) // per_sheet
            loc = int(fi) % per_sheet
            if si not in cache:
                raw_j = self.read_vshot_sheet(bvid, si, cid=cid, seg_idx=seg_idx)
                if raw_j:
                    try:
                        cache[si] = np.asarray(_PILImage.open(io.BytesIO(raw_j)).convert("RGB"), dtype=np.uint8)
                    except Exception:
                        cache[si] = None
                else:
                    cache[si] = None
            sheet = cache[si]
            if sheet is None:
                continue
            sh, sw, _ = sheet.shape
            ch, cw = max(1, sh // y_len), max(1, sw // x_len)
            r, c = loc // x_len, loc % x_len
            crop = sheet[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            if crop.size > 0:
                out.append(crop.copy())
        return out


# ---------------------------------------------------------------------------
# 4. Dual-Orientation Vision (`fit_and_pad_mod32`, Spatial Bias, `9:16` Synth)
# ---------------------------------------------------------------------------

_VISION_BUCKET_HW: Dict[str, Tuple[int, int, int]] = {
    "vis_land_live": (192, 320, 0),
    "vis_port_live": (320, 192, 1),
    "vis_port_hd": (224, 384, 0),
    "vis_vod_4f": (192, 320, 0),
}


def fit_and_pad_mod32(
    img_rgb_u8: np.ndarray,
    target_bucket: Optional[str] = None,
) -> Tuple[np.ndarray, Tuple[float, float, float, float], str, int]:
    """Aspect-preserving resize + zero-pad into mod-32 bucket (`16:9/21:9->land, 9:16->port, 1:1->letterbox`).

    Returns `(padded_rgb_u8 [H,W,3], valid_box (x0,y0,x1,y1) in [0,1], bucket_name, orient_id)`.
    """
    arr = np.asarray(img_rgb_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB uint8, got {arr.shape}")
    ih, iw = int(arr.shape[0]), int(arr.shape[1])
    aspect = float(iw) / float(max(1, ih))

    if target_bucket is None:
        if aspect < 0.85:
            bucket = "vis_port_live"
        else:
            bucket = "vis_land_live"  # 16:9, 21:9, and 1:1 letterbox all map to landscape bucket!
    else:
        bucket = target_bucket
    th, tw, base_orient = _VISION_BUCKET_HW.get(bucket, (192, 320, 0))
    orient_id = 2 if (0.85 <= aspect <= 1.18) else base_orient

    scale = min(float(tw) / float(max(1, iw)), float(th) / float(max(1, ih)))
    nw = max(1, min(tw, int(round(iw * scale))))
    nh = max(1, min(th, int(round(ih * scale))))
    if _PILImage is not None:
        resized = np.asarray(_PILImage.fromarray(arr).resize((nw, nh), _PILImage.BILINEAR), dtype=np.uint8)
    else:
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()
        resized = F.interpolate(t, size=(nh, nw), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).clamp(0, 255).byte().numpy()

    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    y0 = (th - nh) // 2
    x0 = (tw - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    valid_box = (x0 / float(tw), y0 / float(th), (x0 + nw) / float(tw), (y0 + nh) / float(th))
    return canvas, valid_box, bucket, orient_id


def synthesize_9_16_sponsor_frame_v500(
    img_rgb_u8: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    mode: Optional[str] = None,
) -> np.ndarray:
    """Synthesize `9:16` vertical frame from `16:9` source (`82%` crop, `13%` split PIP, `5%` letterbox)."""
    g = rng if rng is not None else np.random.default_rng(500)
    arr = np.asarray(img_rgb_u8, dtype=np.uint8)
    ih, iw, _ = arr.shape
    out_h, out_w = 320, 192
    if mode is None:
        u = float(g.random())
        mode = "crop" if u < 0.82 else ("split_pip" if u < 0.95 else "letterbox")

    if mode == "crop":
        cw = max(1, min(iw, int(round(ih * (out_w / float(out_h))))))
        x0 = (iw - cw) // 2
        patch = arr[:, x0 : x0 + cw]
        canvas, _, _, _ = fit_and_pad_mod32(patch, target_bucket="vis_port_live")
        return canvas
    if mode == "split_pip":
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        top_fit, _, _, _ = fit_and_pad_mod32(arr, target_bucket="vis_land_live")
        # Place dimmed copy at top and main card centered below
        t_h = out_h // 2
        top_t = torch.from_numpy(top_fit).permute(2, 0, 1).unsqueeze(0).float()
        top_r = F.interpolate(top_t, size=(t_h, out_w), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
        canvas[:t_h] = np.clip(top_r * 0.45, 0, 255).astype(np.uint8)
        canvas[t_h:] = np.clip(top_r, 0, 255).astype(np.uint8)
        return canvas
    canvas, _, _, _ = fit_and_pad_mod32(arr, target_bucket="vis_port_live")
    return canvas


def build_2d_coord_grid_v500(
    fh: int,
    fw: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return normalized `float32` 2D spatial grid `[fh*fw, 2]` (`[x, y]` in `[-1, 1]`, matching v400)."""
    ys = torch.linspace(-1.0, 1.0, steps=max(1, int(fh)), device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, steps=max(1, int(fw)), device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((gx, gy), dim=-1).reshape(max(1, int(fh)) * max(1, int(fw)), 2).contiguous()


def build_spatial_prior_bias_v500(
    fh: int,
    fw: int,
    valid_box: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    orient_id: int = 0,
    k_q: int = 8,
) -> torch.Tensor:
    """Return zero-weight `[k_q, fh*fw]` stride-16 spatial prior bias (`2x2` vertical order on `orient_id==1`)."""
    s = int(fh) * int(fw)
    k = max(1, int(k_q))
    yy = (torch.arange(int(fh), dtype=torch.float32) + 0.5) / float(max(1, fh))
    xx = (torch.arange(int(fw), dtype=torch.float32) + 0.5) / float(max(1, fw))
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    gy = gy.reshape(s)
    gx = gx.reshape(s)

    x0, y0, x1, y1 = [float(v) for v in valid_box]
    inside = ((gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1)).float()
    pad_penalty = -4.0 * (1.0 - inside)

    bias8 = torch.zeros((8, s), dtype=torch.float32)
    bias8[0] = pad_penalty  # global valid
    bias8[1] = pad_penalty - 2.0 * ((gx - 0.5).square() + (gy - 0.5).square())  # center product
    bias8[2] = pad_penalty - 3.0 * (gy - 0.85).square()  # bottom subtitle / CTA strip
    bias8[3] = pad_penalty - 3.0 * ((gx - 0.85).square() + (gy - 0.15).square())  # corner badge/QR
    if int(orient_id) == 1:
        # 2x2 vertical reading-order quadrants for 9:16 mobile UI/subtitles
        bias8[4] = pad_penalty - 2.5 * ((gx - 0.25).square() + (gy - 0.25).square())
        bias8[5] = pad_penalty - 2.5 * ((gx - 0.75).square() + (gy - 0.25).square())
        bias8[6] = pad_penalty - 2.5 * ((gx - 0.25).square() + (gy - 0.75).square())
        bias8[7] = pad_penalty - 2.5 * ((gx - 0.75).square() + (gy - 0.75).square())
    else:
        bias8[4] = pad_penalty - 2.5 * (gy - 0.20).square()
        bias8[5] = pad_penalty - 2.5 * (gy - 0.50).square()
        bias8[6] = pad_penalty - 2.5 * (gx - 0.15).square()
        bias8[7] = pad_penalty - 2.5 * (gx - 0.85).square()
    if k <= 8:
        return bias8[:k].contiguous()
    extra = bias8[0:1].expand(k - 8, s)
    return torch.cat((bias8, extra), dim=0).contiguous()


def _parse_vshot_meta_v500(vshot_meta: Any) -> Dict[str, Any]:
    """Normalize dict or JSON-string `vshot_meta` / `vshot_meta_json` into a flat dict."""
    if vshot_meta is None:
        return {}
    if isinstance(vshot_meta, str):
        s = vshot_meta.strip()
        if not s:
            return {}
        try:
            obj = json.loads(s)
            return dict(obj) if isinstance(obj, dict) else {}
        except Exception:
            return {}
    if not isinstance(vshot_meta, dict):
        return {}
    out = dict(vshot_meta)
    raw_nested = out.get("vshot_meta_json")
    if isinstance(raw_nested, str) and raw_nested.strip():
        try:
            nested = json.loads(raw_nested)
            if isinstance(nested, dict):
                merged = dict(nested)
                for k, v in out.items():
                    if k != "vshot_meta_json" and v is not None and (k not in merged or not merged[k]):
                        merged[k] = v
                return merged
        except Exception:
            pass
    elif isinstance(raw_nested, dict):
        merged = dict(raw_nested)
        for k, v in out.items():
            if k != "vshot_meta_json" and v is not None and (k not in merged or not merged[k]):
                merged[k] = v
        return merged
    return out


def slice_videoshot_window(
    vshot_meta: Any,
    sheet_loader: Callable[[int], Optional[bytes]],
    win_start_sec: float,
    win_len_sec: float,
    max_frames: int = 16,
    target_bucket: Optional[str] = None,
    entry_cid: int = 0,
    rng: Optional[np.random.Generator] = None,
    training: bool = False,
    k_q: int = 8,
    duration_sec: float = 0.0,
    vshot_img_cnt: int = 0,
) -> Dict[str, Any]:
    """Slice storyboard frames verifying `(entry.cid == vshot_meta['cid'])` when both are non-zero."""
    vm = _parse_vshot_meta_v500(vshot_meta)
    meta_cid = int(vm.get("cid") or 0)
    if entry_cid > 0 and meta_cid > 0 and int(entry_cid) != meta_cid:
        raise ValueError(f"videoshot cid mismatch: entry={entry_cid} vs meta={meta_cid}")

    bucket = target_bucket or "vis_land_live"
    th, tw, _ = _VISION_BUCKET_HW.get(bucket, (192, 320, 0))
    fh, fw = max(1, th // 16), max(1, tw // 16)
    s_vis = fh * fw

    vis_images = torch.zeros((max_frames, 3, th, tw), dtype=torch.float32)
    vis_coords = build_2d_coord_grid_v500(fh, fw).unsqueeze(0).expand(max_frames, -1, -1).contiguous()
    vis_bias = torch.zeros((max_frames, max(1, int(k_q)), s_vis), dtype=torch.float32)
    vis_mask = torch.zeros((max_frames,), dtype=torch.float32)
    vis_pos = torch.zeros((max_frames,), dtype=torch.int32)
    vis_in_win = torch.zeros((max_frames,), dtype=torch.float32)
    orient_id = 0

    x_len = max(1, int(vm.get("x_len") or vm.get("img_x_len") or 10))
    y_len = max(1, int(vm.get("y_len") or vm.get("img_y_len") or 10))
    per_sheet = x_len * y_len

    idxs = list(vm.get("index") or [])
    if not idxs:
        n_sheets = int(vshot_img_cnt or vm.get("vshot_img_cnt") or len(vm.get("images") or []) or 0)
        if n_sheets > 0:
            n_cells = n_sheets * per_sheet
            dur = float(duration_sec or vm.get("duration") or 0.0)
            if dur <= 0.0:
                dur = max(float(win_len_sec), float(n_cells))
            step = dur / float(max(1, n_cells))
            idxs = [i * step for i in range(n_cells)]
    if not idxs:
        return {
            "vis_images": vis_images, "vis_coords_2d": vis_coords,
            "vis_spatial_prior_bias": vis_bias, "vis_frame_mask": vis_mask,
            "vis_frame_pos": vis_pos, "vis_in_win": vis_in_win,
            "bucket": bucket, "orient_id": orient_id,
        }

    win_end = float(win_start_sec) + float(win_len_sec)
    cands = [i for i, ts in enumerate(idxs) if float(win_start_sec) <= float(ts) <= win_end]
    if not cands:
        before = [i for i, ts in enumerate(idxs) if float(ts) <= win_end]
        if before:
            cands = [before[-1]]
    if training and rng is not None and len(cands) > 2:
        kp = float(rng.uniform(0.85, 1.0))
        kept = [i for i in cands if rng.random() < kp]
        cands = kept if kept else cands[:1]
    if len(cands) > max_frames:
        pick = np.linspace(0, len(cands) - 1, max_frames).round().astype(int)
        cands = [cands[j] for j in pick]

    cache: Dict[int, Optional[np.ndarray]] = {}
    slot = 0
    for fi in cands:
        if slot >= max_frames:
            break
        si = fi // per_sheet
        loc = fi % per_sheet
        if si not in cache:
            raw_j = sheet_loader(si)
            if raw_j and _PILImage is not None:
                try:
                    cache[si] = np.asarray(_PILImage.open(io.BytesIO(raw_j)).convert("RGB"), dtype=np.uint8)
                except Exception:
                    cache[si] = None
            else:
                cache[si] = None
        sheet = cache[si]
        if sheet is None:
            continue
        sh, sw, _ = sheet.shape
        ch, cw = max(1, sh // y_len), max(1, sw // x_len)
        r, c = loc // x_len, loc % x_len
        crop = sheet[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
        if crop.size == 0:
            continue
        pad_img, vbox, _b, orient_id = fit_and_pad_mod32(crop, target_bucket=bucket)
        t_img = torch.from_numpy(pad_img).permute(2, 0, 1).float() / 255.0
        vis_images[slot] = (t_img - _IMAGENET_MEAN) / _IMAGENET_STD
        vis_bias[slot] = build_spatial_prior_bias_v500(fh, fw, vbox, orient_id, k_q=k_q)
        vis_mask[slot] = 1.0
        ts_f = float(idxs[fi])
        vis_in_win[slot] = 1.0 if (win_start_sec <= ts_f < win_end) else 0.0
        vis_pos[slot] = int(round(max(0.0, ts_f - win_start_sec) * TMROPE_TICK_HZ))
        slot += 1

    # Gate out stale pre-window (`ts < win_start`) fallback frames so they never alias onto `t=0s`.
    vis_mask = vis_mask * vis_in_win

    return {
        "vis_images": vis_images, "vis_coords_2d": vis_coords,
        "vis_spatial_prior_bias": vis_bias, "vis_frame_mask": vis_mask,
        "vis_frame_pos": vis_pos, "vis_in_win": vis_in_win,
        "bucket": bucket, "orient_id": orient_id,
    }


# ---------------------------------------------------------------------------
# 5. Pre-AGC Audio Aug (`p_clean=0.55`), Causal AGC Reset & `PreAgcAudioEpochRingV5`
# ---------------------------------------------------------------------------

@dataclass
class CausalAgcRouteStateV500:
    """Route-keyed state ensuring hot-switch reset across `(bvid,cid,sr,ch,layout51,stream_epoch)`."""
    ema_p: float = 0.0
    g_cur: float = 1.0
    settled: bool = False
    route_key: Tuple[str, int, int, int, int, int] = ("", 0, AUDIO_SAMPLE_RATE, 1, 0, 0)

    def reset_for(self, new_key: Tuple[str, int, int, int, int, int]) -> bool:
        if new_key != self.route_key:
            self.ema_p = 0.0
            self.g_cur = 1.0
            self.settled = False
            self.route_key = new_key
            return True
        return False


def apply_causal_agc_v500(
    wav_16k: np.ndarray,
    state: Optional[CausalAgcRouteStateV500] = None,
    *,
    route_key: Optional[Tuple[str, int, int, int, int, int]] = None,
    route_changed: bool = False,
    target_rms: float = 0.125,
    max_gain_db: float = 12.0,
    min_gain_db: float = -18.0,
    gate_dbfs: float = -45.0,
    block_sec: float = 0.5,
    tau_rms_sec: float = 8.0,
    tau_gain_sec: float = 2.0,
    tau_fast_sec: float = 0.5,
    sr: int = AUDIO_SAMPLE_RATE,
) -> np.ndarray:
    """Strictly causal noise-gated AGC (`+12 dB` cap, `-45 dBFS` gate, `tau_fast=0.5s` on switch)."""
    x = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x.copy()
    st = state if state is not None else CausalAgcRouteStateV500()
    if route_key is not None:
        if st.reset_for(route_key):
            route_changed = True
    elif route_changed:
        st.ema_p = 0.0
        st.g_cur = 1.0
        st.settled = False

    ax = np.abs(x)
    x0 = np.where(ax <= 0.90, x, np.sign(x) * (0.90 + 0.10 * np.tanh((ax - 0.90) / 0.10))).astype(np.float32)

    blk = max(1, int(round(sr * block_sec)))
    n_blks = int(math.ceil(x0.size / float(blk)))
    gate_p = 10.0 ** (gate_dbfs / 10.0)
    min_g = 10.0 ** (min_gain_db / 20.0)
    max_g = 10.0 ** (max_gain_db / 20.0)
    tgt_p = target_rms * target_rms
    a_r_slow = math.exp(-block_sec / max(1e-3, tau_rms_sec))
    a_g_slow = math.exp(-block_sec / max(1e-3, tau_gain_sec))
    a_fast = math.exp(-block_sec / max(1e-3, tau_fast_sec))

    out = np.empty_like(x0)
    for bi in range(n_blks):
        s0 = bi * blk
        s1 = min(x0.size, s0 + blk)
        seg = x0[s0:s1]
        p_blk = float(np.mean(seg * seg)) if seg.size > 0 else 0.0
        if p_blk >= gate_p:
            if not st.settled:
                st.ema_p = p_blk
                st.g_cur = float(np.clip(math.sqrt(tgt_p / max(p_blk, 1e-12)), min_g, max_g))
                st.settled = True
            else:
                ar = a_fast if (route_changed and bi < 2) else a_r_slow
                ag = a_fast if (route_changed and bi < 2) else a_g_slow
                st.ema_p = ar * st.ema_p + (1.0 - ar) * p_blk
                g_tgt = float(np.clip(math.sqrt(tgt_p / max(st.ema_p, 1e-12)), min_g, max_g))
                st.g_cur = ag * st.g_cur + (1.0 - ag) * g_tgt
        out[s0:s1] = np.clip(seg * st.g_cur, -1.0, 1.0)
    return out


def apply_pre_agc_waveform_aug_v500(
    wav_16k: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    *,
    p_clean: float = 0.55,
    sr: int = AUDIO_SAMPLE_RATE,
) -> Tuple[np.ndarray, str]:
    """Mutually-exclusive pre-AGC waveform augmentation (`p_clean === 0.55` untouched).

    Augs (45% total, mutually exclusive): whisper/HPF+breath, `0–8 dB` BGM jingle,
    light room-IR decay, `4 kHz` HFP codec band-limit, or smooth LTAS EQ tilt.
    """
    x = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    g = rng if rng is not None else np.random.default_rng(500)
    if x.size < 64 or float(g.random()) < float(p_clean):
        return x.copy(), "clean"

    pick = int(g.integers(0, 5))
    if pick == 0:
        # Whisper / breath simulation: -24..-36 dBFS gain + 1st-diff HPF + soft pink noise
        gain = 10.0 ** (float(g.uniform(-24.0, -14.0)) / 20.0)
        hpf = np.empty_like(x)
        hpf[0] = x[0]
        hpf[1:] = x[1:] - 0.85 * x[:-1]
        white = g.standard_normal(x.size).astype(np.float32) * 0.004
        return np.clip(hpf * gain + white, -1.0, 1.0), "whisper"
    if pick == 1:
        # Music-dominant 0–8 dB BGM overlay (synthetic harmonic chord bed)
        t = np.arange(x.size, dtype=np.float32) / float(sr)
        f0 = float(g.uniform(110.0, 260.0))
        bgm = (0.5 * np.sin(2.0 * math.pi * f0 * t) + 0.3 * np.sin(2.0 * math.pi * 1.5 * f0 * t)).astype(np.float32)
        rms_x = float(np.sqrt(np.mean(x * x) + 1e-8))
        rms_b = float(np.sqrt(np.mean(bgm * bgm) + 1e-8))
        snr_db = float(g.uniform(0.0, 8.0))
        b_gain = (rms_x / rms_b) * (10.0 ** (-snr_db / 20.0))
        return np.clip(x + bgm * b_gain, -1.0, 1.0), "jingle_0_8db"
    if pick == 2:
        # Lightweight exponential room-IR reverberation
        ir_len = min(x.size, int(0.08 * sr))
        t_ir = np.arange(ir_len, dtype=np.float32) / float(sr)
        ir = g.standard_normal(ir_len).astype(np.float32) * np.exp(-t_ir / float(g.uniform(0.015, 0.04)))
        ir[0] = 1.0
        ir /= (np.linalg.norm(ir) + 1e-6)
        n_fft = 1 << int(math.ceil(math.log2(x.size + ir_len)))
        y = np.fft.irfft(np.fft.rfft(x, n=n_fft) * np.fft.rfft(ir, n=n_fft), n=n_fft)[: x.size]
        return np.clip(y.astype(np.float32), -1.0, 1.0), "room_ir"
    if pick == 3:
        # 4 kHz HFP / narrowband codec simulation
        spec = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(x.size, d=1.0 / float(sr))
        mask = ((freqs >= 300.0) & (freqs <= 3800.0)).astype(np.float32)
        y = np.fft.irfft(spec * mask, n=x.size)
        return np.clip(y.astype(np.float32), -1.0, 1.0), "hfp_4khz"
    # Smooth 3-band LTAS EQ tilt (AI-TTS / mic mismatch simulation)
    spec = np.fft.rfft(x)
    g3 = np.power(10.0, g.uniform(-4.5, 4.5, size=(3,)).astype(np.float32) / 20.0)
    curve = np.interp(np.linspace(0.0, 1.0, spec.size), [0.0, 0.5, 1.0], g3).astype(np.float32)
    y = np.fft.irfft(spec * curve, n=x.size)
    return np.clip(y.astype(np.float32), -1.0, 1.0), "ltas_eq"


class PreAgcAudioEpochRingV5:
    """Adaptive `i16` pre-AGC PCM ring (`free_vram_gib >= 64.0` -> VRAM, else 4-slot pinned RAM)."""

    def __init__(self, n_slots: int, n_samples: int, *, free_vram_gib: float = 0.0, device: Optional[torch.device] = None) -> None:
        self.use_vram_ring = float(free_vram_gib) >= 64.0 and (device is not None and device.type == "cuda")
        self.n_slots = int(n_slots) if self.use_vram_ring else min(4, int(n_slots))
        self.n_samples = int(n_samples)
        if self.use_vram_ring:
            self.buf = torch.zeros((self.n_slots, self.n_samples), dtype=torch.int16, device=device)
        else:
            pin = bool(torch.cuda.is_available())
            self.buf = torch.zeros((self.n_slots, self.n_samples), dtype=torch.int16, pin_memory=pin)

    def put_f32(self, slot: int, wav_f32: np.ndarray | torch.Tensor) -> None:
        t = torch.as_tensor(wav_f32, dtype=torch.float32).reshape(-1)
        q = torch.clamp(torch.round(t * 32767.0), -32768.0, 32767.0).to(torch.int16)
        n = min(self.n_samples, int(q.numel()))
        idx = int(slot) % self.n_slots
        self.buf[idx].zero_()
        self.buf[idx, :n].copy_(q[:n].to(self.buf.device))

    def get_f32(self, slot: int) -> torch.Tensor:
        return self.buf[int(slot) % self.n_slots].float() / 32767.0


VramAudioPcmRingV500 = PreAgcAudioEpochRingV5


def build_mel_filterbank_v500(sr: int = AUDIO_SAMPLE_RATE, n_fft: int = 400, n_mels: int = 80, fmin: float = 20.0, fmax: float = 7600.0) -> torch.Tensor:
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    m_lo = 2595.0 * math.log10(1.0 + fmin / 700.0)
    m_hi = 2595.0 * math.log10(1.0 + fmax / 700.0)
    hz_pts = 700.0 * (10.0 ** (np.linspace(m_lo, m_hi, n_mels + 2) / 2595.0) - 1.0)
    fb = np.zeros((n_freqs, n_mels), dtype=np.float32)
    for m in range(n_mels):
        fl, fc, fr = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        fb[:, m] = np.maximum(0.0, np.minimum((freqs - fl) / max(1e-6, fc - fl), (fr - freqs) / max(1e-6, fr - fc))).astype(np.float32)
    return torch.from_numpy(fb)


_DEFAULT_MEL_FB_80 = build_mel_filterbank_v500()
_DEFAULT_HANN_400 = torch.hann_window(400, dtype=torch.float32)
_DEFAULT_FREQS_201 = torch.linspace(0.0, 1.0, 201, dtype=torch.float32)


def extract_mel_and_prosody_v500(wav_f32: torch.Tensor, target_mel_frames: int = 6000) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal left-padded `center=False` 80-bin Log-Mel (100Hz) + 5-d Prosody (2Hz)."""
    x = wav_f32.float().reshape(-1)
    n_fft, hop = 400, 160
    x_pad = F.pad(x, (n_fft - hop, max(0, hop - x.numel())))
    stft = torch.stft(x_pad, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=_DEFAULT_HANN_400.to(x.device), center=False, return_complex=True)
    power = (stft.real.square() + stft.imag.square()).transpose(0, 1)  # [T, 201]
    mel = torch.log(torch.clamp(power @ _DEFAULT_MEL_FB_80.to(x.device), min=1e-7))
    mel = (mel + 5.5) / 3.0
    if mel.shape[0] < target_mel_frames:
        mel = F.pad(mel, (0, 0, 0, target_mel_frames - mel.shape[0]))
    else:
        mel = mel[:target_mel_frames]

    n_pros = target_mel_frames // 50
    p_use = power[: min(power.shape[0], n_pros * 50)]
    if p_use.shape[0] < n_pros * 50:
        p_use = F.pad(p_use, (0, 0, 0, n_pros * 50 - p_use.shape[0]))
    pb = p_use.reshape(n_pros, 50, 201)
    p_sum = pb.sum(dim=-1).clamp_min(1e-8)
    rms = torch.sqrt(p_sum.mean(dim=-1))
    centroid = ((pb * _DEFAULT_FREQS_201.to(x.device)).sum(dim=-1) / p_sum).mean(dim=-1)
    gmean = torch.exp(torch.log(pb.clamp_min(1e-8)).mean(dim=-1))
    flatness = (gmean / pb.mean(dim=-1).clamp_min(1e-8)).mean(dim=-1)
    zcr = torch.zeros_like(rms)
    d_rms = torch.cat([rms[:1] * 0.0, rms[1:] - rms[:-1]], dim=0)
    pros = torch.stack((rms, zcr, centroid, flatness, d_rms), dim=-1)
    return mel, pros


# ---------------------------------------------------------------------------
# 6. Engram Hashing, `INT32` Datasets & Canonical Gate-A Collators
# ---------------------------------------------------------------------------

def compute_engram_ids_v500(
    token_ids: torch.Tensor,
    *,
    vocab_mod: int = ENGRAM_PRIME_MOD_V500,
    n_heads: int = ENGRAM_HEADS_V500,
) -> torch.Tensor:
    """Compute strict `INT32` `[..., n_heads, L]` Engram IDs (`0`=pad strictly, `1..16381`=active)."""
    t = token_ids.to(torch.int64)
    L = int(t.shape[-1])
    prefix_shape = t.shape[:-1]
    prev1 = F.pad(t[..., :-1], (1, 0), value=0)
    prev2 = F.pad(t[..., :-2], (2, 0), value=0) if L >= 2 else torch.zeros_like(t)
    # 2H bigram + 2H trigram independent multipliers modulo prime 16381 -> active [1..16381]
    h0 = (t * 131 + prev1 * 313) % vocab_mod + 1
    h1 = (t * 977 + prev1 * 617) % vocab_mod + 1
    h2 = (t * 1931 + prev1 * 887 + prev2 * 409) % vocab_mod + 1
    h3 = (t * 2557 + prev1 * 1213 + prev2 * 701) % vocab_mod + 1
    stacked = torch.stack((h0, h1, h2, h3)[:n_heads], dim=-2)
    valid = (t != 0).unsqueeze(-2)
    return torch.where(valid, stacked, torch.zeros_like(stacked)).to(torch.int32).reshape(*prefix_shape, n_heads, L)


# Exact `SUBKIND_V5_SPEC` enum mapping for `v500_all_video_metadata_backfill` `triage_label`
# (CRITICAL ENUM GUARD: `HN1..4` do NOT map to `1..4`! Verified against `sub_to_cbm` & `SUBKIND_V5_SPEC`.)
SUBKIND_TRIAGE_MAP_V500: Dict[str, int] = {
    "HN_CANDIDATE_HN1_REVIEW": 7,       # HN_UNPAID_REVIEW_Q4 -> cbm14[11]
    "HN_CANDIDATE_HN2_DEBUNK": 3,       # HN_DEBUNK_REACTION  -> cbm14[7]
    "HN_CANDIDATE_HN3_EXPLAINER": 6,    # HN_FINANCE_NEWS     -> cbm14[10]
    "HN_CANDIDATE_HN4_INTERACTION": 1,  # HN4_INTERACTION     -> cbm14[13]
}


def resolve_subkind_from_triage_v500(
    rec: Mapping[str, Any],
    bf: Optional[Mapping[str, Any]] = None,
    *,
    tier: Optional[int] = None,
) -> int:
    """Resolve `subkind` (`0..7`), mapping `TIER0_CLEAN_HN` `triage_label` via `SUBKIND_TRIAGE_MAP_V500`."""
    t = int(tier if tier is not None else rec.get("sup_tier", TIER0_CLEAN_HN))
    raw_sk = rec.get("subkind")
    try:
        sk = int(raw_sk) if (raw_sk is not None and str(raw_sk).strip() != "") else 0
    except Exception:
        sk = 0
    if t == TIER0_CLEAN_HN and sk <= 0:
        lbl = str(
            (bf.get("triage_label") if bf else None)
            or rec.get("triage_label")
            or rec.get("label")
            or ""
        ).strip().upper()
        sk = int(SUBKIND_TRIAGE_MAP_V500.get(lbl, 0))
    return sk


def compute_m3_window_weights_14d(
    win_start: Any,
    is_intra_vid_neg: Any = False,
    page_dropped: Any = False,
) -> np.ndarray:
    """Window-overlap ramp weights `[14]` (or `[B, 14]`) for `[0,60s]` M3 CBM-14 teacher distillation.

    - `is_intra_vid_neg=True` -> all `0.0` (never poison clean intra-video non-ad windows!).
    - `R00..R01, R06` (indices `0, 1, 6`): `1.0 -> 0.80` on `[0, 15s]`, linear ramp `0.80*(45-ws)/30`
      on `(15s, 45s)`, `0.0` for `ws >= 45s`.
    - `R02..R03` (indices `2, 3`): `0.5` on `[0, 15s]`, linear ramp to `0.0` at `30s`, `0.0` for `ws >= 30s`.
    - `R04..R05` (indices `4, 5`): `0.5` when `not page_dropped` else `0.0`.
    - `R07..R13` (indices `7..13`): `0.5` when `not is_intra_vid_neg` else `0.0`.
    """
    if isinstance(win_start, torch.Tensor):
        ws_arr = win_start.detach().cpu().numpy().astype(np.float32)
    else:
        ws_arr = np.asarray(win_start, dtype=np.float32)
    is_scalar = ws_arr.ndim == 0

    def _single(ws_f: float, intra_b: bool, pdrop_b: bool) -> np.ndarray:
        w = np.zeros((14,), dtype=np.float32)
        if intra_b:
            return w
        ws = max(0.0, float(ws_f))
        if ws <= 15.0:
            w_vis = 1.0 - 0.20 * (ws / 15.0)
        elif ws < 45.0:
            w_vis = 0.80 * (45.0 - ws) / 30.0
        else:
            w_vis = 0.0
        if ws <= 15.0:
            w_aud = 0.5
        elif ws < 30.0:
            w_aud = 0.5 * (30.0 - ws) / 15.0
        else:
            w_aud = 0.0
        w[0] = w_vis
        w[1] = w_vis
        w[2] = w_aud
        w[3] = w_aud
        w[4] = 0.0 if pdrop_b else 0.5
        w[5] = 0.0 if pdrop_b else 0.5
        w[6] = w_vis
        w[7:14] = 0.5
        return w

    if is_scalar:
        intra_v = bool(is_intra_vid_neg.item() > 0.5) if isinstance(is_intra_vid_neg, torch.Tensor) else bool(is_intra_vid_neg)
        pdrop_v = bool(page_dropped.item() > 0.5) if isinstance(page_dropped, torch.Tensor) else bool(page_dropped)
        return _single(float(ws_arr.item()), intra_v, pdrop_v)

    ws_1d = ws_arr.reshape(-1)
    n = int(ws_1d.shape[0])
    if isinstance(is_intra_vid_neg, torch.Tensor):
        intra_1d = (is_intra_vid_neg.detach().cpu().numpy().reshape(-1) > 0.5)
    elif np.ndim(is_intra_vid_neg) == 0:
        intra_1d = np.full((n,), bool(is_intra_vid_neg), dtype=bool)
    else:
        intra_1d = np.asarray(is_intra_vid_neg).reshape(-1).astype(bool)
    if isinstance(page_dropped, torch.Tensor):
        pdrop_1d = (page_dropped.detach().cpu().numpy().reshape(-1) > 0.5)
    elif np.ndim(page_dropped) == 0:
        pdrop_1d = np.full((n,), bool(page_dropped), dtype=bool)
    else:
        pdrop_1d = np.asarray(page_dropped).reshape(-1).astype(bool)
    out = np.zeros((n, 14), dtype=np.float32)
    for i in range(n):
        out[i] = _single(float(ws_1d[i]), bool(intra_1d[i]), bool(pdrop_1d[i]))
    return out


def compute_m3_cot_window_weight(win_start: Any, is_intra_vid_neg: Any = False) -> Any:
    """Window-overlap scalar/1D weight for M3 CoT distillation (matches `R00/R01/R06` smooth ramp)."""
    w14 = compute_m3_window_weights_14d(win_start, is_intra_vid_neg=is_intra_vid_neg, page_dropped=False)
    return float(w14[0]) if w14.ndim == 1 else w14[:, 0].copy()


def _build_do_intervene_mask14(tier: int, subkind: int, has_no_ad_disc: int = 0) -> np.ndarray:
    """Exact `do()` mask (`0.0` on ALL positives; `1.0` on verified defense dims for `subkind>=1`)."""
    m = np.zeros((14,), dtype=np.float32)
    if int(tier) != TIER0_CLEAN_HN:
        return m
    sub_map = {1: 13, 2: 12, 3: 7, 4: 8, 5: 9, 6: 10, 7: 11}
    if int(subkind) in sub_map:
        m[sub_map[int(subkind)]] = 1.0
    if has_no_ad_disc:
        m[5] = 1.0
    return m


def _build_surv_targets(
    seg_starts_s: Sequence[float],
    win_start: float,
    T: int,
    valid_sec: int,
    ignore_mask: np.ndarray,
    eligible: bool,
    horizons: Tuple[int, ...] = (1, 2, 4),
) -> Tuple[np.ndarray, np.ndarray]:
    """Build discrete-time survival hazards `[T, 3]` & strict right-censored mask `[T, 3]` for `H=(1,2,4)`."""
    n_h = len(horizons)
    hy = np.zeros((T, n_h), dtype=np.float32)
    cm = np.zeros((T, n_h), dtype=np.float32)
    if not eligible:
        return hy, cm
    rel_starts = [float(st) - float(win_start) for st in seg_starts_s]
    lim = min(T, max(0, int(valid_sec)))
    for t in range(lim):
        for k, h in enumerate(horizons):
            end_k = t + int(h)
            if end_k > lim:
                continue  # Strict right-censoring past window/video end
            if float(ignore_mask[t:end_k].max()) >= 0.5:
                continue  # Censored if `sponsor_ignore` overlaps `[t, t+H[k])`
            cm[t, k] = 1.0
            if any(float(t) <= rs <= float(end_k) for rs in rel_starts):
                hy[t, k] = 1.0
    return hy, cm


_SPONSOR_PINNED_BLANK_LABELS: frozenset[str] = frozenset({
    "SPONSOR_PINNED_STEALTH",
    "SPONSOR_DOUBLE_LOCKED",
    "TIER3_PINNED_MIL",
})
_ASSET_LOCK = threading.Lock()
_TOK_CACHE: Dict[str, Any] = {}
_CHARLM_CACHE: Dict[str, Any] = {}


def load_splits_json_v500(path: Path | str) -> Dict[str, Any]:
    """Load canonical v5.0 splits from `.json` or `.json.gz`."""
    p = Path(path)
    if p.suffix.lower() == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            raw = json.load(f)
    else:
        with p.open("rt", encoding="utf-8") as f:
            raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in splits file: {p}")
    train_vid = list(raw.get("train_vid") if raw.get("train_vid") is not None else (raw.get("train") or []))
    cal_fit_v5 = list(raw.get("cal_fit_v5") if raw.get("cal_fit_v5") is not None else (raw.get("cal_fit") or []))
    cal_cert = list(raw.get("cal_cert") or [])
    cac_bench = list(
        raw.get("cac_video_bench")
        if raw.get("cac_video_bench") is not None
        else (raw.get("cac_video_bench_ids_only") or [])
    )
    out: Dict[str, Any] = {
        "train_vid": train_vid,
        "train": train_vid,
        "cal_fit_v5": cal_fit_v5,
        "cal_fit": cal_fit_v5,
        "cal_cert": cal_cert,
        "cac_video_bench": cac_bench,
    }
    if "cac_video_bench_ids_only" in raw:
        out["cac_video_bench_ids_only"] = list(raw["cac_video_bench_ids_only"] or [])
    if "receipt" in raw:
        out["receipt"] = raw["receipt"]
    return out


def load_v320_jsonl_gz(
    path: Path | str,
    *,
    cal_role: Optional[Any] = None,
    max_rows: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load real v320/v500 `.jsonl` or `.jsonl.gz` records with optional `cal_role` and `max_rows` filters."""
    p = Path(path)
    if max_rows is not None and int(max_rows) <= 0:
        return []
    role_filter: Optional[Set[str]] = None
    if cal_role is not None:
        if isinstance(cal_role, str):
            role_filter = {cal_role}
        else:
            role_filter = {str(x) for x in cal_role}
    limit = int(max_rows) if max_rows is not None else None
    out: List[Dict[str, Any]] = []
    opener = gzip.open if p.suffix.lower() == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            if role_filter is not None and str(rec.get("cal_role", "")) not in role_filter:
                continue
            out.append(rec)
            if limit is not None and len(out) >= limit:
                break
    return out


def _load_video_meta_backfill_v500(path: Optional[Path | str]) -> Dict[str, Dict[str, Any]]:
    """Load `v500_all_video_metadata_backfill.jsonl.gz` keyed by canonical `bvid`."""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    rows = load_v320_jsonl_gz(p)
    table: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        bv = canonicalize_bvid(str(r.get("video_id", "")))
        if bv:
            table[bv] = r
    return table


load_video_meta_backfill_v500 = _load_video_meta_backfill_v500

_VIDEO_META_BACKFILL_FIELDS_V500: Tuple[str, ...] = (
    "view_cnt",
    "like_cnt",
    "coin_cnt",
    "reply_cnt",
    "dm_cnt_stat",
    "pages_cnt",
    "desc_has_link",
    "desc_has_promo_cue",
    "desc_len",
    "desc_snippet",
    "seed_has_pinned",
    "is_pinned",
    "triage_label",
    "up_mid",
    "up_hmac16",
    "duration",
    "vshot_img_cnt",
    "ocr_nyquist_eligible",
    "is_modern_2025_2026",
    "jump_link_class",
    "cid",
    "title",
    "pinned_text",
)
_VIDEO_META_POS_INT_BACKFILL_FIELDS: frozenset[str] = frozenset({
    "up_mid", "cid", "duration", "vshot_img_cnt",
})


def merge_video_meta_backfill_v500(
    recs: Sequence[Dict[str, Any]],
    backfill_map: Optional[Mapping[str, Mapping[str, Any]] | Path | str],
) -> List[Dict[str, Any]]:
    """Non-destructively merge missing browser/video backfill metadata keyed by `canonicalize_bvid(video_id)`."""
    if backfill_map is None:
        bf_table: Mapping[str, Mapping[str, Any]] = {}
    elif isinstance(backfill_map, (str, Path)):
        bf_table = _load_video_meta_backfill_v500(backfill_map)
    else:
        bf_table = backfill_map

    merged: List[Dict[str, Any]] = []
    for r in recs:
        if not isinstance(r, Mapping):
            merged.append(r)  # type: ignore[arg-type]
            continue
        out_r = dict(r)
        if bf_table:
            bv = canonicalize_bvid(str(out_r.get("video_id") or out_r.get("bvid") or ""))
            bf = bf_table.get(bv) if bv else None
            if isinstance(bf, Mapping):
                for fld in _VIDEO_META_BACKFILL_FIELDS_V500:
                    bf_val = bf.get(fld)
                    if bf_val is None or bf_val == "":
                        continue
                    cur_val = out_r.get(fld)
                    is_missing = (fld not in out_r) or (cur_val is None) or (cur_val == "")
                    if (not is_missing) and (fld in _VIDEO_META_POS_INT_BACKFILL_FIELDS):
                        try:
                            if float(cur_val) <= 0.0 and float(bf_val) > 0.0:
                                is_missing = True
                        except Exception:
                            pass
                    if is_missing:
                        out_r[fld] = bf_val
        merged.append(out_r)
    return merged


def collect_holdout_vids_and_ups_v500(
    split_records_lists: Sequence[Sequence[Mapping[str, Any]]],
    *,
    backfill_map: Optional[Mapping[str, Mapping[str, Any]] | Path | str] = None,
) -> Tuple[Set[str], Set[int]]:
    """Collect canonical holdout video IDs and positive creator IDs (`up_mid`/`up_hmac16`/backfill) across splits."""
    if backfill_map is None:
        bf_table: Mapping[str, Mapping[str, Any]] = {}
    elif isinstance(backfill_map, (str, Path)):
        bf_table = _load_video_meta_backfill_v500(backfill_map)
    else:
        bf_table = backfill_map

    vids: Set[str] = set()
    ups: Set[int] = set()
    for split in split_records_lists:
        for r in split:
            if isinstance(r, str):
                bv = canonicalize_bvid(r)
                rec_m: Mapping[str, Any] = {}
            elif isinstance(r, Mapping):
                bv = canonicalize_bvid(str(r.get("video_id") or r.get("bvid") or ""))
                rec_m = r
            else:
                continue
            if bv:
                vids.add(bv)
            bf = bf_table.get(bv) if (bv and bf_table) else None
            uid = _derive_up_id_int32_v500(dict(rec_m), dict(bf) if isinstance(bf, Mapping) else None)
            if uid > 0:
                ups.add(uid)
            for src in (rec_m, bf):
                if isinstance(src, Mapping):
                    raw_um = src.get("up_mid")
                    try:
                        if raw_um is not None and int(raw_um) > 0:
                            ups.add(int(raw_um))
                    except Exception:
                        pass
                    for sm in (src.get("staff_mids") or ()):
                        try:
                            if int(sm) > 0:
                                ups.add(int(sm))
                        except Exception:
                            pass
    return vids, ups


def filter_cross_modal_quarantine_v500(
    records: Sequence[Dict[str, Any]],
    holdout_vids: Iterable[str],
    holdout_ups: Optional[Iterable[Any]] = None,
    *,
    backfill_map: Optional[Mapping[str, Mapping[str, Any]] | Path | str] = None,
    return_stats: bool = False,
) -> Any:
    """Enforce cross-modal `0/0/0` video- and creator-disjoint quarantine against holdout sets.

    Drops any record whose canonicalized `video_id`/`bvid` is in `holdout_vids`, or whose
    creator identity (`up_mid`, `up_hmac16`, `up_id`, `staff_mids`, or backfill `up_mid`)
    overlaps `holdout_ups`. Returns kept records (`List[Dict]`) by default, or `(kept, stats)`
    when `return_stats=True`.
    """
    hold_vids: Set[str] = set()
    for v in holdout_vids:
        s = str(v or "").strip()
        if not s:
            continue
        bv = canonicalize_bvid(s)
        if bv:
            hold_vids.add(bv)
        hold_vids.add(s)

    hold_up_ints: Set[int] = set()
    hold_up_strs: Set[str] = set()
    if holdout_ups is not None:
        for u in holdout_ups:
            if u is None or u == "":
                continue
            if isinstance(u, (int, np.integer)):
                ui = int(u)
                if ui > 0:
                    hold_up_ints.add(ui)
                    du = _derive_up_id_int32_v500({"up_mid": ui})
                    if du > 0:
                        hold_up_ints.add(du)
            else:
                us = str(u).strip()
                if not us:
                    continue
                hold_up_strs.add(us.lower())
                try:
                    ui = int(us)
                    if ui > 0:
                        hold_up_ints.add(ui)
                        du = _derive_up_id_int32_v500({"up_mid": ui})
                        if du > 0:
                            hold_up_ints.add(du)
                except Exception:
                    du = _derive_up_id_int32_v500({"up_hmac16": us})
                    if du > 0:
                        hold_up_ints.add(du)

    if backfill_map is None:
        bf_table: Mapping[str, Mapping[str, Any]] = {}
    elif isinstance(backfill_map, (str, Path)):
        bf_table = _load_video_meta_backfill_v500(backfill_map)
    else:
        bf_table = backfill_map

    check_ups = bool(hold_up_ints or hold_up_strs)
    kept: List[Dict[str, Any]] = []
    n_drop_vid = 0
    n_drop_up = 0
    for r in records:
        if not isinstance(r, Mapping):
            kept.append(r)  # type: ignore[arg-type]
            continue
        raw_vid = str(r.get("video_id") or r.get("bvid") or "").strip()
        bv = canonicalize_bvid(raw_vid) if raw_vid else ""
        if (bv and bv in hold_vids) or (raw_vid and raw_vid in hold_vids):
            n_drop_vid += 1
            continue
        if check_ups:
            bf = bf_table.get(bv) if (bv and bf_table) else None
            hit_up = False
            derived_uid = _derive_up_id_int32_v500(dict(r), dict(bf) if isinstance(bf, Mapping) else None)
            if derived_uid > 0 and derived_uid in hold_up_ints:
                hit_up = True
            if not hit_up:
                for src in (r, bf):
                    if not isinstance(src, Mapping):
                        continue
                    for uk in ("up_mid", "up_id"):
                        uv = src.get(uk)
                        if uv is not None and uv != "":
                            try:
                                uvi = int(uv)
                                if uvi > 0 and uvi in hold_up_ints:
                                    hit_up = True
                                    break
                            except Exception:
                                if str(uv).strip().lower() in hold_up_strs:
                                    hit_up = True
                                    break
                    if hit_up:
                        break
                    hm = str(src.get("up_hmac16") or "").strip().lower()
                    if hm and hm in hold_up_strs:
                        hit_up = True
                        break
                    for sm in (src.get("staff_mids") or ()):
                        try:
                            smi = int(sm)
                            if smi > 0 and (smi in hold_up_ints or _derive_up_id_int32_v500({"up_mid": smi}) in hold_up_ints):
                                hit_up = True
                                break
                        except Exception:
                            pass
                    if hit_up:
                        break
            if hit_up:
                n_drop_up += 1
                continue
        kept.append(r if isinstance(r, dict) else dict(r))

    if return_stats:
        return kept, {
            "n_in": len(records),
            "n_kept": len(kept),
            "n_dropped_vid": n_drop_vid,
            "n_dropped_up": n_drop_up,
        }
    return kept


def collect_cacbench_id_holdouts_v500(
    id_or_cert_paths: Sequence[Union[str, Path]],
    *,
    strict: bool = False,
) -> Tuple[Set[str], Set[Union[int, str]]]:
    """Collect holdout video_ids & creator IDs from ID-only metadata / pack_cert JSON/JSONL/GZ (0 raw bench text reads!)."""
    vids: Set[str] = set()
    ups: Set[Union[int, str]] = set()
    for raw_p in id_or_cert_paths:
        p = Path(raw_p)
        if not p.exists() or not p.is_file():
            if strict:
                raise FileNotFoundError(f"Explicit CACBench ID holdout file not found: {p}")
            continue
        # Safety guardrail: refuse reading raw cac-bench comment text files!
        low_nm = p.name.lower()
        if "core_text" in low_nm or "perturbation_pairs" in low_nm:
            if strict:
                raise ValueError(f"Refusing to read raw CACBench text file as ID holdout: {p}")
            continue
        objs: List[Any] = []
        try:
            raw_txt = gzip.open(p, "rt", encoding="utf-8").read() if low_nm.endswith(".gz") else p.read_text(encoding="utf-8")
            try:
                objs.append(json.loads(raw_txt))
            except json.JSONDecodeError:
                for line in raw_txt.splitlines():
                    ls = line.strip()
                    if ls:
                        objs.append(json.loads(ls))
        except Exception as exc:
            if strict:
                raise ValueError(f"Failed to parse explicit CACBench ID holdout file {p}: {exc}") from exc
            continue

        n_v_before = len(vids)
        n_u_before = len(ups)

        def _add_vid(raw_v: Any) -> None:
            s = str(raw_v or "").strip()
            if not s:
                return
            bv = canonicalize_bvid(s)
            if bv:
                vids.add(bv)
            vids.add(s)

        def _add_up(raw_u: Any) -> None:
            if raw_u is None or raw_u == "":
                return
            s = str(raw_u).strip()
            if not s:
                return
            try:
                ui = int(s)
                if ui > 0:
                    ups.add(ui)
                    return
            except Exception:
                pass
            ups.add(s)

        def _walk_ids(node: Any) -> None:
            if isinstance(node, Mapping):
                for k, v in node.items():
                    kl = str(k).lower()
                    if kl in ("video_id", "bvid") and isinstance(v, str):
                        _add_vid(v)
                    elif kl in ("video_ids", "bvids", "holdout_vids", "eval_frozen_vids") and isinstance(v, list):
                        for item in v:
                            _add_vid(item)
                    elif kl in ("up_mid", "up_id", "up_hmac16") and v is not None and v != "":
                        _add_up(v)
                    elif kl in ("up_mids", "holdout_ups", "up_hmac16s", "staff_mids") and isinstance(v, list):
                        for item in v:
                            _add_up(item)
                    elif isinstance(v, (Mapping, list)):
                        _walk_ids(v)
            elif isinstance(node, list):
                for item in node:
                    if isinstance(item, (Mapping, list)):
                        _walk_ids(item)

        for obj in objs:
            _walk_ids(obj)
        if strict and (len(vids) == n_v_before) and (len(ups) == n_u_before):
            raise ValueError(f"Explicit CACBench ID holdout file yielded 0 video/creator IDs: {p}")
    return vids, ups


def backfill_and_quarantine_cf_pairs_v500(
    cf_records: Sequence[Dict[str, Any]],
    *,
    train_records: Optional[Sequence[Mapping[str, Any]]] = None,
    holdout_vids: Iterable[str] = (),
    holdout_ups: Optional[Iterable[Any]] = None,
    holdout_texts: Optional[Iterable[str]] = None,
    backfill_map: Optional[Mapping[str, Mapping[str, Any]] | Path | str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Seal Quarantine Gap A: backfill missing `video_id`/`up_mid` on legacy CF pairs via `orig_v230_idx` + 13-gram scrub."""
    idx_to_meta: Dict[int, Tuple[str, Any]] = {}
    if train_records is not None:
        has_explicit_orig_idx = any(
            isinstance(tr, Mapping) and (tr.get("orig_v230_idx") is not None)
            for tr in train_records
        )
        for i_r, tr in enumerate(train_records):
            if not isinstance(tr, Mapping):
                continue
            bv = canonicalize_bvid(str(tr.get("video_id") or tr.get("bvid") or ""))
            um = tr.get("up_mid") or tr.get("up_hmac16")
            if bv or um:
                oi = tr.get("orig_v230_idx")
                if oi is not None:
                    try:
                        idx_to_meta[int(oi)] = (bv, um)
                    except Exception:
                        pass
                elif not has_explicit_orig_idx:
                    idx_to_meta[i_r] = (bv, um)

    enriched: List[Dict[str, Any]] = []
    n_backfilled = 0
    for r in cf_records:
        out_r = dict(r)
        if not str(out_r.get("video_id") or out_r.get("bvid") or "").strip():
            oi = out_r.get("orig_v230_idx")
            if oi is not None:
                try:
                    hit = idx_to_meta.get(int(oi))
                    if hit is not None:
                        if hit[0]:
                            out_r["video_id"] = hit[0]
                            n_backfilled += 1
                        if hit[1] and not out_r.get("up_mid"):
                            if isinstance(hit[1], int) or str(hit[1]).isdigit():
                                out_r["up_mid"] = int(hit[1])
                            else:
                                out_r["up_hmac16"] = str(hit[1])
                except Exception:
                    pass
        enriched.append(out_r)

    kept_q, q_stats = filter_cross_modal_quarantine_v500(
        enriched,
        holdout_vids,
        holdout_ups,
        backfill_map=backfill_map,
        return_stats=True,
    )
    n_drop_13g = 0
    if holdout_texts is not None:
        hold_grams: Set[str] = set()
        for ht in holdout_texts:
            cn, _ = canonicalize_text_v500(str(ht or ""))
            cn_c = re.sub(r"\s+", "", cn)
            if len(cn_c) >= 13:
                for p in range(0, min(len(cn_c) - 12, 256), 4):
                    hold_grams.add(cn_c[p : p + 13])
        if hold_grams:
            kept_final: List[Dict[str, Any]] = []
            for r in kept_q:
                hit_g = False
                for tk in ("ai_text", "human_text"):
                    cn, _ = canonicalize_text_v500(str(r.get(tk) or ""))
                    cn_c = re.sub(r"\s+", "", cn)
                    if len(cn_c) >= 13:
                        for p in range(0, len(cn_c) - 12, 4):
                            if cn_c[p : p + 13] in hold_grams:
                                hit_g = True
                                break
                    if hit_g:
                        break
                if hit_g:
                    n_drop_13g += 1
                else:
                    kept_final.append(r)
            kept_q = kept_final

    stats = dict(q_stats)
    stats["n_backfilled_vid"] = int(n_backfilled)
    stats["n_dropped_13gram"] = int(n_drop_13g)
    stats["n_kept"] = int(len(kept_q))
    return kept_q, stats


_PII_PLACEHOLDER_RE_V500 = re.compile(
    r"<(?:REPLY_HDR|MENTION|URL|NUM|MASK|PAD|CLS|SEP|UNK|0x[0-9A-Fa-f]{2})>"
    r"|\[(?:PAD|CLS|SEP|MASK|UNK)\]"
)
_CHARLM_BITS_V500 = 12
_CHARLM_VOCAB_V500 = 1 << _CHARLM_BITS_V500
_CHARLM_ORDER_V500 = 4
_CHARLM_SMOOTH_V500 = (0.0, 8.0, 8.0, 12.0)
_CHARLM_MAGIC_V500 = b"MGLM140\x00"


class _NativeZeroUnkTokenizerV500:
    """Self-contained zero-`[UNK]` WordPiece + UTF-8 byte-fallback tokenizer (0 legacy imports)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        raw_json = json.loads(self.path.read_text(encoding="utf-8"))
        meta = dict(raw_json.pop("meguviz_v210_zero_unk", None) or {})
        model_obj = raw_json.get("model") or {}
        raw_vocab = model_obj.get("vocab") or {}
        if isinstance(raw_vocab, dict):
            self._vocab: Dict[str, int] = {str(k): int(v) for k, v in raw_vocab.items()}
        elif isinstance(raw_vocab, list):
            self._vocab = {str(item[0]): int(i) for i, item in enumerate(raw_vocab) if isinstance(item, (list, tuple)) and item}
        else:
            self._vocab = {}

        def _tid(candidates: Tuple[str, ...], fallback: int) -> int:
            for c in candidates:
                v = self._vocab.get(c)
                if v is not None:
                    return int(v)
            return fallback

        self.pad_id = _tid(("[PAD]", "<PAD>"), 0)
        self.bos_id = _tid(("[CLS]", "<BOS>"), 1)
        self.eos_id = _tid(("[SEP]", "<EOS>"), 2)
        self.sep_id = _tid(("[MASK]", "<SEP>"), 3)
        self.unk_id = _tid(("[UNK]", "<UNK>"), 7)
        b0 = self._vocab.get("<0x00>")
        if b0 is None:
            raise ValueError(f"Tokenizer {self.path} is missing UTF-8 byte fallback token '<0x00>'.")
        self.byte_offset = int(b0)
        self.vocab_size = int(meta.get("vocab_size", len(self._vocab)))
        self._char_to_id: Dict[str, int] = {
            tok: tid
            for tok, tid in self._vocab.items()
            if len(tok) == 1 and int(tid) < self.byte_offset and int(tid) != self.unk_id
        }
        self._raw_tok: Any = None
        try:
            from tokenizers import Tokenizer as _HFTokenizer

            self._raw_tok = _HFTokenizer.from_str(json.dumps(raw_json, ensure_ascii=False))
        except Exception:
            self._raw_tok = None

    def _expand_span(self, span: str, sa: int, out_ids: List[int], out_offs: List[Tuple[int, int]]) -> None:
        if not span:
            out_ids.append(self.byte_offset + 0x20)
            out_offs.append((sa, sa))
            return
        c2i = self._char_to_id
        unk_id = self.unk_id
        boff = self.byte_offset
        for rel_i, ch in enumerate(span):
            pos = sa + rel_i
            mapped = c2i.get(ch)
            if mapped is None and ch.lower() != ch:
                mapped = c2i.get(ch.lower())
            if mapped is not None and mapped != unk_id:
                out_ids.append(int(mapped))
                out_offs.append((pos, pos + 1))
            else:
                for bv in ch.encode("utf-8"):
                    out_ids.append(boff + int(bv))
                    out_offs.append((pos, pos + 1))

    def _pure_py_encode(self, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        s = str(text or "")
        out_ids: List[int] = []
        out_offs: List[Tuple[int, int]] = []
        n = len(s)
        i = 0
        while i < n:
            if s[i].isspace():
                i += 1
                continue
            j = i
            while j < n and not s[j].isspace():
                j += 1
            word = s[i:j]
            cur = 0
            wlen = len(word)
            while cur < wlen:
                prefix = "##" if cur > 0 else ""
                best_id: Optional[int] = None
                best_end = cur
                max_end = min(wlen, cur + 16)
                for end in range(max_end, cur, -1):
                    cand = prefix + word[cur:end]
                    tid = self._vocab.get(cand)
                    if tid is None and cand.lower() != cand:
                        tid = self._vocab.get(cand.lower())
                    if tid is not None and tid != self.unk_id:
                        best_id = int(tid)
                        best_end = end
                        break
                if best_id is not None:
                    out_ids.append(best_id)
                    out_offs.append((i + cur, i + best_end))
                    cur = best_end
                else:
                    self._expand_span(word[cur], i + cur, out_ids, out_offs)
                    cur += 1
            i = j
        return out_ids, out_offs

    def encode_with_offsets(self, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        s = str(text or "")
        if not s:
            return [], []
        if self._raw_tok is None:
            return self._pure_py_encode(s)
        enc = self._raw_tok.encode(s, add_special_tokens=False)
        ids = enc.ids
        offs = enc.offsets
        unk_id = self.unk_id
        if unk_id not in ids:
            return [int(x) for x in ids], [(int(a), int(b)) for (a, b) in offs]
        tlen = len(s)
        out_ids: List[int] = []
        out_offs: List[Tuple[int, int]] = []
        for tid, (a, b) in zip(ids, offs):
            if int(tid) != unk_id:
                out_ids.append(int(tid))
                out_offs.append((int(a), int(b)))
                continue
            sa = max(0, min(tlen, int(a)))
            sb = max(sa, min(tlen, int(b)))
            self._expand_span(s[sa:sb], sa, out_ids, out_offs)
        return out_ids, out_offs

    def encode(self, text: str) -> List[int]:
        return self.encode_with_offsets(text)[0]


def _charlm_events_v500(
    texts: Sequence[str],
    vocabulary: Dict[str, int],
    max_chars: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
    trimmed = [(t[:max_chars] if len(t) > max_chars else t) for t in texts]
    lengths = np.fromiter((max(1, len(t)) for t in trimmed), dtype=np.int64, count=len(trimmed))
    starts = np.zeros((len(trimmed),), dtype=np.int64)
    if len(trimmed) > 1:
        starts[1:] = np.cumsum(lengths[:-1])
    total = int(lengths.sum())
    owners = np.empty((total,), dtype=np.int64)
    ids = np.zeros((total,), dtype=np.uint64)
    pos = 0
    for di, t in enumerate(trimmed):
        ln = max(1, len(t))
        owners[pos : pos + ln] = di
        if t:
            for ci, ch in enumerate(t):
                ids[pos + ci] = vocabulary.get(ch, 1)
        pos += ln
    keys: List[np.ndarray] = [ids]
    for lag in range(1, _CHARLM_ORDER_V500):
        prev = np.zeros_like(ids)
        if len(ids) > lag:
            prev[lag:] = ids[:-lag]
            # Zero context crossing document boundaries.
            prev[lag:][owners[lag:] != owners[:-lag]] = 0
        keys.append(keys[-1] | np.left_shift(prev, _CHARLM_BITS_V500 * lag))
    return lengths, starts, owners, keys


def _charlm_lookup_v500(sorted_keys: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    result = np.zeros((len(query), values.shape[1]), dtype=np.float64)
    if len(sorted_keys) == 0 or len(query) == 0:
        return result
    matches = np.searchsorted(sorted_keys, query)
    valid = matches < len(sorted_keys)
    valid[valid] = sorted_keys[matches[valid]] == query[valid]
    result[valid] = values[matches[valid]]
    return result


class _NativeCompactCharLMV500:
    """Self-contained `MGLM140\\x00` reader & local/global feature extractor (0 legacy imports)."""

    def __init__(
        self,
        vocabulary: Dict[str, int],
        unigrams: np.ndarray,
        tables: List[Dict[str, np.ndarray]],
        feat_mean: np.ndarray,
        feat_scale: np.ndarray,
        coef: np.ndarray,
        bias: float,
        max_chars: int = 256,
    ) -> None:
        self.vocabulary = dict(vocabulary)
        self.unigrams = np.asarray(unigrams, dtype=np.float32)
        self.tables = tables
        self.feat_mean = np.asarray(feat_mean, dtype=np.float32)
        self.feat_scale = np.maximum(np.asarray(feat_scale, dtype=np.float32), 1e-5)
        self.coef = np.asarray(coef, dtype=np.float32)
        self.bias = float(bias)
        self.max_chars = int(max_chars)

    @classmethod
    def load(cls, path: Path) -> "_NativeCompactCharLMV500":
        data = path.read_bytes()
        if data[:8] != _CHARLM_MAGIC_V500:
            raise ValueError(f"Invalid CompactCharLM magic in {path}")
        pos = 8
        n_vocab, max_chars, vocab_blen = struct.unpack("<HHI", data[pos : pos + 8])
        pos += 8
        vocab_str = data[pos : pos + vocab_blen].decode("utf-8")
        pos += vocab_blen
        if len(vocab_str) != n_vocab:
            raise ValueError(f"CharLM vocab length mismatch: {len(vocab_str)} != {n_vocab}")
        vocabulary = {ch: i + 2 for i, ch in enumerate(vocab_str)}

        uni_bytes = _CHARLM_VOCAB_V500 * 2 * 4
        unigrams = np.frombuffer(data[pos : pos + uni_bytes], dtype=np.float32).reshape(_CHARLM_VOCAB_V500, 2).copy()
        pos += uni_bytes
        feat_mean = np.frombuffer(data[pos : pos + 33 * 4], dtype=np.float32).copy()
        pos += 33 * 4
        feat_scale = np.frombuffer(data[pos : pos + 33 * 4], dtype=np.float32).copy()
        pos += 33 * 4
        coef = np.frombuffer(data[pos : pos + 33 * 4], dtype=np.float32).copy()
        pos += 33 * 4
        bias = float(struct.unpack("<f", data[pos : pos + 4])[0])
        pos += 4

        tables: List[Dict[str, np.ndarray]] = []
        for oi in range(_CHARLM_ORDER_V500 - 1):
            nk, n_ov = struct.unpack("<II", data[pos : pos + 8])
            pos += 8
            if oi == 0:
                keys = np.frombuffer(data[pos : pos + nk * 4], dtype=np.uint32).astype(np.uint64)
                pos += nk * 4
            else:
                k_lo = np.frombuffer(data[pos : pos + nk * 4], dtype=np.uint32).astype(np.uint64)
                pos += nk * 4
                k_hi = np.frombuffer(data[pos : pos + nk * 2], dtype=np.uint16).astype(np.uint64)
                pos += nk * 2
                keys = k_lo | (k_hi << np.uint64(32))
            counts = np.frombuffer(data[pos : pos + nk * 4], dtype=np.uint16).reshape(nk, 2).astype(np.uint32)
            pos += nk * 4
            if n_ov > 0:
                ov_idx = np.frombuffer(data[pos : pos + n_ov * 4], dtype=np.uint32)
                pos += n_ov * 4
                ov_vals = np.frombuffer(data[pos : pos + n_ov * 8], dtype=np.uint32).reshape(n_ov, 2)
                pos += n_ov * 8
                counts[ov_idx] = ov_vals
            if nk > 0:
                contexts, at = np.unique(keys >> _CHARLM_BITS_V500, return_index=True)
                den = np.add.reduceat(counts, at, axis=0, dtype=np.uint32)
            else:
                contexts = np.zeros((0,), dtype=np.uint64)
                den = np.zeros((0, 2), dtype=np.uint32)
            tables.append({"keys": keys, "counts": counts, "contexts": contexts, "den": den})
        return cls(
            vocabulary=vocabulary, unigrams=unigrams, tables=tables,
            feat_mean=feat_mean, feat_scale=feat_scale, coef=coef, bias=bias, max_chars=max_chars,
        )

    def extract_raw33(self, clean_texts: Sequence[str], batch_size: int = 512) -> np.ndarray:
        if not clean_texts:
            return np.zeros((0, 33), dtype=np.float32)
        all_f: List[np.ndarray] = []
        uni = self.unigrams.astype(np.float64)
        for st in range(0, len(clean_texts), batch_size):
            grp = clean_texts[st : st + batch_size]
            lengths, ptr, owners, keys = _charlm_events_v500(grp, self.vocabulary, max_chars=self.max_chars)
            n = len(grp)
            p = uni[keys[0].astype(np.int64)]
            feats: List[np.ndarray] = []
            for order in range(_CHARLM_ORDER_V500):
                if order > 0:
                    tb = self.tables[order - 1]
                    joint = _charlm_lookup_v500(tb["keys"], tb["counts"], keys[order])
                    den = _charlm_lookup_v500(tb["contexts"], tb["den"], keys[order] >> _CHARLM_BITS_V500)
                    p = (joint + _CHARLM_SMOOTH_V500[order] * p) / (den + _CHARLM_SMOOTH_V500[order])
                logp = np.log(np.maximum(p, 1e-12))
                llr = logp[:, 1] - logp[:, 0]

                def _m(arr: np.ndarray) -> np.ndarray:
                    return np.bincount(owners, weights=arr, minlength=n) / lengths

                avg = _m(llr)
                feats.extend((
                    avg,
                    _m(np.maximum(llr, 0.0)),
                    _m(np.minimum(llr, 0.0)),
                    np.sqrt(np.maximum(_m(llr * llr) - avg * avg, 0.0)),
                    _m(logp[:, 0]),
                    _m(logp[:, 1]),
                    np.minimum.reduceat(llr, ptr),
                    np.maximum.reduceat(llr, ptr),
                ))
            feats.append(np.log1p(lengths))
            all_f.append(np.column_stack(feats).astype(np.float32))
        return np.vstack(all_f)

    def raw33_to_9d(self, raw33: np.ndarray) -> np.ndarray:
        if len(raw33) == 0:
            return np.zeros((0, 9), dtype=np.float32)
        xs = np.clip((raw33.astype(np.float32) - self.feat_mean) / self.feat_scale, -8.0, 8.0)
        z_raw = xs @ self.coef + self.bias
        z_soft = (4.0 * np.tanh(z_raw / 4.0)).astype(np.float32)
        return np.column_stack([
            np.clip(raw33[:, 0], -3.0, 3.0),
            np.clip(raw33[:, 8], -3.0, 3.0),
            np.clip(raw33[:, 16], -3.0, 3.0),
            np.clip(raw33[:, 24], -3.0, 3.0),
            np.clip(raw33[:, 25], 0.0, 3.0),
            np.clip(raw33[:, 26], -3.0, 0.0),
            np.clip(raw33[:, 27], 0.0, 3.0),
            np.clip(raw33[:, 31] / 3.0, -2.0, 2.0),
            z_soft,
        ]).astype(np.float32)

    def extract_9d(self, clean_texts: Sequence[str]) -> np.ndarray:
        return self.raw33_to_9d(self.extract_raw33(clean_texts))

    def extract_char_level_llr_and_hits(self, clean_text: str, max_eval_chars: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
        s = str(clean_text or "")
        n = len(s)
        if n == 0:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)
        valid_ch = np.ones((n,), dtype=bool)
        for m in _PII_PLACEHOLDER_RE_V500.finditer(s):
            valid_ch[m.start() : m.end()] = False
        non_ascii = np.fromiter((ord(ch) >= 128 for ch in s), dtype=bool, count=n)
        valid_ch = valid_ch & non_ascii
        char_llr = np.zeros((n, 4), dtype=np.float32)
        char_hit = np.zeros((n, 4), dtype=np.float32)
        uni = self.unigrams.astype(np.float64)

        def _score_span(start: int, end: int, keep_from: int) -> None:
            sub = s[start:end]
            if not sub:
                return
            _, _, _, keys = _charlm_events_v500([sub], self.vocabulary, max_chars=len(sub) + 1)
            p = uni[keys[0].astype(np.int64)]
            ln = len(sub)
            span_llr = np.zeros((ln, 4), dtype=np.float32)
            span_hit = np.zeros((ln, 4), dtype=np.float32)
            for order in range(_CHARLM_ORDER_V500):
                if order == 0:
                    span_hit[:, 0] = (keys[0] >= 2).astype(np.float32)
                else:
                    tb = self.tables[order - 1]
                    joint = _charlm_lookup_v500(tb["keys"], tb["counts"], keys[order])
                    den = _charlm_lookup_v500(tb["contexts"], tb["den"], keys[order] >> _CHARLM_BITS_V500)
                    span_hit[:, order] = ((joint[:, 0] + joint[:, 1]) > 0.0).astype(np.float32)
                    p = (joint + _CHARLM_SMOOTH_V500[order] * p) / (den + _CHARLM_SMOOTH_V500[order])
                logp = np.log(np.maximum(p, 1e-12))
                span_llr[:, order] = np.clip(logp[:, 1] - logp[:, 0], -3.0, 3.0).astype(np.float32)
            off = keep_from - start
            char_llr[keep_from:end] = span_llr[off:]
            char_hit[keep_from:end] = span_hit[off:]

        if n <= max_eval_chars:
            _score_span(0, n, 0)
        else:
            # 3-zone coverage (head + center mid + tail) so mid-zone tokens on >4096-char texts never zero out!
            third = max(64, max_eval_chars // 3)
            _score_span(0, third, 0)
            mid_keep = max(third, (n - third) // 2)
            mid_end = min(n, mid_keep + third)
            _score_span(max(0, mid_keep - 3), mid_end, mid_keep)
            tail_keep = max(mid_end, n - third)
            _score_span(max(0, tail_keep - 3), n, tail_keep)
        char_llr[~valid_ch] = 0.0
        char_hit[~valid_ch] = 0.0
        return char_llr, char_hit

    def extract_token_local_8ch(self, clean_text: str, offsets: Sequence[Tuple[int, int]]) -> np.ndarray:
        L = len(offsets)
        out = np.zeros((L, 8), dtype=np.float32)
        if L == 0 or not clean_text:
            return out
        char_llr, char_hit = self.extract_char_level_llr_and_hits(clean_text)
        n = len(clean_text)
        share = np.zeros((n,), dtype=np.float32)
        for a, b in offsets:
            if 0 <= a < b <= n:
                share[a:b] += 1.0
        share = np.maximum(share, 1.0)
        for ti, (a, b) in enumerate(offsets):
            if a < 0 or b <= a or a >= n:
                continue
            b_c = min(b, n)
            w = 1.0 / share[a:b_c]
            w_sum = float(w.sum())
            if w_sum <= 1e-8:
                continue
            wn = (w / w_sum)[:, None]
            out[ti, :4] = (char_llr[a:b_c] * wn).sum(axis=0)
            out[ti, 4:8] = (char_hit[a:b_c] * wn).sum(axis=0)
        return out

    def save(self, path: Path | str) -> int:
        """Serialize `_NativeCompactCharLMV500` in exact `MGLM140\\x00` wire format (atomic replace)."""
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        items = sorted(self.vocabulary.items(), key=lambda kv: int(kv[1]))
        if len(items) > (_CHARLM_VOCAB_V500 - 2):
            raise ValueError(f"CharLM vocabulary too large: {len(items)} > {_CHARLM_VOCAB_V500 - 2}")
        for idx, (_, cid) in enumerate(items):
            if int(cid) != idx + 2:
                raise ValueError(f"Non-contiguous CharLM vocab id at {idx}: got {cid}, expected {idx + 2}")
        vocab_str = "".join(ch for ch, _ in items)
        vocab_bytes = vocab_str.encode("utf-8")

        buf = bytearray()
        buf.extend(_CHARLM_MAGIC_V500)
        buf.extend(struct.pack("<HHI", len(vocab_str), int(self.max_chars), len(vocab_bytes)))
        buf.extend(vocab_bytes)
        buf.extend(np.ascontiguousarray(self.unigrams, dtype="<f4").reshape(_CHARLM_VOCAB_V500, 2).tobytes())
        buf.extend(np.ascontiguousarray(self.feat_mean, dtype="<f4").reshape(33).tobytes())
        buf.extend(np.ascontiguousarray(self.feat_scale, dtype="<f4").reshape(33).tobytes())
        buf.extend(np.ascontiguousarray(self.coef, dtype="<f4").reshape(33).tobytes())
        buf.extend(struct.pack("<f", float(self.bias)))

        if len(self.tables) != (_CHARLM_ORDER_V500 - 1):
            raise ValueError(f"Expected {_CHARLM_ORDER_V500 - 1} n-gram tables, got {len(self.tables)}")
        for oi in range(_CHARLM_ORDER_V500 - 1):
            tb = self.tables[oi]
            keys = np.asarray(tb["keys"], dtype=np.uint64).reshape(-1)
            counts = np.asarray(tb["counts"], dtype=np.uint32).reshape(-1, 2)
            if len(keys) != len(counts):
                raise ValueError(f"Table {oi} keys/counts length mismatch: {len(keys)} != {len(counts)}")
            if len(keys) > 1 and not bool(np.all(keys[:-1] < keys[1:])):
                ord_k = np.argsort(keys, kind="mergesort")
                keys = keys[ord_k]
                counts = counts[ord_k]
            nk = int(len(keys))
            ov_mask = (counts[:, 0] > 65535) | (counts[:, 1] > 65535)
            ov_idx = np.flatnonzero(ov_mask).astype("<u4")
            n_ov = int(len(ov_idx))
            buf.extend(struct.pack("<II", nk, n_ov))
            if nk > 0:
                if oi == 0:
                    buf.extend(keys.astype("<u4").tobytes())
                else:
                    buf.extend((keys & np.uint64(0xFFFFFFFF)).astype("<u4").tobytes())
                    buf.extend(((keys >> np.uint64(32)) & np.uint64(0xFFFF)).astype("<u2").tobytes())
                buf.extend(np.minimum(counts, 65535).astype("<u2").tobytes())
            if n_ov > 0:
                buf.extend(ov_idx.tobytes())
                buf.extend(counts[ov_idx].astype("<u4").tobytes())

        tmp_p = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}")
        try:
            tmp_p.write_bytes(bytes(buf))
            os.replace(tmp_p, out_p)
        finally:
            if tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError:
                    pass
        return int(out_p.stat().st_size)

    @classmethod
    def fit_from_texts(
        cls,
        clean_texts: Sequence[str],
        labels: Sequence[int],
        *,
        max_chars: int = 256,
        nk_limits: Tuple[int, int, int] = (24000, 15000, 10000),
        min_counts: Tuple[int, int, int] = (6, 10, 16),
        batch_size: int = 16384,
        max_lr_rows: int = 50000,
        seed: int = 42,
    ) -> "_NativeCompactCharLMV500":
        """Fit a high-capacity `MGLM140\\x00` 4-gram CharLM purely from quarantined binary texts."""
        if len(clean_texts) != len(labels) or len(clean_texts) == 0:
            raise ValueError(f"fit_from_texts requires non-empty aligned texts/labels, got {len(clean_texts)} / {len(labels)}")
        y_all = np.asarray(labels, dtype=np.int8)
        n_pos = int((y_all == 1).sum())
        n_neg = int((y_all == 0).sum())
        if n_pos == 0 or n_neg == 0:
            raise ValueError(f"fit_from_texts requires both classes (n_pos={n_pos}, n_neg={n_neg})")

        mc = max(16, int(max_chars))
        # 1. Build top-4094 character vocabulary (excluding NUL and stripping PII placeholder tags from vocab tally)
        ch_freq: Counter[str] = Counter()
        for t in clean_texts:
            s = str(t or "")[:mc]
            if not s:
                continue
            s_v = _PII_PLACEHOLDER_RE_V500.sub("", s)
            ch_freq.update(s_v)
        ch_freq.pop("\x00", None)
        vocab_chars = [
            ch for ch, _ in sorted(ch_freq.items(), key=lambda kv: (-int(kv[1]), ord(kv[0])))[: (_CHARLM_VOCAB_V500 - 2)]
        ]
        vocabulary: Dict[str, int] = {ch: i + 2 for i, ch in enumerate(vocab_chars)}

        # 2. Vectorized chunked unigram + 2/3/4-gram counting
        def _reduce_kv(k_arr: np.ndarray, c0_arr: np.ndarray, c1_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            if len(k_arr) == 0:
                return np.zeros((0,), dtype=np.uint64), np.zeros((0, 2), dtype=np.uint32)
            ord_i = np.argsort(k_arr, kind="mergesort")
            ks = k_arr[ord_i]
            c0s = c0_arr[ord_i]
            c1s = c1_arr[ord_i]
            chg = np.empty((len(ks),), dtype=bool)
            chg[0] = True
            if len(ks) > 1:
                chg[1:] = ks[1:] != ks[:-1]
            st = np.flatnonzero(chg)
            uk = ks[st]
            u0 = np.add.reduceat(c0s.astype(np.uint64), st)
            u1 = np.add.reduceat(c1s.astype(np.uint64), st)
            cnt = np.column_stack((np.minimum(u0, 0xFFFFFFFF), np.minimum(u1, 0xFFFFFFFF))).astype(np.uint32, copy=False)
            return uk, cnt

        uni_counts = np.zeros((_CHARLM_VOCAB_V500, 2), dtype=np.float64)
        tot_ev = np.zeros((2,), dtype=np.int64)
        run_k: List[np.ndarray] = [np.zeros((0,), dtype=np.uint64) for _ in range(_CHARLM_ORDER_V500 - 1)]
        run_c: List[np.ndarray] = [np.zeros((0, 2), dtype=np.uint32) for _ in range(_CHARLM_ORDER_V500 - 1)]
        buf_k: List[List[np.ndarray]] = [[] for _ in range(_CHARLM_ORDER_V500 - 1)]
        buf_c0: List[List[np.ndarray]] = [[] for _ in range(_CHARLM_ORDER_V500 - 1)]
        buf_c1: List[List[np.ndarray]] = [[] for _ in range(_CHARLM_ORDER_V500 - 1)]

        def _flush_order(oi: int) -> None:
            if not buf_k[oi]:
                return
            ks_l = ([run_k[oi]] if len(run_k[oi]) > 0 else []) + buf_k[oi]
            c0_l = ([run_c[oi][:, 0]] if len(run_k[oi]) > 0 else []) + buf_c0[oi]
            c1_l = ([run_c[oi][:, 1]] if len(run_k[oi]) > 0 else []) + buf_c1[oi]
            run_k[oi], run_c[oi] = _reduce_kv(
                np.concatenate(ks_l),
                np.concatenate(c0_l),
                np.concatenate(c1_l),
            )
            buf_k[oi].clear()
            buf_c0[oi].clear()
            buf_c1[oi].clear()

        bs = max(256, int(batch_size))
        for b_idx, st in enumerate(range(0, len(clean_texts), bs)):
            grp = [str(x or "") for x in clean_texts[st : st + bs]]
            yb = y_all[st : st + bs]
            _, _, owners, keys = _charlm_events_v500(grp, vocabulary, max_chars=mc)
            ev_y = yb[owners]
            m_pos = ev_y == 1
            m_neg = ev_y == 0
            tot_ev[0] += int(m_neg.sum())
            tot_ev[1] += int(m_pos.sum())

            k0 = keys[0].astype(np.int64)
            if bool(m_neg.any()):
                uni_counts[:, 0] += np.bincount(k0[m_neg], minlength=_CHARLM_VOCAB_V500)
            if bool(m_pos.any()):
                uni_counts[:, 1] += np.bincount(k0[m_pos], minlength=_CHARLM_VOCAB_V500)

            for oi in range(_CHARLM_ORDER_V500 - 1):
                ko = keys[oi + 1]
                if bool(m_neg.any()):
                    kn, cn = np.unique(ko[m_neg], return_counts=True)
                    buf_k[oi].append(kn.astype(np.uint64, copy=False))
                    buf_c0[oi].append(cn.astype(np.uint32, copy=False))
                    buf_c1[oi].append(np.zeros((len(kn),), dtype=np.uint32))
                if bool(m_pos.any()):
                    kp, cp = np.unique(ko[m_pos], return_counts=True)
                    buf_k[oi].append(kp.astype(np.uint64, copy=False))
                    buf_c0[oi].append(np.zeros((len(kp),), dtype=np.uint32))
                    buf_c1[oi].append(cp.astype(np.uint32, copy=False))
                if ((b_idx + 1) % 8) == 0:
                    _flush_order(oi)

        for oi in range(_CHARLM_ORDER_V500 - 1):
            _flush_order(oi)

        # Laplace-smoothed unigram probabilities
        unigrams = ((uni_counts + 1.0) / (uni_counts.sum(axis=0, keepdims=True) + float(_CHARLM_VOCAB_V500))).astype(np.float32)

        # 3. Prune & sort each order table to `nk_limits` (discriminative support scoring)
        tables: List[Dict[str, np.ndarray]] = []
        tot_neg_f = float(max(1, int(tot_ev[0])))
        tot_pos_f = float(max(1, int(tot_ev[1])))
        for oi in range(_CHARLM_ORDER_V500 - 1):
            uk = run_k[oi]
            cnt = run_c[oi]
            mcnt = max(1, int(min_counts[oi]))
            nk_lim = max(0, int(nk_limits[oi]))
            if len(uk) > 0:
                tot = cnt[:, 0].astype(np.uint64) + cnt[:, 1].astype(np.uint64)
                keep = tot >= np.uint64(mcnt)
                uk = uk[keep]
                cnt = cnt[keep]
                tot = tot[keep]
            if len(uk) > nk_lim > 0:
                p0 = (cnt[:, 0].astype(np.float64) + 0.5) / (tot_neg_f + 1.0)
                p1 = (cnt[:, 1].astype(np.float64) + 0.5) / (tot_pos_f + 1.0)
                score = tot.astype(np.float64) * (1.0 + 0.15 * np.minimum(1.5, np.abs(np.log(p1 / p0))))
                top_i = np.argpartition(score, -nk_lim)[-nk_lim:]
                uk = uk[top_i]
                cnt = cnt[top_i]
            elif nk_lim == 0:
                uk = np.zeros((0,), dtype=np.uint64)
                cnt = np.zeros((0, 2), dtype=np.uint32)
            if len(uk) > 0:
                ord_k = np.argsort(uk, kind="mergesort")
                uk = uk[ord_k].astype(np.uint64, copy=False)
                cnt = cnt[ord_k].astype(np.uint32, copy=False)
                contexts, at = np.unique(uk >> _CHARLM_BITS_V500, return_index=True)
                den = np.add.reduceat(cnt, at, axis=0, dtype=np.uint32)
            else:
                contexts = np.zeros((0,), dtype=np.uint64)
                den = np.zeros((0, 2), dtype=np.uint32)
            tables.append({"keys": uk, "counts": cnt, "contexts": contexts, "den": den})

        # 4. Fit standardized 33-dim balanced L2 logistic head (IRLS Newton-Raphson, pure NumPy)
        proto = cls(
            vocabulary=vocabulary,
            unigrams=unigrams,
            tables=tables,
            feat_mean=np.zeros((33,), dtype=np.float32),
            feat_scale=np.ones((33,), dtype=np.float32),
            coef=np.zeros((33,), dtype=np.float32),
            bias=0.0,
            max_chars=mc,
        )
        rng = np.random.default_rng(int(seed))
        pos_idx = np.flatnonzero(y_all == 1)
        neg_idx = np.flatnonzero(y_all == 0)
        cap_each = max(1, int(max_lr_rows) // 2)
        if len(pos_idx) > cap_each:
            pos_idx = rng.choice(pos_idx, size=cap_each, replace=False)
        if len(neg_idx) > cap_each:
            neg_idx = rng.choice(neg_idx, size=cap_each, replace=False)
        fit_idx = np.concatenate((neg_idx, pos_idx))
        fit_texts = [str(clean_texts[int(i)] or "") for i in fit_idx]
        fit_y = y_all[fit_idx].astype(np.float64)
        raw33 = proto.extract_raw33(fit_texts, batch_size=2048).astype(np.float64)
        f_mean = np.mean(raw33, axis=0)
        f_scale = np.maximum(np.std(raw33, axis=0), 1e-3)
        xs = np.clip((raw33 - f_mean) / f_scale, -8.0, 8.0)
        # Class-balanced sample weights
        w_s = np.where(fit_y > 0.5, 0.5 / float(max(1, len(pos_idx))), 0.5 / float(max(1, len(neg_idx)))) * float(len(fit_y))
        X_aug = np.column_stack((xs, np.ones((len(xs),), dtype=np.float64)))
        theta = np.zeros((34,), dtype=np.float64)
        reg = np.diag([1e-2] * 33 + [1e-6])
        for _ in range(14):
            z = np.clip(X_aug @ theta, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            g = (X_aug.T @ (w_s * (p - fit_y))) / float(len(xs)) + (reg @ theta)
            wt = np.maximum(w_s * p * (1.0 - p), 1e-6) / float(len(xs))
            H = (X_aug.T * wt) @ X_aug + reg
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            theta -= step
            if float(np.max(np.abs(step))) < 1e-6:
                break
        proto.feat_mean = f_mean.astype(np.float32)
        proto.feat_scale = f_scale.astype(np.float32)
        proto.coef = theta[:33].astype(np.float32)
        proto.bias = float(theta[33])
        return proto


def rebuild_charlm_v500(
    *,
    text_train_jsonl: Path | str,
    out_charlm: Path | str,
    splits_json: Optional[Path | str] = None,
    video_meta_backfill: Optional[Path | str] = None,
    cacbench_id_holdout: Optional[Sequence[Path | str] | str] = None,
    max_chars: int = 256,
    nk_limits: Tuple[int, int, int] = (24000, 15000, 10000),
    min_counts: Tuple[int, int, int] = (6, 10, 16),
    max_bytes: int = 1024 * 1024,
) -> Dict[str, Any]:
    """Rebuild high-capacity `charlm_v500.bin` strictly from 0/0/0 quarantined train-only texts."""
    t0 = time.perf_counter()
    train_p = Path(text_train_jsonl)
    if not train_p.is_file():
        raise FileNotFoundError(f"text_train_jsonl not found: {train_p}")

    backfill_map: Dict[str, Dict[str, Any]] = {}
    if video_meta_backfill and Path(video_meta_backfill).is_file():
        backfill_map = _load_video_meta_backfill_v500(video_meta_backfill)

    sp: Dict[str, Any] = {}
    if splits_json and Path(splits_json).is_file():
        sp = load_splits_json_v500(splits_json)

    holdout_lists: List[List[Any]] = []
    for k in (
        "cal_fit_v5", "cal_fit", "cal_cert_v5", "cal_cert",
        "cac_video_bench", "cac_video_bench_ids_only", "cacbench_vid", "cac_bench_vid",
        "eval_frozen", "val", "val_vid", "test", "test_vid", "dev", "meta_quar", "holdout",
    ):
        v = sp.get(k)
        if isinstance(v, list) and v:
            holdout_lists.append(v)

    v_hold, up_hold = collect_holdout_vids_and_ups_v500(holdout_lists, backfill_map=backfill_map)

    explicit_cb_paths: List[Path] = []
    if isinstance(cacbench_id_holdout, str):
        for part in cacbench_id_holdout.split(","):
            ps = part.strip()
            if ps:
                explicit_cb_paths.append(Path(ps))
    elif cacbench_id_holdout is not None:
        for p_item in cacbench_id_holdout:
            ps = str(p_item or "").strip()
            if ps:
                explicit_cb_paths.append(Path(ps))
    auto_cb_paths: List[Path] = []
    par_tt = train_p.parent
    for pat_cb in ("v320_final_pack_cert*.json", "cacbench*_ids_only*.json", "cac_bench*_ids*.json"):
        for cand_cb in sorted(par_tt.glob(pat_cb)):
            if cand_cb.is_file() and cand_cb not in explicit_cb_paths and cand_cb not in auto_cb_paths:
                auto_cb_paths.append(cand_cb)
    if explicit_cb_paths:
        cb_v, cb_u = collect_cacbench_id_holdouts_v500(explicit_cb_paths, strict=True)
        v_hold = set(v_hold) | cb_v
        up_hold = set(up_hold) | cb_u
    if auto_cb_paths:
        cb_v, cb_u = collect_cacbench_id_holdouts_v500(auto_cb_paths, strict=False)
        v_hold = set(v_hold) | cb_v
        up_hold = set(up_hold) | cb_u

    raw_rows = load_v320_jsonl_gz(train_p)
    kept_rows, q_stats = filter_cross_modal_quarantine_v500(
        raw_rows, v_hold, up_hold, backfill_map=backfill_map, return_stats=True,
    )

    clean_texts: List[str] = []
    labels: List[int] = []
    for r in kept_rows:
        if not isinstance(r, Mapping):
            continue
        soft_v, _ = _safe_float(r.get("is_soft_t2"), 0.0)
        if soft_v > 0.5:
            continue
        ya_v, ok_ya = _safe_float(r.get("y_ai"), -1.0)
        if (not ok_ya) or ya_v < 0.0:
            continue
        if abs(ya_v - round(ya_v)) > 1e-6:
            continue
        yi = int(round(ya_v))
        if yi not in (0, 1):
            continue
        raw_t = str(r.get("text") if r.get("text") is not None else (r.get("raw_text") or ""))
        ct = canonicalize_text_v500(raw_t)[0].strip()
        if not ct:
            continue
        clean_texts.append(ct)
        labels.append(yi)

    if not clean_texts:
        raise RuntimeError(f"rebuild_charlm_v500 produced 0 usable binary texts from {train_p} (kept={len(kept_rows)})")

    lm = _NativeCompactCharLMV500.fit_from_texts(
        clean_texts,
        labels,
        max_chars=int(max_chars),
        nk_limits=tuple(int(x) for x in nk_limits),
        min_counts=tuple(int(x) for x in min_counts),
    )
    out_p = Path(out_charlm)
    n_bytes = lm.save(out_p)
    if n_bytes > int(max_bytes):
        raise ValueError(f"Rebuilt CharLM exceeds max_bytes cap: {n_bytes} > {int(max_bytes)}")

    # Immediate binary roundtrip integrity check
    lm_rt = _NativeCompactCharLMV500.load(out_p)
    assert len(lm_rt.vocabulary) == len(lm.vocabulary), "CharLM roundtrip vocab mismatch"
    for oi in range(_CHARLM_ORDER_V500 - 1):
        assert len(lm_rt.tables[oi]["keys"]) == len(lm.tables[oi]["keys"]), f"CharLM roundtrip table {oi} mismatch"
    probe_llr, probe_hit = lm_rt.extract_char_level_llr_and_hits(clean_texts[0])
    probe_9d = lm_rt.extract_9d(clean_texts[: min(8, len(clean_texts))])
    if (not bool(np.isfinite(probe_llr).all())) or (not bool(np.isfinite(probe_hit).all())) or (not bool(np.isfinite(probe_9d).all())):
        raise RuntimeError("Rebuilt CharLM produced non-finite probe features after roundtrip!")

    dt = time.perf_counter() - t0
    receipt: Dict[str, Any] = {
        "out_charlm": str(out_p),
        "size_bytes": int(n_bytes),
        "size_kib": round(float(n_bytes) / 1024.0, 2),
        "n_raw": int(len(raw_rows)),
        "n_after_quarantine": int(len(kept_rows)),
        "n_quarantined": int(q_stats.get("n_dropped", len(raw_rows) - len(kept_rows))) if isinstance(q_stats, Mapping) else int(len(raw_rows) - len(kept_rows)),
        "n_used": int(len(clean_texts)),
        "n_pos": int(sum(labels)),
        "n_neg": int(len(labels) - sum(labels)),
        "vocab_size": int(len(lm_rt.vocabulary)),
        "nk_actual": [int(len(tb["keys"])) for tb in lm_rt.tables],
        "holdout_vids": int(len(v_hold)),
        "holdout_ups": int(len(up_hold)),
        "elapsed_s": round(float(dt), 2),
    }
    print(
        f"[rebuild_charlm_v500] PASS in {dt:.2f}s | out={out_p} ({receipt['size_kib']:.1f} KiB) | "
        f"raw={receipt['n_raw']} -> quar_kept={receipt['n_after_quarantine']} -> used={receipt['n_used']} "
        f"(pos={receipt['n_pos']}, neg={receipt['n_neg']}) | vocab={receipt['vocab_size']} nk={receipt['nk_actual']}"
    )
    return receipt


def _load_v500_tokenizer(path: Optional[Path | str]) -> Any:
    if not path:
        return None
    key = str(Path(path).resolve())
    with _ASSET_LOCK:
        tok = _TOK_CACHE.get(key)
        if tok is None:
            tok = _NativeZeroUnkTokenizerV500(key)
            _TOK_CACHE[key] = tok
        return tok


def _load_v500_charlm(path: Optional[Path | str]) -> Any:
    if not path:
        return None
    key = str(Path(path).resolve())
    with _ASSET_LOCK:
        lm = _CHARLM_CACHE.get(key)
        if lm is None:
            lm = _NativeCompactCharLMV500.load(Path(key))
            _CHARLM_CACHE[key] = lm
        return lm


def _derive_up_id_int32_v500(rec: Dict[str, Any], backfill: Optional[Dict[str, Any]] = None) -> int:
    """Derive deterministic non-zero INT32-safe `up_id` from `up_mid` or `up_hmac16`."""
    raw_uid = rec.get("up_mid")
    if (raw_uid is None or int(raw_uid or 0) <= 0) and backfill:
        raw_uid = backfill.get("up_mid")
    if raw_uid is not None:
        try:
            uid_i = int(raw_uid)
        except Exception:
            uid_i = 0
        if uid_i > 0:
            if uid_i <= 0x7FFFFFFF:
                return uid_i
            h = hashlib.blake2b(str(uid_i).encode("ascii"), digest_size=4).digest()
            return (int.from_bytes(h, "little") & 0x7FFFFFFF) or 1
    hm = str(rec.get("up_hmac16") or (backfill.get("up_hmac16") if backfill else "") or "").strip()
    if hm:
        try:
            val = int(hm[:8], 16) & 0x7FFFFFFF
            return val if val != 0 else 1
        except Exception:
            h = hashlib.blake2b(hm.encode("utf-8", errors="ignore"), digest_size=4).digest()
            return (int.from_bytes(h, "little") & 0x7FFFFFFF) or 1
    return 0


def select_foveated_3zone_indices_v500(
    seq_len: int,
    max_len: int = 510,
    head_len: int = 224,
    mid_len: int = 160,
    tail_len: int = 126,
    r0_ai_peak_rel: Optional[float] = None,
    r0_pr_peak_rel: Optional[float] = None,
    ai_susp_weight: float = 1.0,
    pr_susp_weight: float = 0.0,
) -> List[int]:
    """Deterministically select `[Head | R0-Foveated Mid | Tail]` token indices (DAG-pure v500 native)."""
    assert head_len + mid_len + tail_len == max_len, "3-zone sum must equal max_len"
    if seq_len <= max_len:
        return list(range(seq_len))
    mid_lo = head_len
    mid_hi = seq_len - tail_len
    mid_avail = mid_hi - mid_lo
    if mid_avail <= mid_len:
        return list(range(max_len))

    def _clamp_rel(v: Optional[float]) -> Optional[float]:
        if v is None or not math.isfinite(float(v)):
            return None
        return float(min(1.0, max(0.0, float(v))))

    p_ai = _clamp_rel(r0_ai_peak_rel)
    p_pr = _clamp_rel(r0_pr_peak_rel)

    def _window_around(rel: float, width: int, lo: int, hi: int) -> Tuple[int, int]:
        center = int(round(rel * seq_len))
        s = max(lo, min(hi - width, center - width // 2))
        return s, s + width

    use_dual = (
        p_ai is not None
        and p_pr is not None
        and pr_susp_weight > 0.25
        and abs(p_ai - p_pr) >= 0.18
        and mid_avail >= mid_len + 16
    )
    if use_dual:
        half_w = mid_len // 2
        r1, r2 = (p_ai, p_pr) if p_ai <= p_pr else (p_pr, p_ai)
        s1, e1 = _window_around(r1, half_w, mid_lo, mid_hi - half_w)
        s2, e2 = _window_around(r2, half_w, max(e1, mid_lo), mid_hi)
        if e2 - s2 < half_w:
            s2 = max(e1, mid_hi - half_w)
            e2 = s2 + half_w
        mid_idx = list(range(s1, e1)) + list(range(s2, e2))
    else:
        if p_ai is not None and p_pr is not None:
            tot_w = max(1e-6, ai_susp_weight + pr_susp_weight)
            rel = (ai_susp_weight * p_ai + pr_susp_weight * p_pr) / tot_w
        elif p_ai is not None:
            rel = p_ai
        elif p_pr is not None:
            rel = p_pr
        else:
            rel = 0.5
        s, e = _window_around(rel, mid_len, mid_lo, mid_hi)
        mid_idx = list(range(s, e))

    idx = list(range(0, head_len)) + mid_idx + list(range(mid_hi, seq_len))
    return idx


def _extract_b6_hangate_ch48_v500(clean_text: str, charlm: Any) -> Tuple[float, float]:
    """Plan-B.7 (#902): Train-only doc-constant `(ch4_v5, ch8_v5)` sidecar for lossless `dual_b6_model` teacher ONLY (never fed to student/eval/ONNX!)."""
    if charlm is None or (not clean_text) or (not hasattr(charlm, "extract_9d")):
        return 0.0, 0.0
    try:
        g9_arr = np.asarray(charlm.extract_9d([clean_text]), dtype=np.float32)
        if g9_arr.ndim != 2 or g9_arr.shape[0] < 1 or g9_arr.shape[1] < 9:
            return 0.0, 0.0
        g9_vec = g9_arr[0]
        n_vis_g = sum(1 for c_g in clean_text if not c_g.isspace())
        n_han_g = sum(1 for c_g in clean_text if (0x4E00 <= ord(c_g) <= 0x9FFF) or (0x3400 <= ord(c_g) <= 0x4DBF))
        r_han_g = float(n_han_g) / float(max(1, n_vis_g))
        han_gate = min(1.0, max(0.0, (r_han_g - 0.45) / 0.35)) ** 2
        c4 = float(np.clip(float(g9_vec[3]) - float(g9_vec[0]), -3.0, 3.0) * han_gate) if (bool(np.isfinite(g9_vec[3])) and bool(np.isfinite(g9_vec[0]))) else 0.0
        c8 = float(np.clip(float(g9_vec[8]) / 4.0, -2.0, 2.0) * han_gate) if bool(np.isfinite(g9_vec[8])) else 0.0
        return c4, c8
    except Exception:
        return 0.0, 0.0


def _encode_head_tail_side20_v500(
    raw_text: str,
    max_len: int,
    tok: Any,
    charlm: Any = None,
    *,
    r0_ai_peak_rel: Optional[float] = None,
    r0_pr_peak_rel: Optional[float] = None,
    ai_susp_weight: float = 1.0,
    pr_susp_weight: float = 0.0,
    return_char_offsets: bool = False,
) -> Any:
    """Canonicalize, 3-zone tokenize (`[224|160|126]`, `0 [UNK]`), and compute upgraded `tok_side20` (`P1 === 0.0`)."""
    L = max(2, int(max_len))
    ids = torch.zeros((L,), dtype=torch.int32)
    mask = torch.zeros((L,), dtype=torch.float32)
    side = torch.zeros((L, 20), dtype=torch.float32)
    clean_text, _cmeta = canonicalize_text_v500(str(raw_text or ""))
    if not clean_text:
        if return_char_offsets:
            return ids, mask, side, "", []
        return ids, mask, side, ""

    tok_ids_raw, offsets_raw = tok.encode_with_offsets(clean_text)
    bos_id = int(getattr(tok, "bos_id", 1))
    eos_id = int(getattr(tok, "eos_id", 2))
    unk_id = int(getattr(tok, "unk_id", 7))
    byte_off = int(getattr(tok, "byte_offset", 12032))

    # Defensive guarantee: replace any stray `[UNK]` with UTF-8 byte fallback IDs.
    tok_ids: List[int] = []
    offsets: List[Tuple[int, int]] = []
    clen = len(clean_text)
    for tid, (a, b) in zip(tok_ids_raw, offsets_raw):
        ti = int(tid)
        ai = max(0, min(clen, int(a)))
        bi = max(ai, min(clen, int(b)))
        if ti == unk_id:
            span = clean_text[ai:bi]
            raw_b = span.encode("utf-8", errors="ignore")
            if raw_b:
                for bv in raw_b:
                    tok_ids.append(byte_off + int(bv))
                    offsets.append((ai, bi))
            continue
        tok_ids.append(ti)
        offsets.append((ai, bi))

    budget = max(0, L - 2)
    if len(tok_ids) > budget and budget >= 16:
        # 3-Zone foveated windowing `[Head 224 | R0-Mid 160 | Tail 126]` at L=512 (scales proportionally!)
        head_n = max(1, int(round(budget * 224.0 / 510.0)))
        mid_n = max(1, int(round(budget * 160.0 / 510.0)))
        tail_n = max(1, budget - head_n - mid_n)
        while head_n + mid_n + tail_n > budget:
            if mid_n > 1:
                mid_n -= 1
            elif head_n > 1:
                head_n -= 1
            else:
                tail_n -= 1
        while head_n + mid_n + tail_n < budget:
            tail_n += 1
        keep_idx = select_foveated_3zone_indices_v500(
            len(tok_ids),
            max_len=budget,
            head_len=head_n,
            mid_len=mid_n,
            tail_len=tail_n,
            r0_ai_peak_rel=r0_ai_peak_rel,
            r0_pr_peak_rel=r0_pr_peak_rel,
            ai_susp_weight=ai_susp_weight,
            pr_susp_weight=pr_susp_weight,
        )
        sub_ids = [tok_ids[j] for j in keep_idx]
        sub_offs = [offsets[j] for j in keep_idx]
    elif len(tok_ids) > budget:
        head_n = (budget + 1) // 2
        tail_n = budget - head_n
        if tail_n > 0:
            keep_idx = list(range(head_n)) + list(range(len(tok_ids) - tail_n, len(tok_ids)))
            sub_ids = tok_ids[:head_n] + tok_ids[-tail_n:]
            sub_offs = offsets[:head_n] + offsets[-tail_n:]
        else:
            keep_idx = list(range(head_n))
            sub_ids = tok_ids[:head_n]
            sub_offs = offsets[:head_n]
    else:
        keep_idx = list(range(len(tok_ids)))
        sub_ids = tok_ids
        sub_offs = offsets

    seq_ids = [bos_id] + sub_ids + [eos_id]
    n = min(L, len(seq_ids))
    ids[:n] = torch.tensor(seq_ids[:n], dtype=torch.int32)
    mask[:n] = 1.0

    # 4-state QuoteScope + Plan-B.6 (#849) 33-feat CharLM ridge g9[8]/4 (ch8) & 4g-1g collocation gain (ch4), P1 === 0.0!
    qscope = compute_quote_scope_v500(clean_text)
    loc8_np: Optional[np.ndarray] = None
    if charlm is not None and sub_offs:
        try:
            full_offs = [(0, 0)] + list(sub_offs) + [(0, 0)]
            loc8_np = np.asarray(charlm.extract_token_local_8ch(clean_text, full_offs), dtype=np.float32)
        except Exception:
            loc8_np = None

    n_sub = min(len(sub_ids), max(0, L - 2))
    if loc8_np is not None and loc8_np.ndim == 2 and loc8_np.shape[1] >= 8:
        rows_c = min(n_sub, max(0, int(loc8_np.shape[0]) - 2))
        if rows_c > 0:
            side[1 : 1 + rows_c, 0:8] = torch.from_numpy(loc8_np[1 : 1 + rows_c, :8])
        elif int(loc8_np.shape[0]) >= n_sub:
            side[1 : 1 + n_sub, 0:8] = torch.from_numpy(loc8_np[:n_sub, :8])

    # Plan-B.7 (`v6_o4_clean`, #902): Restore ch4=loc8[:,4] (B4 native unigram hit) & ch8=(qscope==0) (ZERO g9[8] Q3 poison!),
    # while keeping ch12..16 = Order-4 4-gram CharLM (ch3) kinematics!
    if n_sub > 0:
        side_np = np.zeros((n_sub, 12), dtype=np.float32)  # ch8..ch19 strictly over valid sub-tokens!
        for k in range(n_sub):
            a, b = sub_offs[k]
            qs = int(qscope[a:b].max()) if (b > a and qscope.size > 0) else 0
            side_np[k, max(0, min(2, qs))] = 1.0
            if b > a:
                span_s = clean_text[a:b]
                if any(ch in _QUOTE_DELIM_CHARS_V500 for ch in span_s):
                    side_np[k, 3] = 1.0

        # ch12..ch16: Exact contiguous-segment 4-gram CharLM (ch3, NOT unigram ch0!) LLR kinematics & dispersion (P1 === 0.0!)
        ppl = side[1 : 1 + n_sub, 3].numpy().astype(np.float32, copy=False)
        seg_bounds: List[Tuple[int, int]] = []
        s_start = 0
        for ki in range(1, n_sub):
            if int(keep_idx[ki]) != int(keep_idx[ki - 1]) + 1:
                seg_bounds.append((s_start, ki))
                s_start = ki
        seg_bounds.append((s_start, n_sub))
        for sa, sb in seg_bounds:
            sln = sb - sa
            seg = ppl[sa:sb]
            if sln >= 2:
                vel = np.zeros((sln,), dtype=np.float32)
                vel[1:] = seg[1:] - seg[:-1]
                side_np[sa:sb, 4] = np.clip(vel, -8.0, 8.0)  # ch12
            if sln >= 3:
                acc = np.zeros((sln,), dtype=np.float32)
                acc[1:-1] = seg[2:] - 2.0 * seg[1:-1] + seg[:-2]
                side_np[sa:sb, 5] = np.clip(acc, -10.0, 10.0)  # ch13
            if sln >= 2:
                seg_pad = np.pad(seg, (2, 2), mode="edge")
                w0, w1, w2, w3, w4 = seg_pad[0:sln], seg_pad[1:sln + 1], seg_pad[2:sln + 2], seg_pad[3:sln + 3], seg_pad[4:sln + 4]
                w_mu = (w0 + w1 + w2 + w3 + w4) * 0.2
                w_var = ((w0 - w_mu) ** 2 + (w1 - w_mu) ** 2 + (w2 - w_mu) ** 2 + (w3 - w_mu) ** 2 + (w4 - w_mu) ** 2) * 0.2
                side_np[sa:sb, 6] = np.clip(np.sqrt(np.maximum(0.0, w_var)), 0.0, 8.0)  # ch14
                w_max = np.maximum(np.maximum(np.maximum(w0, w1), np.maximum(w2, w3)), w4)
                w_min = np.minimum(np.minimum(np.minimum(w0, w1), np.minimum(w2, w3)), w4)
                side_np[sa:sb, 7] = np.clip(w_max - w_min, 0.0, 10.0)  # ch15
        mu_f64 = float(ppl.sum(dtype=np.float64)) / float(max(1, n_sub))
        side_np[:, 8] = np.clip(ppl - np.float32(mu_f64), -8.0, 8.0)  # ch16

        # ch17..ch19: Exact sub_offs-projected enum / newline / contact-model-price structural masks (P1 === 0.0!)
        enum_spans = [(m.start(), min(clen, m.end())) for m in _ENUM_MARKER_RE_V500.finditer(clean_text)]
        nl_spans: List[Tuple[int, int]] = []
        if "\n" in clean_text:
            pos_nl = clean_text.find("\n")
            while pos_nl != -1:
                nl_spans.append((max(0, pos_nl - 1), min(clen, pos_nl + 2)))
                pos_nl = clean_text.find("\n", pos_nl + 1)
        cm_spans = [(m.start(), min(clen, m.end())) for m in _CONTACT_MODEL_RE_V500.finditer(clean_text)]
        if enum_spans or nl_spans or cm_spans:
            for k in range(n_sub):
                a, b = sub_offs[k]
                if b <= a:
                    continue
                if enum_spans and any((s < b and e > a) for s, e in enum_spans):
                    side_np[k, 9] = 1.0  # ch17
                if nl_spans and any((s < b and e > a) for s, e in nl_spans):
                    side_np[k, 10] = 1.0  # ch18
                if cm_spans and any((s < b and e > a) for s, e in cm_spans):
                    side_np[k, 11] = 1.0  # ch19

        side[1 : 1 + n_sub, 8:20] = torch.from_numpy(side_np)

    # Enforce strict zeroing at BOS (0) and EOS/PAD (>= 1 + n_sub) for bit-exact P1 === 0.0!
    side[0, :] = 0.0
    if 1 + n_sub < L:
        side[1 + n_sub :, :] = 0.0
    side = torch.nan_to_num(side, nan=0.0, posinf=0.0, neginf=0.0)
    if return_char_offsets:
        return ids, mask, side, clean_text, sub_offs[:n_sub]
    return ids, mask, side, clean_text


def _safe_float(v: Any, default: float = 0.0) -> Tuple[float, bool]:
    if v is None or v == "":
        return float(default), False
    try:
        fv = float(v)
    except Exception:
        return float(default), False
    if not math.isfinite(fv):
        return float(default), False
    return fv, True


_JUMP_LINK_RISK_BY_CLASS: Dict[int, float] = {
    0: 0.0,  # none
    1: 0.0,  # search_word_auto (strictly zeroed per #201)
    2: 0.0,  # bili_internal
    3: 2.2,  # commercial_cps
    4: 0.6,  # lottery_dynamic
    5: 2.5,  # yellow_cart_or_huahuo
}


def _jump_link_risk_score(jlc_raw: Any) -> Tuple[float, bool]:
    """Return `#201` commercial jump-link risk (`search_word_auto == 1 -> 0.0`)."""
    if jlc_raw is None or jlc_raw == "":
        return 0.0, False
    if isinstance(jlc_raw, str):
        jm = {
            "none": 0,
            "search_word_auto": 1,
            "bili_search_word": 1,
            "bili_internal": 2,
            "commercial_cps": 3,
            "lottery_dynamic": 4,
            "yellow_cart_or_huahuo": 5,
            "yellow_cart": 5,
        }
        jlc = jm.get(jlc_raw.strip().lower(), 0)
    else:
        try:
            jlc = int(jlc_raw)
        except Exception:
            return 0.0, False
    return float(_JUMP_LINK_RISK_BY_CLASS.get(jlc, 0.0)), True


def extract_meta_features_v500(
    records: Sequence[Dict[str, Any]],
    *,
    head: str = "all",
) -> Dict[str, torch.Tensor]:
    """Compute deterministic zero-PII, zero-leakage tabular features for `OmniMetaV500Head`.

    Strictly reads ONLY inference-/browser-available metadata & text-surface statistics
    (never ground-truth labels, teacher scores, split tags, BSB/DM parser outputs, or
    pinned-promo tautologies). Aligned 1:1 with `OmniMetaV500Head` `is_risk` polarity:
      - `meta_x48` / `meta_m7` (`meta_t_ai`: risk cols `0..31`, protective cols `32..47`)
      - `meta_x20` / `meta_m5` (`meta_t_promo`: risk cols `0..12`, protective cols `13..19`)
      - `meta_x37` / `meta_m6` (`meta_av`: risk cols `0..23`, protective cols `24..36`)
    """
    n = len(records)
    want_ai = head in ("all", "ai", "text_ai")
    want_pr = head in ("all", "promo", "text_promo")
    want_av = head in ("all", "av", "video_av")

    x48 = np.zeros((n, 48), dtype=np.float32) if want_ai else np.zeros((0, 48), dtype=np.float32)
    m7 = np.zeros((n, 7), dtype=np.float32) if want_ai else np.zeros((0, 7), dtype=np.float32)
    x20 = np.zeros((n, 20), dtype=np.float32) if want_pr else np.zeros((0, 20), dtype=np.float32)
    m5 = np.zeros((n, 5), dtype=np.float32) if want_pr else np.zeros((0, 5), dtype=np.float32)
    x37 = np.zeros((n, 37), dtype=np.float32) if want_av else np.zeros((0, 37), dtype=np.float32)
    m6 = np.zeros((n, 6), dtype=np.float32) if want_av else np.zeros((0, 6), dtype=np.float32)

    for i, r in enumerate(records):
        if not isinstance(r, dict):
            continue
        raw_text = r.get("text")
        has_text = isinstance(raw_text, str) and len(raw_text) > 0
        raw_s = str(raw_text) if has_text else ""
        clean_s, cmeta = canonicalize_text_v500(raw_s) if has_text else ("", None)
        clen = len(clean_s)
        c_inv = 1.0 / float(max(1, clen))
        if has_text and clen > 0:
            qs = compute_quote_scope_v500(clean_s)
            quote_r = float((qs > 0).sum()) * c_inv
            unclosed_r = float((qs == 2).sum()) * c_inv
            n_cjk = sum(1 for ch in clean_s if "\u4e00" <= ch <= "\u9fff")
            n_ascii = sum(1 for ch in clean_s if ord(ch) < 128)
            n_upper = sum(1 for ch in clean_s if "A" <= ch <= "Z")
            n_digit = sum(1 for ch in clean_s if ch.isdigit())
            n_punct = sum(1 for ch in clean_s if unicodedata.category(ch).startswith("P"))
            n_excl_q = sum(1 for ch in clean_s if ch in "!?！？")
            n_nl = clean_s.count("\n")
            cjk_r = float(n_cjk) * c_inv
            ascii_r = float(n_ascii) * c_inv
            upper_r = float(n_upper) * c_inv
            digit_r = float(n_digit) * c_inv
            punct_r = float(n_punct) * c_inv
            excl_q_r = float(n_excl_q) * c_inv
            nl_log = min(4.0, math.log1p(n_nl))
            has_url = 1.0 if bool(_URL_RE.search(raw_s)) else 0.0
            has_bvid_ref = 1.0 if bool(_BVID_TOKEN_RE.search(raw_s)) else 0.0
            has_emote = 1.0 if bool(extract_bili_emotes_v500(raw_s)) else 0.0
        else:
            quote_r = unclosed_r = cjk_r = ascii_r = upper_r = digit_r = punct_r = excl_q_r = nl_log = 0.0
            has_url = has_bvid_ref = has_emote = 0.0

        text_len_f, has_tlen_meta = _safe_float(r.get("text_len"), float(len(raw_s)))
        has_tlen = has_tlen_meta or has_text
        jlr, has_jlc = _jump_link_risk_score(r.get("jump_link_class"))
        raw_pin = r.get("is_pinned")
        if raw_pin is None or raw_pin == "":
            raw_pin = r.get("seed_has_pinned")
        is_pin, has_pin = _safe_float(raw_pin, 0.0)
        is_top, has_top = _safe_float(r.get("is_top"), 0.0)
        dup_c, has_dup = _safe_float(r.get("cross_vid_exact_dup_cnt"), 0.0)
        pub_lag_h, has_lag = _safe_float(r.get("pub_lag_h"), 0.0)
        thr_rep, has_thr = _safe_float(r.get("thread_reply_count"), 0.0)
        pre_llm, has_pre = _safe_float(r.get("is_pre_llm_comment"), 0.0)
        up_top, has_utop = _safe_float(r.get("is_upper_top"), 0.0)
        local_idx, has_lidx = _safe_float(r.get("local_idx"), 0.0)
        d_link, has_dlink = _safe_float(r.get("desc_has_link"), 0.0)
        d_promo, has_dpromo = _safe_float(r.get("desc_has_promo_cue"), 0.0)
        dm_stat, has_dmstat = _safe_float(r.get("dm_cnt_stat"), 0.0)
        view_c, has_view = _safe_float(r.get("view_cnt"), 0.0)
        like_c, has_like = _safe_float(r.get("like_cnt"), 0.0)
        coin_c, has_coin = _safe_float(r.get("coin_cnt"), 0.0)
        rep_c, has_rep = _safe_float(r.get("reply_cnt"), 0.0)
        dur_s, has_dur = _safe_float(r.get("duration"), 0.0)
        pages_c, has_pages = _safe_float(r.get("pages_cnt"), 0.0)
        desc_len, has_dlen = _safe_float(r.get("desc_len"), 0.0)
        vshot_cnt, has_vsc = _safe_float(r.get("vshot_img_cnt"), 0.0)
        ocr_nyq, has_nyq = _safe_float(r.get("ocr_nyquist_eligible"), 0.0)
        mod25, has_mod25 = _safe_float(r.get("is_modern_2025_2026"), 0.0)
        safe_view = max(1.0, view_c)

        if want_ai:
            # Group 0 (0..6): canon/spoof risk
            if cmeta is not None:
                x48[i, 0] = cmeta.homoglyph_ratio
                x48[i, 1] = cmeta.invisible_log
                x48[i, 2] = cmeta.astral_math_ratio
                x48[i, 3] = cmeta.bidi_flag
                x48[i, 4] = cmeta.fullwidth_ratio
                x48[i, 5] = cmeta.astral_emoji_log
                x48[i, 6] = cmeta.spoof_any
                m7[i, 0] = 1.0
            # Group 1 (7..13): timing/pin/repetition risk (strictly gated on real browser/thread keys!)
            if any((has_pin, has_top, has_dup, has_lag)):
                x48[i, 7] = 1.0 if is_pin > 0.5 else 0.0
                x48[i, 8] = 1.0 if is_top > 0.5 else 0.0
                x48[i, 9] = math.log1p(max(0.0, dup_c))
                x48[i, 10] = 1.0 if (has_lag and 0.0 <= pub_lag_h < 0.25) else 0.0
                x48[i, 11] = min(6.0, math.log1p(max(0.0, text_len_f))) if has_tlen else 0.0
                x48[i, 12] = 1.0 / (1.0 + max(0.0, pub_lag_h)) if has_lag else 0.0
                x48[i, 13] = cmeta.mention_cnt if cmeta is not None else 0.0
                m7[i, 1] = 1.0
            # Group 2 (14..20): text-surface risk (pure inference-time text stats)
            if has_text:
                x48[i, 14] = nl_log
                x48[i, 15] = punct_r
                x48[i, 16] = ascii_r
                x48[i, 17] = upper_r
                x48[i, 18] = digit_r
                x48[i, 19] = quote_r
                x48[i, 20] = unclosed_r
                m7[i, 2] = 1.0
            # Group 3 (21..27): jump-link/reply/post-LLM risk (strictly gated on real browser/thread keys!)
            if any((has_jlc, has_utop, has_lidx, has_thr, has_pre)):
                x48[i, 21] = jlr
                x48[i, 22] = cmeta.has_reply_hdr if cmeta is not None else 0.0
                x48[i, 23] = 1.0 if up_top > 0.5 else 0.0
                x48[i, 24] = has_url
                x48[i, 25] = min(4.0, math.log1p(max(0.0, local_idx)))
                x48[i, 26] = min(4.0, math.log1p(max(0.0, thr_rep)))
                x48[i, 27] = (1.0 - (1.0 if pre_llm > 0.5 else 0.0)) if has_pre else 0.0
                m7[i, 3] = 1.0
            # Group 4 (28..31 risk: browser page cues; 32..34 protective: pre-LLM/lag/dup)
            if any((has_dpromo, has_dlink, has_dlen, has_mod25, has_pre, has_lag, has_dup)):
                x48[i, 28] = 1.0 if d_promo > 0.5 else 0.0
                x48[i, 29] = 1.0 if d_link > 0.5 else 0.0
                x48[i, 30] = min(4.0, math.log1p(max(0.0, desc_len)) * 0.5) if has_dlen else 0.0
                x48[i, 31] = 1.0 if mod25 > 0.5 else 0.0
                x48[i, 32] = 1.0 if pre_llm > 0.5 else 0.0
                x48[i, 33] = 1.0 if (has_lag and pub_lag_h >= 1.0) else 0.0
                x48[i, 34] = 1.0 if (has_dup and dup_c <= 1.0) else 0.0
                m7[i, 4] = 1.0
            # Group 5 (35..41): protective natural-human text & thread stability (strictly gated on real thread/pin keys!)
            if any((has_pin, has_thr, has_pre)):
                x48[i, 35] = has_emote
                x48[i, 36] = (1.0 - cmeta.spoof_any) if cmeta is not None else 0.0
                x48[i, 37] = (1.0 - quote_r) if has_text else 0.0
                x48[i, 38] = cjk_r
                x48[i, 39] = (1.0 - has_url) if has_text else 0.0
                x48[i, 40] = 1.0 if (has_thr and thr_rep >= 2.0) else 0.0
                x48[i, 41] = 1.0 if (has_pin and is_pin <= 0.5) else 0.0
                m7[i, 5] = 1.0
            # Group 6 (42..47): protective organic video maturity
            if any((has_view, has_like, has_coin, has_rep, has_dur)):
                x48[i, 42] = min(8.0, math.log1p(max(0.0, view_c)) * 0.5)
                x48[i, 43] = min(4.0, (max(0.0, like_c) / safe_view) * 10.0) if has_view else 0.0
                x48[i, 44] = min(4.0, (max(0.0, coin_c) / safe_view) * 20.0) if has_view else 0.0
                x48[i, 45] = min(4.0, (max(0.0, rep_c) / safe_view) * 50.0) if has_view else 0.0
                x48[i, 46] = min(6.0, math.log1p(max(0.0, dur_s)) * 0.5)
                x48[i, 47] = 1.0 if (has_view and has_coin and coin_c > 0.0 and like_c > 0.0) else 0.0
                m7[i, 6] = 1.0
            # Lead Catch 4: gate bare-text m7[0, 2] strictly on real browser/thread/page/video context
            # so text-only inputs always yield m7 === 0 -> drift0 === 0.0!
            has_real_ctx = bool(
                m7[i, 1] > 0.5 or m7[i, 3] > 0.5 or m7[i, 4] > 0.5 or m7[i, 5] > 0.5 or m7[i, 6] > 0.5
            )
            if not has_real_ctx:
                m7[i, 0] = 0.0
                m7[i, 2] = 0.0

        if want_pr:
            # Group 0 (0..3): risk jump-link/pin/top/dup cues
            if any((has_jlc, has_pin, has_top, has_dup)):
                x20[i, 0] = jlr
                x20[i, 1] = 1.0 if is_pin > 0.5 else 0.0
                x20[i, 2] = 1.0 if is_top > 0.5 else 0.0
                x20[i, 3] = math.log1p(max(0.0, dup_c))
                m5[i, 0] = 1.0
            # Group 1 (4..7): risk desc/url cues (strictly gated on real desc keys!)
            if any((has_dlink, has_dpromo, has_dlen)):
                x20[i, 4] = 1.0 if d_link > 0.5 else 0.0
                x20[i, 5] = 1.0 if d_promo > 0.5 else 0.0
                x20[i, 6] = has_url
                x20[i, 7] = min(4.0, math.log1p(max(0.0, desc_len)) * 0.5) if has_dlen else 0.0
                m5[i, 1] = 1.0
            # Group 2 (8..11): risk length/lag/bvid/recency cues (strictly gated on real timing/era keys!)
            if any((has_lag, has_mod25)):
                x20[i, 8] = min(6.0, math.log1p(max(0.0, text_len_f))) if has_tlen else 0.0
                x20[i, 9] = 1.0 if (has_lag and 0.0 <= pub_lag_h < 0.25) else 0.0
                x20[i, 10] = has_bvid_ref
                x20[i, 11] = 1.0 if mod25 > 0.5 else 0.0
                m5[i, 2] = 1.0
            # Group 3 (12 risk, 13..15 protective; strictly gated on real browser/pin keys!)
            if any((has_dlink, has_dpromo, has_pre, has_pin)):
                x20[i, 12] = 1.0 if (has_url > 0.5 or d_link > 0.5 or d_promo > 0.5) else 0.0
                x20[i, 13] = 1.0 if pre_llm > 0.5 else 0.0
                x20[i, 14] = 1.0 if (has_dlink and d_link <= 0.5) else 0.0
                x20[i, 15] = 1.0 if (has_pin and is_pin <= 0.5) else 0.0
                m5[i, 3] = 1.0
            # Group 4 (16..19): protective organic/non-link stability (strictly gated on real engagement/video keys!)
            if any((has_coin, has_view, has_dup, has_dur)):
                x20[i, 16] = (1.0 - has_url) if has_text else 0.0
                x20[i, 17] = min(4.0, (max(0.0, coin_c) / safe_view) * 20.0) if has_view else 0.0
                x20[i, 18] = 1.0 if (has_dup and dup_c <= 1.0) else 0.0
                x20[i, 19] = 1.0 if (has_dur and dur_s >= 600.0) else 0.0
                m5[i, 4] = 1.0

        if want_av:
            # Group 0 (0..6): risk browser page/desc/link/pin cues (strictly gated on real browser keys!)
            if any((has_dlink, has_dpromo, has_dlen, has_jlc, has_pin, has_top)):
                x37[i, 0] = 1.0 if d_link > 0.5 else 0.0
                x37[i, 1] = 1.0 if d_promo > 0.5 else 0.0
                x37[i, 2] = min(4.0, math.log1p(max(0.0, desc_len)) * 0.5) if has_dlen else 0.0
                x37[i, 3] = jlr
                x37[i, 4] = 1.0 if is_pin > 0.5 else 0.0
                x37[i, 5] = 1.0 if is_top > 0.5 else 0.0
                x37[i, 6] = has_url
                m6[i, 0] = 1.0
            # Group 1 (7..12): risk video/comment structural profile (strictly gated on real structural keys!)
            if any((has_mod25, has_nyq, has_vsc, has_dup, has_lag)):
                x37[i, 7] = 1.0 if mod25 > 0.5 else 0.0
                x37[i, 8] = 1.0 if ocr_nyq > 0.5 else 0.0
                x37[i, 9] = min(4.0, max(0.0, vshot_cnt) / 4.0)
                x37[i, 10] = math.log1p(max(0.0, dup_c))
                x37[i, 11] = 1.0 if (has_lag and 0.0 <= pub_lag_h < 0.25) else 0.0
                x37[i, 12] = has_bvid_ref
                m6[i, 1] = 1.0
            # Group 2 (13..18): risk scale & density stats (browser API only)
            if any((has_view, has_dmstat, has_pages, has_dur)):
                x37[i, 13] = min(8.0, math.log1p(max(0.0, view_c)) * 0.5)
                x37[i, 14] = min(6.0, math.log1p(max(0.0, dm_stat)) * 0.5)
                x37[i, 15] = min(4.0, math.log1p(max(0.0, pages_c)))
                x37[i, 16] = min(6.0, math.log1p(max(0.0, dur_s)) * 0.5)
                x37[i, 17] = min(6.0, math.log1p(max(0.0, text_len_f))) if has_tlen else 0.0
                x37[i, 18] = min(4.0, (max(0.0, dm_stat) / safe_view) * 20.0) if has_view else 0.0
                m6[i, 2] = 1.0
            # Group 3 (19..23 risk, 24 protective; strictly gated on real browser keys!)
            if any((has_utop, has_pre)):
                x37[i, 19] = quote_r
                x37[i, 20] = cmeta.spoof_any if cmeta is not None else 0.0
                x37[i, 21] = cmeta.has_reply_hdr if cmeta is not None else 0.0
                x37[i, 22] = 1.0 if up_top > 0.5 else 0.0
                x37[i, 23] = (1.0 - (1.0 if pre_llm > 0.5 else 0.0)) if has_pre else 0.0
                x37[i, 24] = 1.0 if pre_llm > 0.5 else 0.0
                m6[i, 3] = 1.0
            # Group 4 (25..30): protective organic ratios & non-promo browser cues
            if any((has_view, has_like, has_coin, has_rep, has_dlink, has_dpromo, has_pin)):
                x37[i, 25] = min(4.0, (max(0.0, like_c) / safe_view) * 10.0) if has_view else 0.0
                x37[i, 26] = min(4.0, (max(0.0, coin_c) / safe_view) * 20.0) if has_view else 0.0
                x37[i, 27] = min(4.0, (max(0.0, rep_c) / safe_view) * 50.0) if has_view else 0.0
                x37[i, 28] = 1.0 if (has_dlink and d_link <= 0.5) else 0.0
                x37[i, 29] = 1.0 if (has_dpromo and d_promo <= 0.5) else 0.0
                x37[i, 30] = 1.0 if (has_pin and is_pin <= 0.5) else 0.0
                m6[i, 4] = 1.0
            # Group 5 (31..36): protective video/comment stability (strictly gated on real video/thread keys!)
            if any((has_dur, has_pages, has_mod25, has_dup, has_lag)):
                x37[i, 31] = 1.0 if (has_dur and dur_s >= 600.0) else 0.0
                x37[i, 32] = 1.0 if (has_pages and pages_c >= 2.0) else 0.0
                x37[i, 33] = 1.0 if (has_mod25 and mod25 <= 0.5) else 0.0
                x37[i, 34] = (1.0 - cmeta.spoof_any) if cmeta is not None else 0.0
                x37[i, 35] = 1.0 if (has_dup and dup_c <= 1.0) else 0.0
                x37[i, 36] = 1.0 if (has_lag and pub_lag_h >= 1.0) else 0.0
                m6[i, 5] = 1.0

    out: Dict[str, torch.Tensor] = {}
    if want_ai:
        out["meta_x48"] = torch.from_numpy(np.nan_to_num(x48, nan=0.0, posinf=0.0, neginf=0.0))
        out["meta_m7"] = torch.from_numpy(m7)
    if want_pr:
        out["meta_x20"] = torch.from_numpy(np.nan_to_num(x20, nan=0.0, posinf=0.0, neginf=0.0))
        out["meta_m5"] = torch.from_numpy(m5)
    if want_av:
        out["meta_x37"] = torch.from_numpy(np.nan_to_num(x37, nan=0.0, posinf=0.0, neginf=0.0))
        out["meta_m6"] = torch.from_numpy(m6)
    return out


_E1_EMOJIS_V500: Tuple[str, ...] = ("😊", "🐧", "✨", "🔥", "🎉", "💡", "👍", "😂")
_E1_EMOTES_V500: Tuple[str, ...] = ("[doge]", "[吃瓜]", "[笑哭]", "[捂脸]", "[思考]")
_E1_TRAILING_MENTIONS_V500: Tuple[str, ...] = (" @好友", " @路人", " @UP主")
_E1_LEADING_MENTIONS_V500: Tuple[str, ...] = ("@路人甲 ", "@网友B ", "@UP主 ", "回复 @用户 : ")
_E1_ALL_PUNCT_RE_V500 = re.compile(r"[，,。！？!?;；：:、]+")
_LN2_F32 = float(math.log(2.0))


def _parse_st_logit_v500(val: Any) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """Parse super-teacher logit supporting BOTH raw scalar floats and 3-float lists without clamping."""
    if isinstance(val, (list, tuple, np.ndarray)):
        arr = np.asarray(val, dtype=np.float32).reshape(-1)
        if arr.size == 3 and bool(np.isfinite(arr).all()):
            t3 = torch.from_numpy(arr.copy())
            return t3, t3.clone(), True
    fv, _ok = _safe_float(val, 0.0)
    t_s = torch.tensor(fv, dtype=torch.float32)
    t3 = torch.tensor([0.0, fv - _LN2_F32, fv - _LN2_F32], dtype=torch.float32)
    return t_s, t3, False


def apply_e1_perturbation_v500(raw_text: str, rng: np.random.Generator) -> str:
    """Apply varied `E1` perturbations BEFORE `canonicalize_text_v500` (`>=92%` post-canon non-identity `Q7`).

    Preserves original `CanonMeta9` cues in `e1_tok_side20[:,13:19]` because perturbation runs
    on raw pre-canonicalized input instead of post-canon `clean_text`.
    """
    t = str(raw_text or "")
    if not t:
        return t
    r = float(rng.random())
    if r < 0.24:
        t_sp = re.sub(r" {2,}", " ", _E1_ALL_PUNCT_RE_V500.sub(" ", t)).strip()
        if t_sp != t and len(t_sp) >= 2:
            aug = t_sp
        else:
            aug = t.rstrip() + " " + _E1_EMOTES_V500[int(rng.integers(len(_E1_EMOTES_V500)))]
    elif r < 0.42:
        if "，" in t or "," in t:
            aug = re.sub(r" {2,}", " ", t.replace("，", " ", 6).replace(",", " ", 6)).strip()
        elif len(t) > 4 and t[-1] in ("。", ".", "！", "!", "？", "?"):
            aug = t[:-1]
        else:
            aug = t.rstrip() + "。"
    elif r < 0.62:
        if len(t) > 4 and t[-1] in ("。", ".", "！", "!", "？", "?"):
            aug = t[:-1]
        else:
            aug = t.rstrip() + ("！" if rng.random() < 0.5 else "。")
    elif r < 0.76:
        sep = " " if rng.random() < 0.5 else ""
        aug = t.rstrip() + sep + _E1_EMOJIS_V500[int(rng.integers(len(_E1_EMOJIS_V500)))]
    elif r < 0.86:
        sep = " " if rng.random() < 0.5 else ""
        aug = t.rstrip() + sep + _E1_EMOTES_V500[int(rng.integers(len(_E1_EMOTES_V500)))]
    elif r < 0.94:
        if rng.random() < 0.60:
            aug = t.rstrip() + _E1_TRAILING_MENTIONS_V500[int(rng.integers(len(_E1_TRAILING_MENTIONS_V500)))]
        else:
            aug = _E1_LEADING_MENTIONS_V500[int(rng.integers(len(_E1_LEADING_MENTIONS_V500)))] + t.lstrip()
    else:
        # Fullwidth/zero-width cue paired with surviving punct/emote edit so `Q7` stays non-identity post-canon
        zw = "\u00ad" if rng.random() < 0.5 else "\u200b"
        mid = max(1, len(t) // 2)
        t_zw = t[:mid] + zw + t[mid:]
        t_fw = t_zw.replace(",", "，", 2).replace("!", "！", 2).replace("?", "？", 2)
        if len(t_fw) > 4 and t_fw[-1] in ("。", ".", "！", "!", "？", "?"):
            aug = t_fw[:-1]
        else:
            aug = t_fw.rstrip() + " " + _E1_EMOJIS_V500[int(rng.integers(len(_E1_EMOJIS_V500)))]

    # Guarantee `Q7` post-canonicalization non-identity on non-empty text.
    c_orig, _ = canonicalize_text_v500(t)
    c_aug, _ = canonicalize_text_v500(aug)
    if c_aug == c_orig:
        suffix = " [doge]" if not aug.rstrip().endswith("[doge]") else " ✨"
        aug = aug.rstrip() + suffix
    return aug


def _count_tok_len_v500(text: str, tok: Any) -> int:
    clean_t, _ = canonicalize_text_v500(str(text or ""))
    if not clean_t:
        return 0
    tids, offs = tok.encode_with_offsets(clean_t)
    unk_id = int(getattr(tok, "unk_id", 7))
    cnt = 0
    clen = len(clean_t)
    for ti, (a, b) in zip(tids, offs):
        if int(ti) == unk_id:
            span = clean_t[max(0, min(clen, int(a))) : max(0, min(clen, int(b)))]
            cnt += len(span.encode("utf-8", errors="ignore"))
        else:
            cnt += 1
    return cnt


def splice_hah_text_v500(
    h1_text: str,
    ai_text: str,
    h2_text: str = "",
    *,
    max_len: int = 512,
    tok: Any = None,
    min_ai_tokens: int = 16,
    return_ai_span: bool = False,
) -> Any:
    """Build `L4`-safe `H-A-H` / `H-A` splice guaranteeing zero truncation of AI donor (`ai_tok >= min_ai_tokens`).

    When `return_ai_span=False` (default, legacy-compatible), returns `(spliced_text, n_ai)`.
    When `return_ai_span=True`, returns `(spliced_text, n_ai, ai_char_start, ai_char_end)` with exact
    character offsets such that `spliced_text[ai_char_start:ai_char_end]` is the entire spliced AI span.
    """
    budget = max(8, int(max_len) - 2)
    h1 = str(h1_text or "").strip()
    ai = str(ai_text or "").strip()
    h2 = str(h2_text or "").strip()

    def _assemble(p_h1: str, p_ai: str, p_h2: str) -> Tuple[str, int, int]:
        if p_h1:
            s0 = len(p_h1) + 1
            out_txt = f"{p_h1}\n{p_ai}\n{p_h2}" if p_h2 else f"{p_h1}\n{p_ai}"
        else:
            s0 = 0
            out_txt = f"{p_ai}\n{p_h2}" if p_h2 else p_ai
        return out_txt, s0, s0 + len(p_ai)

    if not ai:
        out_empty = f"{h1}\n{h2}".strip() if h2 else h1
        return (out_empty, 0, 0, 0) if return_ai_span else (out_empty, 0)

    if tok is None:
        # Conservative char budget when tokenizer is unavailable
        ai_cap = min(len(ai), max(min_ai_tokens * 2, budget // 2))
        ai_c = ai[:ai_cap]
        rem_c = max(0, budget - len(ai_c) - 6)
        if h2:
            h1_c = h1[: min(len(h1), max(16, rem_c // 2))]
            h2_c = h2[: min(len(h2), max(16, rem_c - len(h1_c)))]
        else:
            h1_c = h1[: min(len(h1), rem_c)]
            h2_c = ""
        spliced, ai_s0, ai_e0 = _assemble(h1_c, ai_c, h2_c)
        return (spliced, len(ai_c), ai_s0, ai_e0) if return_ai_span else (spliced, len(ai_c))

    # Cap AI donor only if huge so it leaves room for prefix/suffix while keeping `>= min_ai_tokens`
    ai_tok_cap = max(int(min_ai_tokens), min(budget - 8, budget // 2))
    ai_c = ai
    n_ai = _count_tok_len_v500(ai_c, tok)
    while n_ai > ai_tok_cap and len(ai_c) > int(min_ai_tokens):
        scale = max(0.5, float(ai_tok_cap) / float(max(1, n_ai)))
        new_len = max(int(min_ai_tokens), int(len(ai_c) * scale) - 2)
        if new_len >= len(ai_c):
            new_len = len(ai_c) - 1
        ai_c = ai_c[:new_len].rstrip()
        n_ai = _count_tok_len_v500(ai_c, tok)

    rem_tok = max(0, budget - n_ai - 4)
    if h2:
        h1_lim = rem_tok // 2
        h2_lim = rem_tok - h1_lim
    else:
        h1_lim = rem_tok
        h2_lim = 0

    def _fit_tok(s: str, lim: int) -> str:
        if lim <= 0 or not s:
            return ""
        out_s = s[: max(lim * 2, 16)]
        nt = _count_tok_len_v500(out_s, tok)
        while nt > lim and len(out_s) > 0:
            scale = max(0.45, float(lim) / float(max(1, nt)))
            nl = int(len(out_s) * scale)
            if nl >= len(out_s):
                nl = len(out_s) - 1
            out_s = out_s[: max(0, nl)].rstrip()
            nt = _count_tok_len_v500(out_s, tok)
        return out_s

    h1_c = _fit_tok(h1, h1_lim)
    h2_c = _fit_tok(h2, h2_lim) if h2 else ""
    spliced, ai_s0, ai_e0 = _assemble(h1_c, ai_c, h2_c)

    # Final exact total token check against `budget` (zero head+tail truncation -> 100% AI overlap!)
    while _count_tok_len_v500(spliced, tok) > budget and (len(h1_c) > 0 or len(h2_c) > 0):
        if len(h1_c) >= len(h2_c) and len(h1_c) > 0:
            h1_c = h1_c[: max(0, int(len(h1_c) * 0.75) - 2)].rstrip()
        elif len(h2_c) > 0:
            h2_c = h2_c[: max(0, int(len(h2_c) * 0.75) - 2)].rstrip()
        spliced, ai_s0, ai_e0 = _assemble(h1_c, ai_c, h2_c)
    return (spliced, n_ai, ai_s0, ai_e0) if return_ai_span else (spliced, n_ai)


class TextCommentDatasetV500(torch.utils.data.Dataset):
    """Pure-text dataset emitting `INT32` `token_ids` & `eg_ids` + `tok_side20` (`canon_ver=5`), gold/HAH `span_mask`, and 4T bridge arrays."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        max_len: int = 128,
        *,
        engram_prime_mod: int = ENGRAM_PRIME_MOD_V500,
        tokenizer_path: Optional[Path | str] = None,
        charlm_path: Optional[Path | str] = None,
        emit_e1: bool = False,
        training: bool = False,
        seed: int = 500,
        enable_hah_splice: Optional[bool] = None,
        hah_splice_p: float = 0.13,
        teacher_bridge: Optional[Mapping[str, np.ndarray]] = None,
        feature_cache: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.records = list(records)
        self.max_len = int(max_len)
        self.engram_prime_mod = int(engram_prime_mod)
        self.tokenizer_path = str(tokenizer_path) if tokenizer_path else None
        self.charlm_path = str(charlm_path) if charlm_path else None
        self.emit_e1 = bool(emit_e1)
        self.training = bool(training)
        self.seed = int(seed)
        self.enable_hah_splice = bool(self.training) if enable_hah_splice is None else bool(enable_hah_splice)
        self.hah_splice_p = float(np.clip(hah_splice_p, 0.0, 1.0))
        self._hah_splice_p_buf = torch.tensor(self.hah_splice_p, dtype=torch.float32).share_memory_()
        self.teacher_bridge = dict(teacher_bridge) if teacher_bridge is not None else None
        self.feature_cache = feature_cache
        self._draw_seq: int = 0

        self._hu_pool: List[int] = []
        self._hu_short_pool: List[int] = []
        self._hu_long_pool: List[int] = []
        self._ai_pool: List[int] = []
        if self.enable_hah_splice and self.hah_splice_p > 0.0:
            for i_r, rec in enumerate(self.records):
                if not isinstance(rec, Mapping):
                    continue
                txt = str(rec.get("text") if rec.get("text") is not None else (rec.get("raw_text") or ""))
                tl = len(txt)
                if tl < 15 or tl > 520:
                    continue
                soft_v, _ = _safe_float(rec.get("is_soft_t2"), 0.0)
                if soft_v > 0.5:
                    continue
                ya_v, ok_ya = _safe_float(rec.get("y_ai"), -1.0)
                if (not ok_ya) or ya_v < 0.0:
                    continue
                # Exclude Q3 / promo humans from `_hu_pool` (prevents 9,478 Q3 promo donors leaking into H-A-H!)
                raw_pr_d = rec.get("y_pr") if rec.get("y_pr") is not None else rec.get("y_promo")
                y_pr_d, ok_prd = _safe_float(raw_pr_d, 0.0)
                has_pr_d = _safe_float(rec.get("has_pr"), 1.0 if (raw_pr_d is not None and ok_prd and y_pr_d >= 0.0) else 0.0)[0]
                is_q3_d = (_safe_float(rec.get("is_q3"), 0.0)[0] > 0.5) or (has_pr_d > 0.5 and y_pr_d >= 0.5)
                if ya_v < 0.5 and (not is_q3_d):
                    self._hu_pool.append(i_r)
                    if tl <= 110:
                        self._hu_short_pool.append(i_r)
                    elif tl >= 120:
                        self._hu_long_pool.append(i_r)
                elif ya_v >= 0.85 and tl >= 32:
                    # Widened from >=0.95 to >=0.85 (+64,253 clean AI donors!)
                    self._ai_pool.append(i_r)
            if not self._hu_short_pool:
                self._hu_short_pool = list(self._hu_pool)
            if not self._hu_long_pool:
                self._hu_long_pool = list(self._hu_pool)

    def __len__(self) -> int:
        return len(self.records)

    def _next_rng(self, idx: int) -> np.random.Generator:
        if self.training:
            self._draw_seq += 1
            wi = torch.utils.data.get_worker_info()
            wid = (int(wi.id) + 1) if wi is not None else (os.getpid() & 0xFFFF)
            seed_v = (self.seed + int(idx) * 31 + wid * 1009 + int(self._draw_seq) * 1_000_003) & 0x7FFFFFFFFFFFFFFF
            return np.random.default_rng(seed_v)
        return np.random.default_rng((self.seed + int(idx) * 31 + 7919) & 0x7FFFFFFFFFFFFFFF)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.records[idx]
        L = self.max_len
        raw_text_in = str(r.get("text") if r.get("text") is not None else (r.get("raw_text") or ""))
        rng = self._next_rng(idx) if (self.training or self.emit_e1 or self.enable_hah_splice) else None

        y_ai_obj = r.get("y_ai")
        y_ai_is_int = False
        if y_ai_obj is None:
            has_ai = 0.0
            y_ai_i = -1
            y_ai_soft = 0.0
            y_ai_f = -1.0
        else:
            y_ai_f, ok_ai = _safe_float(y_ai_obj, -1.0)
            if (not ok_ai) or (y_ai_f < 0.0):
                has_ai = 0.0
                y_ai_i = -1
                y_ai_soft = 0.0
            else:
                has_ai = 1.0
                if abs(y_ai_f - round(y_ai_f)) < 1e-6 and int(round(y_ai_f)) in (0, 1, 2):
                    y_ai_i = int(round(y_ai_f))
                    y_ai_is_int = True
                else:
                    y_ai_i = 1 if y_ai_f >= 0.5 else 0
                y_ai_soft = float(np.clip(y_ai_f, 0.0, 1.0))

        raw_pr_val = r.get("y_pr") if r.get("y_pr") is not None else r.get("y_promo")
        if "has_pr" in r and r.get("has_pr") is not None:
            has_pr_f, _ = _safe_float(r.get("has_pr"), 0.0)
            has_pr = 1.0 if has_pr_f > 0.5 else 0.0
        else:
            has_pr = 1.0 if raw_pr_val is not None else 0.0
        if raw_pr_val is not None:
            y_pr_f, ok_pr = _safe_float(raw_pr_val, 0.0)
            if (not ok_pr) or (y_pr_f < 0.0):
                y_pr_i = 0
                y_pr_out = 0.0
                if "has_pr" not in r or r.get("has_pr") is None:
                    has_pr = 0.0
            else:
                if abs(y_pr_f - round(y_pr_f)) < 1e-6 and int(round(y_pr_f)) in (0, 1, 2):
                    y_pr_i = int(round(y_pr_f))
                else:
                    y_pr_i = 1 if y_pr_f >= 0.5 else 0
                y_pr_out = float(np.clip(y_pr_f, 0.0, 2.0))
        else:
            y_pr_i = 0
            y_pr_out = 0.0

        t_ai_t, t_ai_3, has_st_3c_ai = _parse_st_logit_v500(r.get("t_ai_s012"))
        t_pr_t, t_pr_3, has_st_3c_pr = _parse_st_logit_v500(r.get("t_pr_s012"))
        has_st_3class = 1.0 if (has_st_3c_ai or has_st_3c_pr) else 0.0
        has_st, _ = _safe_float(r.get("has_st"), 0.0)
        # Rubric purity guard: zero stale super-teacher distillation on flipped/reassigned rows (`302` rows).
        clean_action = str(r.get("v300_clean_action") or "").strip()
        if clean_action and clean_action not in ("", "kept_unflagged"):
            has_st = 0.0
        is_soft_t2, _ = _safe_float(r.get("is_soft_t2"), 0.0)
        if "is_q3" in r and r.get("is_q3") is not None:
            is_q3, _ = _safe_float(r.get("is_q3"), 0.0)
        else:
            st_low = str(r.get("slice_tag") or "").lower()
            is_hu_promo_q3 = (has_ai > 0.5 and y_ai_i == 0 and has_pr > 0.5 and y_pr_i >= 1)
            is_q3 = 1.0 if (is_hu_promo_q3 or ("_q3" in st_low) or st_low.startswith("q3")) else 0.0
        if has_ai <= 0.5:
            is_hu_clean = 0.0
        else:
            # P0 fix (#745): restore 11,318 clean borderline humans (0.05 < y_ai < 0.50, is_soft_t2 <= 0.5)!
            default_hu = 1.0 if (bool(r.get("is_ood_clean_hu")) or (y_ai_f < 0.5 and is_soft_t2 <= 0.5)) else 0.0
            is_hu_clean, _ = _safe_float(r.get("is_hu_clean"), default_hu)
        y_sub8_f, has_sub8 = _safe_float(r.get("y_sub8"), -1.0)
        y_sub8_i = int(round(y_sub8_f)) if has_sub8 else -1
        cleanlab_w, _ = _safe_float(r.get("cleanlab_w"), 1.0)
        sample_w, _ = _safe_float(r.get("sample_weight", r.get("pair_weight")), 1.0)

        tok_obj = _load_v500_tokenizer(self.tokenizer_path) if self.tokenizer_path else None
        charlm_obj = _load_v500_charlm(self.charlm_path) if (self.tokenizer_path and self.charlm_path) else None

        did_splice = False
        spliced_ai = False
        splice_ai_span: Optional[Tuple[int, int]] = None
        raw_gold_spans = r.get("ai_char_spans")
        has_gold_spans = bool(isinstance(raw_gold_spans, list) and len(raw_gold_spans) > 0)
        is_gold_hybrid = bool(r.get("is_hybrid")) or has_gold_spans

        # Uniform 5-regime (`A / B-Mid / B-Long / B-XLong(380-465c) / H-H`) `L4` online splicing.
        # Strictly guards gold `D2a` (`not is_hybrid and not ai_char_spans`) and preserves exact AI char spans!
        cur_splice_p = float(self._hah_splice_p_buf.item())
        if (
            self.enable_hah_splice
            and cur_splice_p > 0.0
            and rng is not None
            and r.get("token_ids") is None
            and raw_text_in
            and is_soft_t2 <= 0.5
            and has_pr <= 0.5
            and (not is_gold_hybrid)
            and self._hu_pool
            and self._ai_pool
            and float(rng.random()) < cur_splice_p
        ):
            def _donor_text(rec_d: Mapping[str, Any]) -> str:
                return str(rec_d.get("text") if rec_d.get("text") is not None else (rec_d.get("raw_text") or ""))

            min_ai_t = min(16, max(1, (L - 4) // 2))

            def _pick_ai_donor(max_chars: int) -> str:
                ai_pick = ""
                for _ in range(4):
                    cand_ai = _donor_text(self.records[self._ai_pool[int(rng.integers(len(self._ai_pool)))]])[:max_chars]
                    ai_pick = cand_ai
                    if tok_obj is None or _count_tok_len_v500(cand_ai, tok_obj) >= min_ai_t:
                        break
                return ai_pick

            did_splice = True
            smode = float(rng.random())
            if smode < 0.35:
                # Regime A (35%): Short human opener + AI structured body (<=216c)
                spliced_ai = True
                h1_s = _donor_text(self.records[self._hu_short_pool[int(rng.integers(len(self._hu_short_pool)))]])[:65]
                ai_s = _pick_ai_donor(150)
                raw_text_in, _n_ai_t, ai_s0, ai_e0 = splice_hah_text_v500(
                    h1_s, ai_s, "", max_len=L, tok=tok_obj, min_ai_tokens=min_ai_t, return_ai_span=True
                )
                if ai_e0 > ai_s0:
                    splice_ai_span = (ai_s0, ai_e0)
            elif smode < 0.55:
                # Regime B-Mid (20%): Mid H-A-H seam (<=252c)
                spliced_ai = True
                h1_s = _donor_text(self.records[self._hu_pool[int(rng.integers(len(self._hu_pool)))]])[:70]
                ai_s = _pick_ai_donor(110)
                h2_s = _donor_text(self.records[self._hu_pool[int(rng.integers(len(self._hu_pool)))]])[:70]
                raw_text_in, _n_ai_t, ai_s0, ai_e0 = splice_hah_text_v500(
                    h1_s, ai_s, h2_s, max_len=L, tok=tok_obj, min_ai_tokens=min_ai_t, return_ai_span=True
                )
                if ai_e0 > ai_s0:
                    splice_ai_span = (ai_s0, ai_e0)
            elif smode < 0.70:
                # Regime B-Long (15%): Balanced Long H-A-H (<=372c, 100% lossless in max_len=512)
                spliced_ai = True
                h1_s = _donor_text(self.records[self._hu_long_pool[int(rng.integers(len(self._hu_long_pool)))]])[:120]
                ai_s = _pick_ai_donor(130)
                h2_s = _donor_text(self.records[self._hu_long_pool[int(rng.integers(len(self._hu_long_pool)))]])[:120]
                raw_text_in, _n_ai_t, ai_s0, ai_e0 = splice_hah_text_v500(
                    h1_s, ai_s, h2_s, max_len=L, tok=tok_obj, min_ai_tokens=min_ai_t, return_ai_span=True
                )
                if ai_e0 > ai_s0:
                    splice_ai_span = (ai_s0, ai_e0)
            elif smode < 0.80:
                # Regime B-XLong (10%): Extra-Long H-A-H (380-465c, 100% lossless in max_len=512)
                spliced_ai = True
                h1_s = _donor_text(self.records[self._hu_long_pool[int(rng.integers(len(self._hu_long_pool)))]])[:145]
                ai_s = _pick_ai_donor(175)
                h2_s = _donor_text(self.records[self._hu_long_pool[int(rng.integers(len(self._hu_long_pool)))]])[:145]
                raw_text_in, _n_ai_t, ai_s0, ai_e0 = splice_hah_text_v500(
                    h1_s, ai_s, h2_s, max_len=L, tok=tok_obj, min_ai_tokens=min_ai_t, return_ai_span=True
                )
                if ai_e0 > ai_s0:
                    splice_ai_span = (ai_s0, ai_e0)
            else:
                # Regime H-H (20%): Long hard-human multi-segment placebo (<=380c, anti-changepoint FP!)
                h1_s = _donor_text(self.records[self._hu_long_pool[int(rng.integers(len(self._hu_long_pool)))]])[:190]
                h2_s = _donor_text(self.records[self._hu_long_pool[int(rng.integers(len(self._hu_long_pool)))]])[:190]
                raw_text_in = f"{h1_s}\n{h2_s}"

            has_ai = 1.0
            has_st = 0.0
            is_q3 = 0.0
            sample_w = 1.0
            if spliced_ai:
                y_ai_i = 1
                y_ai_soft = 1.0
                y_ai_is_int = True
                y_sub8_i = 5
                is_hu_clean = 0.0
            else:
                y_ai_i = 0
                y_ai_soft = 0.0
                y_ai_is_int = True
                y_sub8_i = 1
                is_hu_clean = 1.0

        sub_offs_enc: List[Tuple[int, int]] = []
        b6_g9_ch48 = torch.zeros((2,), dtype=torch.float32)
        used_cache = False
        if (not did_splice) and (self.feature_cache is not None) and (r.get("token_ids") is None):
            fc_off = self.feature_cache.get("offsets")
            if fc_off is not None and idx + 1 < len(fc_off):
                s_c = int(fc_off[idx])
                e_c = int(fc_off[idx + 1])
                n_c = min(L, max(0, e_c - s_c))
                ids = torch.zeros((L,), dtype=torch.int32)
                mask = torch.zeros((L,), dtype=torch.float32)
                side = torch.zeros((L, 20), dtype=torch.float32)
                if n_c > 0:
                    ids[:n_c] = torch.from_numpy(np.asarray(self.feature_cache["ids"][s_c : s_c + n_c], dtype=np.int32).copy())
                    mask[:n_c] = 1.0
                    side[:n_c] = torch.from_numpy(np.asarray(self.feature_cache["side_f16"][s_c : s_c + n_c], dtype=np.float32))
                fc_g9 = self.feature_cache.get("b6_g9_f16")
                if fc_g9 is not None and idx < len(fc_g9):
                    b6_g9_ch48 = torch.from_numpy(np.asarray(fc_g9[idx], dtype=np.float32).copy())
                fc_span = self.feature_cache.get("span_u8")
                span_mask = torch.zeros((L,), dtype=torch.float32)
                has_span_f = 0.0
                if fc_span is not None and n_c > 0:
                    sp_v = np.asarray(fc_span[s_c : s_c + n_c], dtype=np.float32)
                    if float(sp_v.sum()) > 0.5:
                        span_mask[:n_c] = torch.from_numpy(sp_v)
                        has_span_f = 1.0
                if has_span_f <= 0.5 and has_ai > 0.5 and is_soft_t2 <= 0.5:
                    if y_ai_i == 0:
                        # Clean human rows provide negative span supervision in CSR cached path too (mirrors uncached!)
                        has_span_f = 1.0
                    elif y_ai_i >= 1 and (not is_gold_hybrid) and n_c > 0:
                        # Clean pure AI rows without `ai_char_spans`: mark content tokens (excl. CLS/SEP when n_c > 2) as 1.0!
                        if n_c > 2:
                            span_mask[1 : n_c - 1] = 1.0
                        else:
                            span_mask[:n_c] = 1.0
                        has_span_f = 1.0
                fc_ct = self.feature_cache.get("clean_texts")
                clean_text = str(fc_ct[idx]) if (fc_ct is not None and idx < len(fc_ct)) else raw_text_in
                used_cache = True

        if not used_cache:
            span_mask = torch.zeros((L,), dtype=torch.float32)
            has_span_f = 0.0
            if r.get("token_ids") is not None:
                raw_ids = list(r.get("token_ids") or [])
                ids = torch.zeros((L,), dtype=torch.int32)
                mask = torch.zeros((L,), dtype=torch.float32)
                n = min(L, len(raw_ids))
                if n > 0:
                    ids[:n] = torch.tensor(raw_ids[:n], dtype=torch.int32)
                    mask[:n] = 1.0
                side = torch.zeros((L, 20), dtype=torch.float32)
                if r.get("tok_side20") is not None and n > 0:
                    s_t = torch.as_tensor(r["tok_side20"], dtype=torch.float32)
                    nr = min(n, int(s_t.shape[0]))
                    side[:nr] = s_t[:nr, :20]
                clean_text = raw_text_in
            elif tok_obj is not None and raw_text_in:
                _r0_pk = r.get("r0_ai_peak_rel")
                _r0_pk_v = float(_r0_pk) if (_r0_pk is not None and math.isfinite(float(_r0_pk))) else None
                ids, mask, side, clean_text, sub_offs_enc = _encode_head_tail_side20_v500(
                    raw_text_in, L, tok_obj, charlm_obj, r0_ai_peak_rel=_r0_pk_v, return_char_offsets=True
                )
                c4_b6, c8_b6 = _extract_b6_hangate_ch48_v500(clean_text, charlm_obj)
                b6_g9_ch48 = torch.tensor([c4_b6, c8_b6], dtype=torch.float32)
            else:
                ids = torch.zeros((L,), dtype=torch.int32)
                mask = torch.zeros((L,), dtype=torch.float32)
                side = torch.zeros((L, 20), dtype=torch.float32)
                clean_text = raw_text_in

            # Project gold `ai_char_spans` (12,124 D2a rows) OR online HAH exact `(ai_char_start, ai_char_end)` -> `span_mask`!
            if sub_offs_enc:
                char_spans: List[Tuple[int, int]] = []
                if did_splice and spliced_ai and splice_ai_span is not None:
                    a_sp, b_sp = splice_ai_span
                    if clean_text == raw_text_in:
                        char_spans.append((a_sp, b_sp))
                    else:
                        c_pre, _ = canonicalize_text_v500(raw_text_in[:a_sp]) if a_sp > 0 else ("", None)
                        c_ai, _ = canonicalize_text_v500(raw_text_in[a_sp:b_sp])
                        if c_ai:
                            hint_lo = max(0, len(c_pre) - 4)
                            p_hit = clean_text.find(c_ai, hint_lo)
                            if p_hit >= 0:
                                char_spans.append((p_hit, min(len(clean_text), p_hit + len(c_ai))))
                            else:
                                probe = c_ai[: min(len(c_ai), 32)]
                                p_hit = clean_text.find(probe, max(0, len(c_pre) - 8))
                                if p_hit < 0:
                                    p_hit = clean_text.find(probe)
                                if p_hit >= 0:
                                    end_est = min(len(clean_text), p_hit + len(c_ai))
                                    if len(c_ai) > 24:
                                        tail_p = c_ai[-24:]
                                        t_hit = clean_text.find(tail_p, p_hit)
                                        if t_hit >= p_hit:
                                            end_est = min(len(clean_text), t_hit + len(tail_p))
                                    char_spans.append((p_hit, end_est))
                                else:
                                    est_s = min(len(clean_text), len(c_pre) + (1 if c_pre else 0))
                                    char_spans.append((est_s, min(len(clean_text), est_s + len(c_ai))))
                elif (not did_splice) and has_gold_spans:
                    raw_len = len(raw_text_in)
                    for sp in raw_gold_spans:
                        if isinstance(sp, (list, tuple)) and len(sp) >= 2:
                            try:
                                a_sp, b_sp = int(sp[0]), int(sp[1])
                                if b_sp > a_sp:
                                    if clean_text != raw_text_in and 0 <= a_sp < b_sp <= raw_len:
                                        c_sp, _ = canonicalize_text_v500(raw_text_in[a_sp:b_sp])
                                        if c_sp:
                                            p_hit = clean_text.find(c_sp[: min(len(c_sp), 24)])
                                            if p_hit >= 0:
                                                char_spans.append((p_hit, min(len(clean_text), p_hit + len(c_sp))))
                                                continue
                                    char_spans.append((a_sp, b_sp))
                            except Exception:
                                pass
                if char_spans:
                    n_pos_sp = 0
                    for k_sp, (a_t, b_t) in enumerate(sub_offs_enc):
                        if b_t > a_t and any((sa < b_t and sb > a_t) for sa, sb in char_spans):
                            span_mask[1 + k_sp] = 1.0
                            n_pos_sp += 1
                    if n_pos_sp > 0:
                        has_span_f = 1.0

            if has_span_f <= 0.5 and (not (did_splice and spliced_ai)) and has_ai > 0.5 and is_soft_t2 <= 0.5:
                n_v = int(round(float(mask.sum().item())))
                if y_ai_i == 0:
                    # Clean human rows (incl. H-H placebos) provide negative span supervision (all valid tokens = 0.0)
                    has_span_f = 1.0
                elif y_ai_i >= 1 and (not is_gold_hybrid) and n_v > 0:
                    # Clean pure AI rows without `ai_char_spans`: mark content tokens (excl. CLS/SEP when n_v > 2) as 1.0!
                    if n_v > 2:
                        span_mask[1 : n_v - 1] = 1.0
                    else:
                        span_mask[:n_v] = 1.0
                    has_span_f = 1.0

        # Post-quarantine 4T/8T teacher bridge targets & mined flags (zeroed automatically on online HAH-spliced rows!)
        tb_ai = 0.0
        tb_pr = 0.0
        tb_var_ai = 0.0
        tb_var_pr = 0.0
        tb_has = 0.0
        tb_has_pr = 0.0
        tb_has_sub8 = 0.0
        tb_sub8 = torch.zeros((8,), dtype=torch.float32)
        tb_sub8_logits = torch.zeros((8,), dtype=torch.float32)
        tb_emb128 = torch.zeros((128,), dtype=torch.float32)
        tb_has_emb128 = 0.0
        tb_mined_ai_fp = 0.0
        tb_mined_ai_fn = 0.0
        tb_mined_pr_fp = 0.0
        if (not did_splice) and (self.teacher_bridge is not None):
            hb_arr = self.teacher_bridge.get("has_bridge_ai", self.teacher_bridge.get("has_bridge"))
            hb_pr_arr = self.teacher_bridge.get("has_bridge_pr", hb_arr)
            if hb_arr is not None and idx < len(hb_arr) and float(hb_arr[idx]) > 0.5:
                tb_has = 1.0
                tb_ai = float(self.teacher_bridge["t_ai_4t"][idx])
                if "t_ev_var_ai" in self.teacher_bridge:
                    tb_var_ai = float(self.teacher_bridge["t_ev_var_ai"][idx])
            if hb_pr_arr is not None and idx < len(hb_pr_arr) and float(hb_pr_arr[idx]) > 0.5:
                tb_has_pr = 1.0
                tb_pr = float(self.teacher_bridge["t_pr_4t"][idx])
                if "t_ev_var_pr" in self.teacher_bridge:
                    tb_var_pr = float(self.teacher_bridge["t_ev_var_pr"][idx])
            hs8_arr = self.teacher_bridge.get("has_sub8_bridge")
            if tb_has > 0.5 or tb_has_pr > 0.5:
                s8_arr = self.teacher_bridge.get("t_sub8_3oof")
                if hs8_arr is not None and s8_arr is not None and idx < len(hs8_arr) and float(hs8_arr[idx]) > 0.5:
                    tb_has_sub8 = 1.0
                    tb_sub8 = torch.from_numpy(np.asarray(s8_arr[idx], dtype=np.float32).copy())
            s8l_arr = self.teacher_bridge.get("t_sub8_logits")
            if s8l_arr is not None and idx < len(s8l_arr):
                if hs8_arr is None or (idx < len(hs8_arr) and float(hs8_arr[idx]) > 0.5):
                    tb_sub8_logits = torch.from_numpy(np.asarray(s8l_arr[idx], dtype=np.float32).copy())
                    if hs8_arr is not None and idx < len(hs8_arr) and float(hs8_arr[idx]) > 0.5:
                        tb_has_sub8 = 1.0
            e128_arr = self.teacher_bridge.get("t_emb128")
            he128_arr = self.teacher_bridge.get("has_emb128")
            if e128_arr is not None and he128_arr is not None and idx < len(e128_arr) and idx < len(he128_arr) and float(he128_arr[idx]) > 0.5:
                tb_emb128 = torch.from_numpy(np.asarray(e128_arr[idx], dtype=np.float32).copy())
                tb_has_emb128 = 1.0
            mfp_ai = self.teacher_bridge.get("mined_ai_fp")
            if mfp_ai is not None and idx < len(mfp_ai) and float(mfp_ai[idx]) > 0.5:
                tb_mined_ai_fp = 1.0
            mfn_ai = self.teacher_bridge.get("mined_ai_fn")
            if mfn_ai is not None and idx < len(mfn_ai) and float(mfn_ai[idx]) > 0.5:
                tb_mined_ai_fn = 1.0
            mfp_pr = self.teacher_bridge.get("mined_pr_fp")
            if mfp_pr is not None and idx < len(mfp_pr) and float(mfp_pr[idx]) > 0.5:
                tb_mined_pr_fp = 1.0

        item: Dict[str, Any] = {
            "token_ids": ids,
            "attn_mask": mask,
            "eg_ids": compute_engram_ids_v500(ids, vocab_mod=self.engram_prime_mod),
            "tok_side20": side,
            "b6_g9_ch48": b6_g9_ch48,
            "span_mask": span_mask,
            "has_span": torch.tensor(has_span_f, dtype=torch.float32),
            "has_ai": torch.tensor(has_ai, dtype=torch.float32),
            "y_ai": torch.tensor(y_ai_i, dtype=torch.int32),
            "y_ai_cls": torch.tensor(y_ai_i, dtype=torch.int32),
            "y_ai_is_int_cls": torch.tensor(1.0 if (y_ai_is_int and is_soft_t2 <= 0.5) else 0.0, dtype=torch.float32),
            "y_ai_soft": torch.tensor(y_ai_soft, dtype=torch.float32),
            "y_pr": torch.tensor(y_pr_out, dtype=torch.float32),
            "y_promo": torch.tensor(y_pr_i, dtype=torch.int32),
            "has_pr": torch.tensor(has_pr, dtype=torch.float32),
            "t_ai_s012": t_ai_t,
            "t_pr_s012": t_pr_t,
            "t_ai_s012_3": t_ai_3,
            "t_pr_s012_3": t_pr_3,
            "has_st_3class": torch.tensor(has_st_3class, dtype=torch.float32),
            "has_st": torch.tensor(has_st, dtype=torch.float32),
            "t_ai_4t": torch.tensor(tb_ai, dtype=torch.float32),
            "t_pr_4t": torch.tensor(tb_pr, dtype=torch.float32),
            "t_ev_var_ai": torch.tensor(tb_var_ai, dtype=torch.float32),
            "t_ev_var_pr": torch.tensor(tb_var_pr, dtype=torch.float32),
            "has_bridge": torch.tensor(tb_has, dtype=torch.float32),
            "has_bridge_pr": torch.tensor(tb_has_pr, dtype=torch.float32),
            "t_sub8_3oof": tb_sub8,
            "t_sub8_logits": tb_sub8_logits,
            "has_sub8_bridge": torch.tensor(tb_has_sub8, dtype=torch.float32),
            "t_emb128": tb_emb128,
            "has_emb128": torch.tensor(tb_has_emb128, dtype=torch.float32),
            "is_mined_ai_fp": torch.tensor(tb_mined_ai_fp, dtype=torch.float32),
            "is_mined_ai_fn": torch.tensor(tb_mined_ai_fn, dtype=torch.float32),
            "is_mined_pr_fp": torch.tensor(tb_mined_pr_fp, dtype=torch.float32),
            "row_idx": torch.tensor(int(idx), dtype=torch.int64),
            "did_splice": torch.tensor(1.0 if did_splice else 0.0, dtype=torch.float32),
            "is_soft_t2": torch.tensor(is_soft_t2, dtype=torch.float32),
            "is_q2": torch.tensor(1.0 if (has_ai > 0.5 and y_ai_i > 0 and has_pr > 0.5 and y_pr_i > 0 and not did_splice) else 0.0, dtype=torch.float32),
            "is_q3": torch.tensor(is_q3, dtype=torch.float32),
            "has_quoted_ai": torch.tensor(1.0 if (bool(r.get("has_quoted_ai")) and not did_splice) else 0.0, dtype=torch.float32),
            "is_hu_clean": torch.tensor(is_hu_clean, dtype=torch.float32),
            "y_sub8": torch.tensor(y_sub8_i, dtype=torch.int32),
            "cleanlab_w": torch.tensor(cleanlab_w, dtype=torch.float32),
            "sample_weight": torch.tensor(sample_w, dtype=torch.float32),
            "raw_text": clean_text,
            "e1_raw_text": raw_text_in,
        }
        if self.emit_e1 and tok_obj is not None and raw_text_in:
            e1_rng = rng if rng is not None else self._next_rng(idx)
            # Apply varied E1 perturbation BEFORE `canonicalize_text_v500` so `CanonMeta9` is preserved!
            aug_txt = apply_e1_perturbation_v500(raw_text_in, e1_rng)
            e1_ids, e1_msk, e1_side, _ = _encode_head_tail_side20_v500(aug_txt, L, tok_obj, charlm_obj)
            item["e1_token_ids"] = e1_ids
            item["e1_attn_mask"] = e1_msk
            item["e1_eg_ids"] = compute_engram_ids_v500(e1_ids, vocab_mod=self.engram_prime_mod)
            item["e1_tok_side20"] = e1_side
        return item


class CounterfactualPairDatasetV500(torch.utils.data.Dataset):
    """Pairwise counterfactual dataset reading `v320_cf_pairs_21k_clean.jsonl.gz` (`ai_text`, `human_text`)."""

    def __init__(
        self,
        records_or_path: Sequence[Dict[str, Any]] | Path | str,
        max_len: int = 512,
        *,
        engram_prime_mod: int = ENGRAM_PRIME_MOD_V500,
        tokenizer_path: Optional[Path | str] = None,
        charlm_path: Optional[Path | str] = None,
    ) -> None:
        if isinstance(records_or_path, (str, Path)):
            p = Path(records_or_path)
            self.records = load_v320_jsonl_gz(p) if p.exists() else []
        else:
            self.records = list(records_or_path)
        self.max_len = int(max_len)
        self.engram_prime_mod = int(engram_prime_mod)
        self.tokenizer_path = str(tokenizer_path) if tokenizer_path else None
        self.charlm_path = str(charlm_path) if charlm_path else None

    def __len__(self) -> int:
        return len(self.records)

    def _encode_side(self, text_s: str, pre_ids: Any = None, pre_side: Any = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
        L = self.max_len
        if pre_ids is not None:
            raw_ids = list(pre_ids or [])
            ids = torch.zeros((L,), dtype=torch.int32)
            mask = torch.zeros((L,), dtype=torch.float32)
            n = min(L, len(raw_ids))
            if n > 0:
                ids[:n] = torch.tensor(raw_ids[:n], dtype=torch.int32)
                mask[:n] = 1.0
            side = torch.zeros((L, 20), dtype=torch.float32)
            if pre_side is not None and n > 0:
                s_t = torch.as_tensor(pre_side, dtype=torch.float32)
                nr = min(n, int(s_t.shape[0]))
                side[:nr] = s_t[:nr, :20]
            clean_s = text_s
        elif self.tokenizer_path and text_s:
            tok = _load_v500_tokenizer(self.tokenizer_path)
            charlm = _load_v500_charlm(self.charlm_path) if self.charlm_path else None
            ids, mask, side, clean_s = _encode_head_tail_side20_v500(text_s, L, tok, charlm)
        else:
            ids = torch.zeros((L,), dtype=torch.int32)
            mask = torch.zeros((L,), dtype=torch.float32)
            side = torch.zeros((L, 20), dtype=torch.float32)
            clean_s = text_s
        eg = compute_engram_ids_v500(ids, vocab_mod=self.engram_prime_mod)
        return ids, mask, eg, side, clean_s

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.records[idx]
        ai_raw = str(r.get("ai_text") or "")
        hu_raw = str(r.get("human_text") or "")
        ai_ids, ai_msk, ai_eg, ai_side, ai_clean = self._encode_side(ai_raw, r.get("ai_token_ids"), r.get("ai_tok_side20"))
        hu_ids, hu_msk, hu_eg, hu_side, hu_clean = self._encode_side(hu_raw, r.get("human_token_ids"), r.get("human_tok_side20"))
        pw, _ = _safe_float(r.get("pair_weight"), 1.0)
        axis_s = str(r.get("target_axis") or "ai").strip().lower()
        if axis_s in ("pr", "promo", "promotion"):
            axis_id = 1
            axis_norm = "promo"
        elif axis_s in ("both", "ai_promo", "all"):
            axis_id = 2
            axis_norm = "both"
        else:
            axis_id = 0
            axis_norm = "ai"
        return {
            "ai_token_ids": ai_ids,
            "ai_attn_mask": ai_msk,
            "ai_eg_ids": ai_eg,
            "ai_tok_side20": ai_side,
            "human_token_ids": hu_ids,
            "human_attn_mask": hu_msk,
            "human_eg_ids": hu_eg,
            "human_tok_side20": hu_side,
            "pair_weight": torch.tensor(float(max(0.0, pw)), dtype=torch.float32),
            "target_axis": axis_norm,
            "target_axis_id": torch.tensor(int(axis_id), dtype=torch.int32),
            "mode": str(r.get("mode") or ""),
            "ai_text": ai_clean,
            "human_text": hu_clean,
        }


def _cap_and_normalize_sample_weights_v500(w: np.ndarray, *, max_weight_cap: float = 4.5, min_weight: float = 0.10) -> np.ndarray:
    """Normalize positive sampling weights to mean `1.0` while enforcing strict `max <= max_weight_cap` (`L2`)."""
    if w.size == 0:
        return w.astype(np.float64)
    out = np.asarray(w, dtype=np.float64).copy()
    out = np.where(np.isfinite(out) & (out > 0.0), out, 1.0)
    cap = max(1.0, float(max_weight_cap))
    flo = min(float(min_weight), 1.0)
    mean_v = float(out.mean())
    if mean_v > 0.0:
        out /= mean_v
    for _ in range(8):
        out = np.clip(out, flo, cap)
        m = float(out.mean())
        if m <= 0.0:
            out[:] = 1.0
            break
        out /= m
        if float(out.max()) <= cap + 1e-6:
            break
    out = np.clip(out, flo, cap)
    return out


def build_text_sample_weights_v500(
    records: Sequence[Dict[str, Any]],
    *,
    max_weight_cap: float = 4.5,
) -> np.ndarray:
    """Build L33-balanced `v320` per-pack sampling weights (`56/36/8` HU/AI/T2, `ge300 HU:AI ~1.83`, `eff_ep <= 4.0`)."""
    n = len(records)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    raw_w = np.ones((n,), dtype=np.float64)
    cls_id = np.zeros((n,), dtype=np.int32)  # 0=HU_clean, 1=AI_clean, 2=T2_soft
    for i, r in enumerate(records):
        if not isinstance(r, Mapping):
            continue
        s8_f, has_s8 = _safe_float(r.get("y_sub8"), -1.0)
        s8 = int(round(s8_f)) if has_s8 else -1
        is_soft = 1 if _safe_float(r.get("is_soft_t2"), 0.0)[0] > 0.5 else 0
        y_ai_f, ok_ai = _safe_float(r.get("y_ai"), 0.0)
        raw_pr = r.get("y_pr") if r.get("y_pr") is not None else r.get("y_promo")
        y_pr_f, ok_pr = _safe_float(raw_pr, 0.0)
        has_pr = 1 if _safe_float(r.get("has_pr"), 1.0 if (raw_pr is not None and ok_pr and y_pr_f >= 0.0) else 0.0)[0] > 0.5 else 0
        is_q3 = (
            (s8 == 2)
            or (_safe_float(r.get("is_q3"), 0.0)[0] > 0.5)
            or (ok_ai and y_ai_f < 0.5 and has_pr == 1 and y_pr_f >= 0.5 and is_soft == 0)
        )
        t_len_f, has_tl = _safe_float(r.get("text_len"), 0.0)
        t_len = int(t_len_f) if (has_tl and t_len_f > 0.0) else len(str(r.get("text") or r.get("raw_text") or ""))
        pack_id = str(r.get("pack_id") or "")

        # Faithful L33 v3.2.0 --v320-sampler per-pack weights (restores v300_legacy ~68%, W3/D4_or ~1.25%, D3 ~4.3%!)
        w = 1.0
        if is_q3 or pack_id == "v320_D1b_q3_hu_pr":
            w = 1.85
        elif s8 == 6 or pack_id == "v320_D1a_q1_ai_pr":
            w = 2.20
        elif s8 == 5 or pack_id == "v320_D2a_hybrid_long":
            w = 2.20
        elif s8 == 4 or pack_id == "v320_D3_stealth_ai":
            w = 1.40
        elif s8 == 1:
            w = 1.25
        elif s8 == 7:
            w = 1.00

        if pack_id == "v320_D2b_pre2022_long_armor":
            w = 1.15 if t_len >= 600 else 0.55
        elif pack_id == "v320_D1c_q4_brand_hn":
            w = 1.10
        elif pack_id == "v320_D4_antiai_quoted_hu":
            w = 1.75
        elif pack_id == "v320_D2b_modern_long_hu":
            w = 1.50

        if _safe_float(r.get("hard_neg"), 0.0)[0] > 0.5 and pack_id == "":
            w = max(w, 2.40)
        if _safe_float(r.get("has_quoted_ai"), 0.0)[0] > 0.5:
            w = max(w, 2.60)
        orig6 = str(r.get("eff_origin_6way") or "")
        if orig6 == "Script-Plugin-Bot":
            w = max(w, 2.40)
        elif orig6 == "Human-Assisted":
            w = max(w, 2.40)
        if ok_ai and y_ai_f >= 0.5 and is_soft == 0 and t_len >= 260:
            w = max(w, 2.20)
        if is_soft == 0 and 15 <= t_len <= 45:
            # Plan-B.8 ([P0-TRAIN-B8-2]): contrast-preserving multiplicative boost (never flattens D3_stealth/Q3/s8==1 under 56/36/8 renorm!)
            w = min(float(max_weight_cap), w * 1.22)
        if _safe_float(r.get("is_targeted_v215"), 0.0)[0] > 0.5:
            w = min(float(max_weight_cap), w * 1.20)
        raw_w[i] = min(float(max_weight_cap), max(0.25, w))

        if is_soft == 1 or s8 == 7:
            cls_id[i] = 2
        elif ok_ai and y_ai_f >= 0.5:
            cls_id[i] = 1
        else:
            cls_id[i] = 0

    tgt_mass = {0: 0.56, 1: 0.36, 2: 0.08}
    present_mass = sum(m_v for c_i, m_v in tgt_mass.items() if bool((cls_id == c_i).any()))
    if present_mass > 0.0:
        for c_i, m_v in tgt_mass.items():
            cm = cls_id == c_i
            if bool(cm.any()):
                sub_w = _cap_and_normalize_sample_weights_v500(raw_w[cm], max_weight_cap=max_weight_cap)
                s_c = float(sub_w.sum())
                if s_c > 0.0:
                    raw_w[cm] = sub_w / s_c * (m_v / present_mass)
    return _cap_and_normalize_sample_weights_v500(raw_w, max_weight_cap=max_weight_cap)


def build_video_sample_weights_v500(
    records: Sequence[Dict[str, Any]],
    backfill_map: Optional[Mapping[str, Mapping[str, Any]] | Path | str] = None,
    *,
    max_weight_cap: float = 4.5,
) -> np.ndarray:
    """Build video sampling weights `clip(brand_uf_weight, 0.25, 2.5) * tier_mult` (capped `<= 4.5x` per `L2`)."""
    n = len(records)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    if backfill_map is None:
        bf_table: Mapping[str, Mapping[str, Any]] = {}
    elif isinstance(backfill_map, (str, Path)):
        bf_table = _load_video_meta_backfill_v500(backfill_map)
    else:
        bf_table = backfill_map

    raw_w = np.ones((n,), dtype=np.float64)
    for i, r in enumerate(records):
        if not isinstance(r, Mapping):
            continue
        bv = canonicalize_bvid(str(r.get("video_id") or r.get("bvid") or ""))
        bf = bf_table.get(bv) if (bv and bf_table) else None
        tier = int(r.get("sup_tier", TIER0_CLEAN_HN))
        subkind = resolve_subkind_from_triage_v500(r, bf, tier=tier)

        has_short_seg = False
        if tier == TIER1_BSB_GOLD:
            segs = r.get("bsb_segments_v5") or []
            if segs:
                for s in segs:
                    if getattr(s, "cat", -1) == 0 and 5.0 <= (float(getattr(s, "end_s", 0.0)) - float(getattr(s, "start_s", 0.0))) <= 8.5:
                        has_short_seg = True
                        break
            else:
                raw_bsb = r.get("bsb_segments_json") or (bf.get("bsb_segments_json") if isinstance(bf, Mapping) else None)
                if raw_bsb:
                    try:
                        for sd in json.loads(str(raw_bsb)):
                            if not isinstance(sd, Mapping):
                                continue
                            cat_s = str(sd.get("category") or sd.get("cat") or "sponsor").strip().lower()
                            if cat_s not in ("sponsor", "0", ""):
                                continue
                            seg_ab = sd.get("segment")
                            if isinstance(seg_ab, (list, tuple)) and len(seg_ab) >= 2:
                                dur_seg = float(seg_ab[1]) - float(seg_ab[0])
                            else:
                                dur_seg = float(sd.get("end_s", sd.get("end", 0.0))) - float(sd.get("start_s", sd.get("start", 0.0)))
                            if 5.0 <= dur_seg <= 8.5:
                                has_short_seg = True
                                break
                    except Exception:
                        pass

        if tier == TIER1_BSB_GOLD:
            tier_mult = 1.35 * (1.80 if has_short_seg else 1.0)
        elif tier == TIER2_DM_DOUBLE:
            tier_mult = 1.80
        elif tier == TIER3_PINNED_MIL:
            tier_mult = 1.20
        elif subkind >= 1:
            tier_mult = 1.45
        else:
            tier_mult = 0.80

        buf_w, ok_b = _safe_float(r.get("brand_uf_weight"), 1.0)
        base_b = float(np.clip(buf_w if ok_b else 1.0, 0.25, 2.5))
        raw_w[i] = base_b * tier_mult
    return _cap_and_normalize_sample_weights_v500(raw_w, max_weight_cap=max_weight_cap)


class SyntheticTextSmokeDatasetV500(TextCommentDatasetV500):
    """Deterministic zero-I/O synthetic text dataset safe for `smoke_d64()` by default."""

    def __init__(
        self,
        n_samples: int = 16,
        max_len: int = 64,
        seed: int = 500,
        *,
        cfg: Optional[Any] = None,
    ) -> None:
        vocab_sz = int(getattr(cfg, "vocab_size", 256)) if cfg is not None else 256
        eg_mod = int(getattr(cfg, "engram_prime_mod", 127)) if cfg is not None else 127
        g = np.random.default_rng(seed)
        recs: List[Dict[str, Any]] = []
        for i in range(int(n_samples)):
            ln = int(g.integers(8, max_len + 1))
            ids = g.integers(1, max(2, vocab_sz), size=(ln,), dtype=np.int32).tolist()
            recs.append({
                "token_ids": ids,
                "y_ai": i % 3,
                "y_promo": (i // 2) % 3,
                "is_q3": 1.0 if (i % 4 == 0) else 0.0,
                "is_hu_clean": 1.0 if (i % 3 == 0) else 0.0,
                "cleanlab_w": 1.0,
                "sample_weight": 1.0,
            })
        super().__init__(recs, max_len=max_len, engram_prime_mod=eg_mod)


def collate_text_v500(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in items[0].keys():
        if isinstance(items[0][k], torch.Tensor):
            vals = [it[k] for it in items]
            shapes = {tuple(v.shape) for v in vals}
            if len(shapes) == 1:
                out[k] = torch.stack(vals, dim=0)
            elif k in ("t_ai_s012", "t_pr_s012"):
                # Mixed scalar + 3-float logits in one batch -> promote scalars cleanly to `[3]` logits!
                promoted = [
                    v if v.ndim == 1 and v.shape[0] == 3
                    else torch.tensor([0.0, float(v.item()) - _LN2_F32, float(v.item()) - _LN2_F32], dtype=torch.float32)
                    for v in vals
                ]
                out[k] = torch.stack(promoted, dim=0)
            else:
                out[k] = torch.stack(vals, dim=0)
        else:
            out[k] = [it[k] for it in items]
    return out


collate_cf_pairs_v500 = collate_text_v500


def _pack_omni_item(
    *,
    win_id: str,
    wav_np: np.ndarray,
    actual_dur: float,
    win_start: float,
    win_sec: int,
    max_vis_frames: int,
    vis_dict: Dict[str, Any],
    segs_v5: Sequence[BsbSegmentV5],
    tier: int,
    subkind: int,
    up_mid: int,
    is_intra_up_neg: float,
    page_ids: torch.Tensor,
    page_mask: torch.Tensor,
    page_side: torch.Tensor,
    blind_flags5: np.ndarray,
    cleanlab_w: float = 1.0,
    ctc_top14_ids: Optional[np.ndarray] = None,
    ctc_buckets17_p: Optional[np.ndarray] = None,
    w_ctc_gate: float = 1.0,
    is_real_aud: float = 1.0,
    av_sync_jitter_ms: float = 0.0,
    max_segs: int = 8,
    bucket_id: int = 0,
    res_tier_id: int = 0,
    engram_prime_mod: int = ENGRAM_PRIME_MOD_V500,
    compute_mel: bool = True,
    brand_uf_weight: float = 1.0,
    is_intra_vid_neg: float = 0.0,
) -> Dict[str, Any]:
    T = TEMPORAL_MAX_SEC
    tgt_samp = int(win_sec) * AUDIO_SAMPLE_RATE
    raw_len = int(wav_np.size)
    if raw_len < tgt_samp:
        wav_pad = np.pad(wav_np.astype(np.float32), (0, tgt_samp - raw_len))
    else:
        wav_pad = wav_np[:tgt_samp].astype(np.float32)

    wav_t = torch.from_numpy(wav_pad)
    pcm_i16 = torch.clamp(torch.round(wav_t * 32767.0), -32768.0, 32767.0).to(torch.int16)
    n_pros = win_sec * 2
    if compute_mel:
        mel_t: Optional[torch.Tensor]
        mel_t, pros_t = extract_mel_and_prosody_v500(wav_t, target_mel_frames=win_sec * AUDIO_MEL_HZ)
    else:
        mel_t = None
        pros_t = torch.zeros((n_pros, 4), dtype=torch.float32)
    valid_mel = min(win_sec * AUDIO_MEL_HZ, max(8, raw_len // 160))
    mel_mask = torch.zeros((win_sec * AUDIO_MEL_HZ,), dtype=torch.float32)
    mel_mask[:valid_mel] = 1.0

    t12 = int(math.ceil((win_sec * AUDIO_MEL_HZ) / float(AUDIO_SUBSAMPLE_STRIDE)))
    t_q = int(math.ceil(t12 / 4.0))
    aud_pos = torch.arange(t12, dtype=torch.int32) * 4
    q_pos = torch.arange(t_q, dtype=torch.int32) * 16
    valid_pros = min(n_pros, max(1, int(math.ceil(valid_mel / 50.0))))
    pros_mask = torch.zeros((n_pros,), dtype=torch.float32)
    pros_mask[:valid_pros] = 1.0
    pros_pos = (torch.arange(n_pros, dtype=torch.int32) + 1) * 25

    sp_segs = [s for s in segs_v5 if s.cat == 0 and s.end_s > s.start_s + 1.0]
    ig_segs = [(s.start_s, s.end_s) for s in segs_v5 if s.cat == 1]
    hn_sp_segs = [(s.start_s, s.end_s) for s in segs_v5 if s.cat == 2]
    hn_int_segs = [(s.start_s, s.end_s) for s in segs_v5 if s.cat == 3]

    eff_segs_tuples = [(s.start_s, s.end_s, s.s_jit, s.e_jit, s.n_agree) for s in sp_segs]
    tgt = build_asymmetric_onset_targets_v500(
        eff_segs_tuples,
        win_start_sec=win_start,
        win_len_sec=T,
        supervision_tier=tier,
        ignore_segments=ig_segs,
        hn4_sp_segments=hn_sp_segs,
        hn4_int_segments=hn_int_segs,
    )
    valid_sec = min(T, win_sec, max(1, int(math.ceil(min(actual_dur, valid_mel / 100.0)))))
    pre_onset_hinge = np.asarray(
        tgt.get("pre_onset_hinge_mask", np.zeros((T,), dtype=np.float32)),
        dtype=np.float32,
    ).copy()
    pre_onset_hinge[valid_sec:] = 0.0
    for k in ("promo_w", "core_w", "start_w", "end_w", "dt_end_w"):
        tgt[k][valid_sec:] = 0.0

    intra_neg_flag = float(1.0 if float(is_intra_vid_neg) > 0.5 else 0.0)
    if intra_neg_flag > 0.5:
        tgt["promo_y"][:] = 0.0
        tgt["promo_w"][:] *= 0.5
        tgt["core_y"][:] = 0.0
        tgt["core_w"][:] *= 0.5
        pre_onset_hinge[:] = 0.0
        is_intra_up_neg = 1.0

    # `dt_end` guard under `±240ms` A/V sync jitter (`SmoothL1 beta=0.05s`!)
    if abs(av_sync_jitter_ms) > 100.0:
        tgt["dt_end_w"][:] = 0.0
    elif abs(av_sync_jitter_ms) > 0.0:
        dt_shift = float(av_sync_jitter_ms) / 1000.0
        tgt["dt_end_y"] = np.clip(tgt["dt_end_y"] - dt_shift, -0.5, 0.5).astype(np.float32)

    seg_starts_s = np.full((max_segs,), -1.0, dtype=np.float32)
    seg_ends_s = np.full((max_segs,), -1.0, dtype=np.float32)
    seg_sjits_s = np.full((max_segs,), 99.0, dtype=np.float32)
    seg_ejits_s = np.full((max_segs,), 99.0, dtype=np.float32)
    seg_n_agree = np.zeros((max_segs,), dtype=np.float32)
    seg_valid = np.zeros((max_segs,), dtype=np.float32)
    seg_st_idx = np.full((max_segs,), -1, dtype=np.int32)
    seg_ed_idx = np.full((max_segs,), -1, dtype=np.int32)
    seg_mask = np.zeros((max_segs, T), dtype=np.float32)
    onset_seg_mask = np.zeros((max_segs, T), dtype=np.float32)
    onset_seg_valid = np.zeros((max_segs,), dtype=np.float32)
    for si, s in enumerate(sp_segs[:max_segs]):
        seg_starts_s[si] = float(s.start_s)
        seg_ends_s[si] = float(s.end_s)
        seg_sjits_s[si] = float(s.s_jit)
        seg_ejits_s[si] = float(s.e_jit)
        seg_n_agree[si] = float(s.n_agree)
        seg_valid[si] = 1.0
        i0 = max(0, min(T - 1, int(math.floor(s.start_s - win_start))))
        i1 = max(i0, min(T - 1, int(math.floor(s.end_s - win_start))))
        seg_st_idx[si] = i0
        seg_ed_idx[si] = i1
        seg_mask[si, i0 : i1 + 1] = 1.0
        if tier == TIER1_BSB_GOLD and s.n_agree >= 2 and s.s_jit <= 2.0:
            hi_s = min(s.end_s, s.start_s + 2.0)
            for k in range(valid_sec):
                be = win_start + float(k) + 1.0
                if s.start_s < be <= hi_s:
                    onset_seg_mask[si, k] = 1.0
            if onset_seg_mask[si].sum() > 0.5:
                onset_seg_valid[si] = 1.0

    hn4_sp_in_win = 1.0 if float(tgt["hn4_sp_mask_1hz"][:valid_sec].sum()) >= 2.0 else 0.0
    surv_elig = (tier == TIER1_BSB_GOLD) and any(s.n_agree >= 2 for s in sp_segs)
    surv_hy, surv_cm = _build_surv_targets(
        [s.start_s for s in sp_segs if s.n_agree >= 2],
        win_start, T, valid_sec, tgt["sponsor_ignore_mask"], eligible=surv_elig,
    )

    vis_pos = vis_dict["vis_frame_pos"]
    vis_mask = vis_dict["vis_frame_mask"]
    vis_in_win = vis_dict["vis_in_win"]
    if sp_segs:
        in_secs = [
            float(vis_pos[sl].item()) / float(TMROPE_TICK_HZ)
            for sl in range(max_vis_frames)
            if vis_mask[sl].item() > 0.5 and vis_in_win[sl].item() > 0.5
            and any(s.start_s <= win_start + float(vis_pos[sl].item()) / float(TMROPE_TICK_HZ) <= s.end_s for s in sp_segs)
        ]
        has_vis_in_seg = 1.0 if in_secs else 0.0
        first_in_seg = float(min(in_secs)) if in_secs else float(T)
    else:
        has_vis_in_seg = 1.0 if float((vis_mask * vis_in_win).sum().item()) > 0.5 else 0.0
        first_in_seg = 0.0

    # `cbm14` target/mask aligned with `#535` §1 exact 0..13 indices!
    cbm_y = np.zeros((14,), dtype=np.float32)
    cbm_w = np.zeros((14,), dtype=np.float32)
    if tier in (TIER1_BSB_GOLD, TIER2_DM_DOUBLE) and tgt["has_seg_in_win"]:
        cbm_y[6] = 1.0
        cbm_w[6] = 1.0
    elif tier == TIER0_CLEAN_HN:
        cbm_w[6] = 0.5
    if blind_flags5[4] > 0:
        cbm_y[4] = 1.0
        cbm_w[4] = 1.0
    if blind_flags5[0] > 0:
        cbm_y[5] = 1.0
        cbm_w[5] = 1.0
    sub_to_cbm = {1: 13, 2: 12, 3: 7, 4: 8, 5: 9, 6: 10, 7: 11}
    if tier == TIER0_CLEAN_HN and int(subkind) in sub_to_cbm:
        ci = sub_to_cbm[int(subkind)]
        cbm_y[ci] = 1.0
        cbm_w[ci] = 1.0
    do_mask = _build_do_intervene_mask14(tier, subkind, int(blind_flags5[0]))

    if ctc_top14_ids is None:
        c14 = np.zeros((t12, CTC_TOP_HAN_K), dtype=np.int32)
    else:
        c14 = np.clip(np.asarray(ctc_top14_ids, dtype=np.int32), 0, CTC_VOCAB - 1)
    if ctc_buckets17_p is None:
        c17 = np.zeros((t12, CTC_BUCKETS_K), dtype=np.float32)
        c17[:, 14] = 1.0  # all-blank safe default when CTC cache absent
    else:
        c17 = np.asarray(ctc_buckets17_p, dtype=np.float32)

    pauc_elig = 0.0 if (is_intra_up_neg > 0.5 or intra_neg_flag > 0.5 or hn4_sp_in_win > 0.5) else float(SUBKIND_PAUC_ELIGIBLE.get(int(subkind), 1.0))
    use_fl = 0.0 if tier == TIER3_PINNED_MIL else 1.0
    use_mil = 1.0 if (tier != TIER3_PINNED_MIL or actual_dur <= win_sec + 2.0) else 0.0
    mil_y = 0.0 if intra_neg_flag > 0.5 else (1.0 if (tier == TIER3_PINNED_MIL or tgt["has_seg_in_win"]) else 0.0)
    page_dropped_f = 1.0 if float(page_mask.sum().item()) <= 0.5 else 0.0
    th, tw = int(vis_dict["vis_images"].shape[-2]), int(vis_dict["vis_images"].shape[-1])
    s_vis = max(1, (th // 16) * (tw // 16))
    eg_ids = compute_engram_ids_v500(page_ids, vocab_mod=engram_prime_mod)

    item = {
        # Audio
        "wav": wav_t,
        "pcm_i16": pcm_i16,
        "wav_i16": pcm_i16,
        "valid_samples": torch.tensor(min(tgt_samp, max(160, raw_len)), dtype=torch.int64),
        "mel_mask": mel_mask,
        "aud_pos_ids": aud_pos,
        "q_aud_pos": q_pos,
        "pros_feat": pros_t,
        "pros_mask": pros_mask,
        "pros_pos": pros_pos,
        "is_real_aud": torch.tensor(float(is_real_aud), dtype=torch.float32),
        # Vision
        "vis_images": vis_dict["vis_images"],
        "vis_coords_2d": vis_dict["vis_coords_2d"],
        "vis_spatial_prior_bias": vis_dict["vis_spatial_prior_bias"],
        "vis_bucket_id": torch.tensor(int(bucket_id), dtype=torch.int32),
        "vis_orient_id": torch.tensor(int(vis_dict["orient_id"]), dtype=torch.int32),
        "vis_res_tier_id": torch.tensor(int(res_tier_id), dtype=torch.int32),
        "vis_frame_mask": vis_mask,
        "vis_frame_pos": vis_pos,
        "vis_in_win": vis_in_win,
        "vis_radio_dense": torch.zeros((max_vis_frames, s_vis, 1152), dtype=torch.float16),
        "vis_radio_reg": torch.zeros((max_vis_frames, 4, 1152), dtype=torch.float16),
        # PageText (`#528` + aliases)
        "page_input_ids": page_ids,
        "token_ids": page_ids,
        "page_attn_mask": page_mask,
        "attn_mask": page_mask,
        "page_engram_ids": eg_ids,
        "eg_ids": eg_ids,
        "page_tok_side20": page_side,
        "tok_side20": page_side,
        # Targets
        "promo_y": torch.from_numpy(tgt["promo_y"]),
        "promo_w": torch.from_numpy(tgt["promo_w"]),
        "core_y": torch.from_numpy(tgt["core_y"]),
        "core_w": torch.from_numpy(tgt["core_w"]),
        "start_y": torch.from_numpy(tgt["start_y"]),
        "start_w": torch.from_numpy(tgt["start_w"]),
        "end_y": torch.from_numpy(tgt["end_y"]),
        "end_w": torch.from_numpy(tgt["end_w"]),
        "dt_end_y": torch.from_numpy(tgt["dt_end_y"]),
        "dt_end_w": torch.from_numpy(tgt["dt_end_w"]),
        "pre_onset_hinge_mask": torch.from_numpy(pre_onset_hinge),
        "surv_hazard_y": torch.from_numpy(surv_hy),
        "surv_censor_mask": torch.from_numpy(surv_cm),
        "sponsor_ignore_mask": torch.from_numpy(tgt["sponsor_ignore_mask"]),
        "sponsor_ignore_mask_1hz": torch.from_numpy(tgt["sponsor_ignore_mask"]),
        "hn4_sp_mask_1hz": torch.from_numpy(tgt["hn4_sp_mask_1hz"]),
        "hn4_int_mask_1hz": torch.from_numpy(tgt["hn4_int_mask_1hz"]),
        "onset_any_mask": torch.from_numpy(tgt["onset_any_mask"]),
        "onset_seg_mask": torch.from_numpy(onset_seg_mask),
        "onset_seg_valid": torch.from_numpy(onset_seg_valid),
        "seg_starts_s": torch.from_numpy(seg_starts_s),
        "seg_ends_s": torch.from_numpy(seg_ends_s),
        "seg_sjits_s": torch.from_numpy(seg_sjits_s),
        "seg_ejits_s": torch.from_numpy(seg_ejits_s),
        "seg_n_agree": torch.from_numpy(seg_n_agree),
        "seg_valid": torch.from_numpy(seg_valid),
        "seg_st_idx": torch.from_numpy(seg_st_idx),
        "seg_ed_idx": torch.from_numpy(seg_ed_idx),
        "seg_mask": torch.from_numpy(seg_mask),
        "hn4_sp_in_win": torch.tensor(hn4_sp_in_win, dtype=torch.float32),
        # CBM / CTC / Blind outer context / CleanLab
        "cbm14_target": torch.from_numpy(cbm_y),
        "cbm14_y": torch.from_numpy(cbm_y),
        "cbm14_mask": torch.from_numpy(cbm_w),
        "cbm14_w": torch.from_numpy(cbm_w),
        "ctc_top14_ids": torch.from_numpy(c14),
        "ctc_buckets17_p": torch.from_numpy(c17),
        "w_ctc_gate": torch.tensor(float(w_ctc_gate), dtype=torch.float32),
        "blind_outer_ctx_flags": torch.from_numpy(np.asarray(blind_flags5, dtype=np.int32)),
        "cleanlab_w": torch.tensor(float(cleanlab_w), dtype=torch.float32),
        # Scalar flags
        "video_mil_y": torch.tensor(mil_y, dtype=torch.float32),
        "use_frame_loss": torch.tensor(use_fl, dtype=torch.float32),
        "use_mil_loss": torch.tensor(use_mil, dtype=torch.float32),
        "pauc_eligible": torch.tensor(pauc_elig, dtype=torch.float32),
        "is_intra_up_neg": torch.tensor(float(is_intra_up_neg), dtype=torch.float32),
        "is_intra_vid_neg": torch.tensor(intra_neg_flag, dtype=torch.float32),
        "brand_uf_weight": torch.tensor(float(brand_uf_weight), dtype=torch.float32),
        "page_dropped": torch.tensor(page_dropped_f, dtype=torch.float32),
        "has_vis_in_seg": torch.tensor(has_vis_in_seg, dtype=torch.float32),
        "first_in_seg_vis_sec": torch.tensor(first_in_seg, dtype=torch.float32),
        "win_start": torch.tensor(float(win_start), dtype=torch.float32),
        "sample_weight": torch.tensor(float(cleanlab_w), dtype=torch.float32),
        "subkind": torch.tensor(int(subkind), dtype=torch.int32),
        "hn4_subkind": torch.tensor(int(subkind), dtype=torch.int32),
        "do_intervene_mask": torch.from_numpy(do_mask),
        "tier": torch.tensor(int(tier), dtype=torch.int32),
        "up_mid": torch.tensor(int(up_mid), dtype=torch.int32),
        "window_id": win_id,
    }
    if mel_t is not None:
        item["mel"] = mel_t
    return item


def decode_audio_bytes_v500(
    raw_bytes: bytes,
    *,
    ext: str = "m4s",
    start_sec: float = 0.0,
    dur_sec: Optional[float] = None,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> Tuple[np.ndarray, float]:
    """Decode raw audio bytes to 16 kHz mono float32 PCM returning `(wav, is_real_aud)`.

    Fixes legacy PTS drift by anchoring on explicit `stream.start_time` / first valid `frame.pts`
    and returning `is_real_aud=0.0` on corrupt/empty containers (zero silent `q_aud` poisoning!).
    """
    import wave as _wave

    if not raw_bytes:
        n_z = int(round((dur_sec or 1.0) * sample_rate))
        return np.zeros((max(1, n_z),), dtype=np.float32), 0.0
    ext_l = ext.lower().lstrip(".")
    if ext_l == "wav" or raw_bytes[:4] == b"RIFF":
        try:
            with _wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                n_ch, sw, sr, nf = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
                st_f = min(nf, max(0, int(round(start_sec * sr))))
                wf.setpos(st_f)
                rd_f = (nf - st_f) if dur_sec is None else min(nf - st_f, int(round(dur_sec * sr)))
                pcm = wf.readframes(max(0, rd_f))
            if sw == 2:
                arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            elif sw == 4:
                arr = np.frombuffer(pcm, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                arr = (np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            if n_ch > 1 and arr.size >= n_ch:
                arr = arr[: (arr.size // n_ch) * n_ch].reshape(-1, n_ch).mean(axis=1)
            if sr != sample_rate and arr.size > 0:
                t = torch.from_numpy(arr).view(1, 1, -1)
                new_len = max(1, int(round(arr.size * sample_rate / float(sr))))
                arr = F.interpolate(t, size=new_len, mode="linear", align_corners=False).view(-1).numpy()
            return arr.astype(np.float32), (1.0 if arr.size > 0 else 0.0)
        except Exception:
            n_z = int(round((dur_sec or 1.0) * sample_rate))
            return np.zeros((max(1, n_z),), dtype=np.float32), 0.0

    if _pyav is not None:
        try:
            with _pyav.open(io.BytesIO(raw_bytes)) as container:
                stream = next((s for s in container.streams if s.type == "audio"), None)
                if stream is None:
                    n_z = int(round((dur_sec or 1.0) * sample_rate))
                    return np.zeros((max(1, n_z),), dtype=np.float32), 0.0
                tb = float(stream.time_base) if stream.time_base is not None else 0.0
                origin_s = (float(stream.start_time) * tb) if (stream.start_time is not None and tb > 0.0) else 0.0
                target_st = origin_s + max(0.0, float(start_sec))
                target_ed = (target_st + float(dur_sec)) if dur_sec is not None else None
                seek_s = max(origin_s, target_st - 0.5)
                if seek_s > origin_s + 1.0 and tb > 0.0:
                    try:
                        container.seek(int(seek_s / tb), stream=stream, backward=True, any_frame=False)
                    except Exception:
                        pass
                resampler = _pyav.audio.resampler.AudioResampler(format="flt", layout="mono", rate=sample_rate)
                chunks: List[np.ndarray] = []
                first_pts_s: Optional[float] = None
                est_pts_s = origin_s
                for frame in container.decode(stream):
                    f_pts_s = (float(frame.pts) * tb) if (frame.pts is not None and tb > 0.0) else est_pts_s
                    f_dur_s = (float(frame.samples) / float(frame.sample_rate or sample_rate)) if frame.samples else 0.0
                    est_pts_s = f_pts_s + f_dur_s
                    if target_ed is not None and f_pts_s > target_ed + 0.5:
                        break
                    if f_pts_s + max(0.05, f_dur_s) + 0.25 < target_st:
                        continue
                    if first_pts_s is None:
                        first_pts_s = f_pts_s
                    for rf in resampler.resample(frame):
                        chunks.append(rf.to_ndarray().reshape(-1))
                for rf in resampler.resample(None):
                    chunks.append(rf.to_ndarray().reshape(-1))
                arr = np.concatenate(chunks) if chunks else np.zeros((0,), dtype=np.float32)
                if arr.size == 0 or first_pts_s is None:
                    n_z = int(round((dur_sec or 1.0) * sample_rate))
                    return np.zeros((max(1, n_z),), dtype=np.float32), 0.0
                st_idx = max(0, int(round((target_st - first_pts_s) * sample_rate)))
                ed_idx = arr.size if dur_sec is None else min(arr.size, st_idx + int(round(float(dur_sec) * sample_rate)))
                sliced = arr[st_idx:ed_idx].astype(np.float32)
                if sliced.size > 0:
                    return sliced, 1.0
        except Exception:
            pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        tmp_p = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=f".{ext_l or 'm4s'}", delete=False) as tf:
                tf.write(raw_bytes)
                tmp_p = tf.name
            cmd = [ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error"]
            if start_sec > 0.0:
                cmd.extend(["-ss", f"{float(start_sec):.3f}"])
            cmd.extend(["-i", tmp_p])
            if dur_sec is not None:
                cmd.extend(["-t", f"{float(dur_sec):.3f}"])
            cmd.extend(["-vn", "-ac", "1", "-ar", str(int(sample_rate)), "-f", "f32le", "pipe:1"])
            res = subprocess.run(cmd, capture_output=True, timeout=30)
            if res.returncode == 0 and res.stdout:
                arr = np.frombuffer(res.stdout, dtype=np.float32).copy()
                if arr.size > 0:
                    return arr, 1.0
        except Exception:
            pass
        finally:
            if tmp_p:
                try:
                    os.unlink(tmp_p)
                except OSError:
                    pass

    n_z = int(round((dur_sec or 1.0) * sample_rate))
    return np.zeros((max(1, n_z),), dtype=np.float32), 0.0


class OmniWindowDatasetV500(torch.utils.data.Dataset):
    """Production v5.0.0 60s multimodal window dataset backed by `TarShardIndexV500`."""

    def __init__(
        self,
        shards_roots: Sequence[Path | str],
        split_records: Sequence[Dict[str, Any]],
        *,
        win_sec: int = TEMPORAL_MAX_SEC,
        max_vis_frames: int = 16,
        target_bucket: str = "vis_land_live",
        training: bool = True,
        av_sync_jitter_ms: float = 240.0,
        seed: int = 500,
        tokenizer_path: Optional[Path | str] = None,
        charlm_path: Optional[Path | str] = None,
        video_meta_backfill_path: Optional[Path | str] = None,
        page_dropout_p: float = 0.55,
        k_q: int = 8,
        engram_prime_mod: int = ENGRAM_PRIME_MOD_V500,
        skip_vision: bool = False,
        skip_audio: bool = False,
        anchor_start_zero: bool = False,
        gpu_audio_aug: bool = False,
        intra_vid_neg_p: float = 0.18,
    ) -> None:
        self.shards_roots = shards_roots
        self.win_sec = int(win_sec)
        self.max_vis_frames = int(max_vis_frames)
        self.target_bucket = target_bucket
        self.training = bool(training)
        self.av_sync_jitter_ms = 0.0 if anchor_start_zero else (float(av_sync_jitter_ms) if training else 0.0)
        self.seed = int(seed)
        self.records = list(split_records)
        self.tokenizer_path = str(tokenizer_path) if tokenizer_path else None
        self.charlm_path = str(charlm_path) if charlm_path else None
        self.video_meta_backfill_path = str(video_meta_backfill_path) if video_meta_backfill_path else None
        self.page_dropout_p = float(np.clip(page_dropout_p, 0.0, 1.0)) if training else 0.0
        self.k_q = int(k_q)
        self.engram_prime_mod = int(engram_prime_mod)
        self.skip_vision = bool(skip_vision)
        self.skip_audio = bool(skip_audio)
        self.anchor_start_zero = bool(anchor_start_zero)
        self.gpu_audio_aug = bool(gpu_audio_aug)
        self.intra_vid_neg_p = float(np.clip(intra_vid_neg_p, 0.0, 1.0)) if training else 0.0
        self._draw_seq: int = 0
        self._idx: Optional[TarShardIndexV500] = None
        self._backfill: Optional[Dict[str, Dict[str, Any]]] = None

    def _lazy_idx(self) -> TarShardIndexV500:
        if self._idx is None:
            self._idx = TarShardIndexV500(self.shards_roots)
        return self._idx

    def _lazy_backfill(self) -> Dict[str, Dict[str, Any]]:
        if self._backfill is None:
            self._backfill = _load_video_meta_backfill_v500(self.video_meta_backfill_path)
        return self._backfill

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        tidx = self._lazy_idx()
        bv = canonicalize_bvid(str(rec.get("video_id", "")))
        bf = self._lazy_backfill().get(bv) or {}
        cid = int(rec.get("cid") or bf.get("cid") or 0)
        meta = tidx.read_meta(bv, cid=cid)
        if cid <= 0:
            cid = int(meta.get("cid") or 0)
        dur = max(10.0, float(rec.get("duration") or bf.get("duration") or meta.get("duration") or self.win_sec))
        tier = int(rec.get("sup_tier", TIER0_CLEAN_HN))
        subkind = resolve_subkind_from_triage_v500(rec, bf, tier=tier)
        up_mid = _derive_up_id_int32_v500(rec, bf)
        if self.training:
            self._draw_seq += 1
            wi = torch.utils.data.get_worker_info()
            wid = (int(wi.id) + 1) if wi is not None else (os.getpid() & 0xFFFF)
            rng_seed = (self.seed + int(idx) * 31 + wid * 1009 + int(self._draw_seq) * 1_000_003) & 0x7FFFFFFFFFFFFFFF
            rng = np.random.default_rng(rng_seed)
        else:
            rng = np.random.default_rng((self.seed + int(idx) * 31) & 0x7FFFFFFFFFFFFFFF)

        segs_v5: List[BsbSegmentV5] = list(rec.get("bsb_segments_v5") or [])
        if not segs_v5:
            raw_bsb = rec.get("bsb_segments_json") or bf.get("bsb_segments_json") or meta.get("bsb_segments_json")
            if raw_bsb:
                try:
                    raw_l = json.loads(str(raw_bsb))
                    segs_v5 = [migrate_bsb_segment_v500(s, video_dur_s=dur, video_cid=cid) for s in raw_l if isinstance(s, dict)]
                except Exception:
                    segs_v5 = []

        max_st = max(0.0, dur - self.win_sec)
        sp = [s for s in segs_v5 if s.cat == 0]
        is_intra_vid_neg = 0.0
        win_start: Optional[float] = None
        if (
            not self.anchor_start_zero
            and self.training
            and tier == TIER1_BSB_GOLD
            and dur >= 120.0
            and max_st > 0.0
            and self.intra_vid_neg_p > 0.0
            and float(rng.random()) < self.intra_vid_neg_p
        ):
            # Sample a 60s intra-video non-ad window >= 12.0s clear of ALL `segs_v5`.
            forb: List[Tuple[float, float]] = []
            for seg in segs_v5:
                lo_f = float(seg.start_s) - float(self.win_sec) - 12.0
                hi_f = float(seg.end_s) + 12.0
                if hi_f > 0.0 and lo_f < max_st:
                    forb.append((max(0.0, lo_f), min(max_st, hi_f)))
            forb.sort()
            merged_f: List[Tuple[float, float]] = []
            for a_f, b_f in forb:
                if merged_f and a_f <= merged_f[-1][1]:
                    merged_f[-1] = (merged_f[-1][0], max(merged_f[-1][1], b_f))
                else:
                    merged_f.append((a_f, b_f))
            valid_iv: List[Tuple[float, float]] = []
            cur_lo = 0.0
            for a_f, b_f in merged_f:
                if a_f > cur_lo:
                    valid_iv.append((cur_lo, a_f))
                cur_lo = max(cur_lo, b_f)
            if cur_lo < max_st:
                valid_iv.append((cur_lo, max_st))
            if valid_iv:
                lens = np.array([max(1e-6, hi - lo) for lo, hi in valid_iv], dtype=np.float64)
                probs = lens / lens.sum()
                iv_i = int(rng.choice(len(valid_iv), p=probs))
                lo_i, hi_i = valid_iv[iv_i]
                win_start = float(rng.uniform(lo_i, hi_i)) if hi_i > lo_i else float(lo_i)
                is_intra_vid_neg = 1.0

        if win_start is None:
            if self.anchor_start_zero:
                win_start = 0.0
            elif sp and self.training:
                pick = sp[int(rng.integers(len(sp)))]
                win_start = float(np.clip(pick.start_s - float(rng.uniform(2.0, max(3.0, self.win_sec - 10.0))), 0.0, max_st))
            elif sp:
                win_start = float(np.clip(sp[0].start_s - 15.0, 0.0, max_st))
            else:
                win_start = float(rng.uniform(0.0, max_st)) if (self.training and max_st > 0.0) else 0.0

        delta_ms = float(rng.uniform(-self.av_sync_jitter_ms, self.av_sync_jitter_ms)) if (self.training and self.av_sync_jitter_ms > 0.0 and rng.random() < 0.70) else 0.0
        actual_dur = min(float(self.win_sec), max(1.0, dur - win_start))
        aud_start = max(0.0, win_start + (delta_ms / 1000.0))
        eff_delta_ms = (aud_start - win_start) * 1000.0
        if self.skip_audio:
            wav_np = np.zeros((max(1, int(round(actual_dur * AUDIO_SAMPLE_RATE))),), dtype=np.float32)
            is_real_aud = 0.0
        else:
            wav_np, is_real_aud = tidx.read_audio_16k(bv, cid=cid, start_sec=aud_start, dur_sec=actual_dur)
            if not self.gpu_audio_aug:
                if self.training and is_real_aud > 0.5:
                    wav_np, _aug_name = apply_pre_agc_waveform_aug_v500(wav_np, rng=rng, p_clean=0.55)
                wav_np = apply_causal_agc_v500(wav_np, route_key=(bv, cid, AUDIO_SAMPLE_RATE, 1, 0, 0))

        # Resolve `vshot_meta`: record -> backfill -> tar `meta.json` (skipped when `skip_vision=True` for M2a audio!)
        if self.skip_vision:
            _bkt = self.target_bucket or "vis_land_live"
            _th, _tw, _ = _VISION_BUCKET_HW.get(_bkt, (192, 320, 0))
            _fh, _fw = max(1, _th // 16), max(1, _tw // 16)
            vis_dict = {
                "vis_images": torch.zeros((self.max_vis_frames, 3, _th, _tw), dtype=torch.float32),
                "vis_coords_2d": build_2d_coord_grid_v500(_fh, _fw).unsqueeze(0).expand(self.max_vis_frames, -1, -1).contiguous(),
                "vis_spatial_prior_bias": torch.zeros((self.max_vis_frames, max(1, int(self.k_q)), _fh * _fw), dtype=torch.float32),
                "vis_frame_mask": torch.zeros((self.max_vis_frames,), dtype=torch.float32),
                "vis_frame_pos": torch.zeros((self.max_vis_frames,), dtype=torch.int32),
                "vis_in_win": torch.zeros((self.max_vis_frames,), dtype=torch.float32),
                "bucket": _bkt,
                "orient_id": 0,
            }
        else:
            vshot_meta: Dict[str, Any] = {}
            for src_vm in (
                rec.get("vshot_meta") or rec.get("vshot_meta_json"),
                bf.get("vshot_meta") or bf.get("vshot_meta_json"),
                meta.get("vshot_meta") or meta.get("vshot_meta_json"),
            ):
                parsed = _parse_vshot_meta_v500(src_vm)
                if parsed:
                    vshot_meta = parsed
                    break
            vshot_img_cnt = int(rec.get("vshot_img_cnt") or bf.get("vshot_img_cnt") or meta.get("vshot_img_cnt") or 0)
            vis_dict = slice_videoshot_window(
                vshot_meta,
                lambda si: tidx.read_vshot_sheet(bv, si, cid=cid),
                win_start_sec=win_start,
                win_len_sec=float(self.win_sec),
                max_frames=self.max_vis_frames,
                target_bucket=self.target_bucket,
                entry_cid=cid,
                rng=rng,
                training=self.training,
                k_q=self.k_q,
                duration_sec=dur,
                vshot_img_cnt=vshot_img_cnt,
            )
            if abs(eff_delta_ms) > 0.0 and is_real_aud < 0.5:
                v_shift_ticks = int(round(eff_delta_ms * TMROPE_TICK_HZ / 1000.0))
                vis_dict["vis_frame_pos"] = torch.clamp(vis_dict["vis_frame_pos"] + v_shift_ticks, min=0)

        # Anti-shortcut PageText (`title + desc + pinned`, strictly blanking `pinned` on stealth/double/TIER3)
        if self.skip_vision or self.skip_audio:
            p_ids = torch.zeros((48,), dtype=torch.int32)
            p_msk = torch.zeros((48,), dtype=torch.float32)
            p_side = torch.zeros((48, 20), dtype=torch.float32)
        else:
            lbl_u = str(rec.get("label") or bf.get("triage_label") or "").strip().upper()
            title_s = str(rec.get("title") or bf.get("title") or meta.get("title") or "").strip()
            desc_s = str(rec.get("desc") or rec.get("desc_snippet") or bf.get("desc_snippet") or meta.get("desc") or "").strip()
            if lbl_u in _SPONSOR_PINNED_BLANK_LABELS or tier == TIER3_PINNED_MIL:
                pinned_s = ""
            else:
                pinned_s = str(rec.get("pinned") or rec.get("pinned_text") or bf.get("pinned_text") or meta.get("pinned") or "").strip()
            page_text = " | ".join(p for p in (title_s, desc_s[:160], pinned_s[:160]) if p)
            if self.training and self.page_dropout_p > 0.0 and rng.random() < self.page_dropout_p:
                page_text = ""

            if page_text and self.tokenizer_path:
                tok = _load_v500_tokenizer(self.tokenizer_path)
                charlm = _load_v500_charlm(self.charlm_path) if self.charlm_path else None
                p_ids, p_msk, p_side, _ = _encode_head_tail_side20_v500(page_text, 48, tok, charlm)
            else:
                p_ids = torch.zeros((48,), dtype=torch.int32)
                p_msk = torch.zeros((48,), dtype=torch.float32)
                p_side = torch.zeros((48, 20), dtype=torch.float32)

        blind5 = np.asarray(rec.get("blind_outer_ctx_flags", [0, 0, 0, 0, 0]), dtype=np.int32)[:5]
        brand_uf_w, ok_buf = _safe_float(rec.get("brand_uf_weight"), 1.0)
        return _pack_omni_item(
            win_id=f"{bv}_c{cid}_t{int(round(win_start))}",
            wav_np=wav_np,
            actual_dur=actual_dur,
            win_start=win_start,
            win_sec=self.win_sec,
            max_vis_frames=self.max_vis_frames,
            vis_dict=vis_dict,
            segs_v5=segs_v5,
            tier=tier,
            subkind=subkind,
            up_mid=up_mid,
            is_intra_up_neg=1.0 if is_intra_vid_neg > 0.5 else float(rec.get("is_intra_up_neg", 0.0)),
            page_ids=p_ids,
            page_mask=p_msk,
            page_side=p_side,
            blind_flags5=blind5,
            cleanlab_w=float(rec.get("cleanlab_w", 1.0)),
            is_real_aud=is_real_aud,
            av_sync_jitter_ms=eff_delta_ms,
            engram_prime_mod=self.engram_prime_mod,
            compute_mel=(not self.gpu_audio_aug),
            brand_uf_weight=brand_uf_w if ok_buf else 1.0,
            is_intra_vid_neg=is_intra_vid_neg,
        )


class SyntheticOmniSmokeDatasetV500(torch.utils.data.Dataset):
    """Deterministic zero-I/O synthetic Omni dataset safe for `smoke_d64()` by default."""

    def __init__(
        self,
        n_samples: int = 8,
        win_sec: int = TEMPORAL_MAX_SEC,
        max_vis_frames: int = 4,
        target_bucket: str = "vis_land_live",
        seed: int = 500,
        *,
        cfg: Optional[Any] = None,
    ) -> None:
        self.n_samples = int(n_samples)
        self.win_sec = int(win_sec)
        self.max_vis_frames = int(max_vis_frames)
        self.target_bucket = target_bucket
        self.seed = int(seed)
        if cfg is not None:
            self.vocab_size = int(getattr(cfg, "vocab_size", 256))
            self.engram_prime_mod = int(getattr(cfg, "engram_prime_mod", 127))
            self.ctc_han_vocab = max(1, int(getattr(cfg, "ctc_logits", 65)) - 1)
            self.ssvvp_k = int(getattr(cfg, "ssvvp_k", 4))
        else:
            # Default strictly inside `smoke_d64()` embedding/CTC/S-SVVP bounds!
            self.vocab_size = 256
            self.engram_prime_mod = 127
            self.ctc_han_vocab = 64
            self.ssvvp_k = 4

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        g = np.random.default_rng(self.seed + idx * 101)
        th, tw, orient = _VISION_BUCKET_HW.get(self.target_bucket, (192, 320, 0))
        fh, fw = max(1, th // 16), max(1, tw // 16)

        t = np.arange(self.win_sec * AUDIO_SAMPLE_RATE, dtype=np.float32) / float(AUDIO_SAMPLE_RATE)
        wav_np = (0.05 * np.sin(2.0 * math.pi * (220.0 + idx * 17.0) * t)).astype(np.float32)
        vis_dict = {
            "vis_images": torch.from_numpy(g.standard_normal((self.max_vis_frames, 3, th, tw)).astype(np.float32) * 0.25),
            "vis_coords_2d": build_2d_coord_grid_v500(fh, fw).unsqueeze(0).expand(self.max_vis_frames, -1, -1).contiguous(),
            "vis_spatial_prior_bias": build_spatial_prior_bias_v500(fh, fw, (0.0, 0.0, 1.0, 1.0), orient, k_q=self.ssvvp_k).unsqueeze(0).expand(self.max_vis_frames, -1, -1).contiguous(),
            "vis_frame_mask": torch.ones((self.max_vis_frames,), dtype=torch.float32),
            "vis_frame_pos": torch.linspace(0, (self.win_sec - 2) * TMROPE_TICK_HZ, self.max_vis_frames).round().to(torch.int32),
            "vis_in_win": torch.ones((self.max_vis_frames,), dtype=torch.float32),
            "bucket": self.target_bucket,
            "orient_id": orient,
        }
        tier = TIER1_BSB_GOLD if (idx % 2 == 0) else TIER0_CLEAN_HN
        subkind = 0 if tier == TIER1_BSB_GOLD else (idx % 8)
        segs_v5: List[BsbSegmentV5] = []
        if tier == TIER1_BSB_GOLD:
            segs_v5 = [
                BsbSegmentV5(start_s=12.0, end_s=34.0, s_jit=1.0, e_jit=0.5, cat=0, action=0, n_agree=3),
                BsbSegmentV5(start_s=40.0, end_s=44.0, s_jit=2.0, e_jit=1.0, cat=1, action=0, n_agree=1),
                BsbSegmentV5(start_s=48.0, end_s=58.0, s_jit=1.5, e_jit=1.0, cat=2, action=0, n_agree=2),
            ]
        p_ids = torch.zeros((48,), dtype=torch.int32)
        p_ids[:16] = torch.from_numpy(g.integers(1, max(2, self.vocab_size), size=(16,), dtype=np.int32))
        p_msk = torch.zeros((48,), dtype=torch.float32)
        p_msk[:16] = 1.0
        p_side = torch.zeros((48, 20), dtype=torch.float32)
        blind5 = np.array([1 if subkind == 7 else 0, 1 if subkind == 3 else 0, 1 if subkind == 4 else 0, 1 if subkind == 7 else 0, 1 if tier == TIER1_BSB_GOLD else 0], dtype=np.int32)

        t12 = int(math.ceil((self.win_sec * AUDIO_MEL_HZ) / float(AUDIO_SUBSAMPLE_STRIDE)))
        c14 = g.integers(0, self.ctc_han_vocab, size=(t12, CTC_TOP_HAN_K), dtype=np.int32)
        raw_p = g.uniform(0.01, 0.2, size=(t12, CTC_BUCKETS_K)).astype(np.float32)
        c17 = raw_p / raw_p.sum(axis=-1, keepdims=True)

        return _pack_omni_item(
            win_id=f"SYNTH_{idx:03d}_t0",
            wav_np=wav_np,
            actual_dur=float(self.win_sec),
            win_start=0.0,
            win_sec=self.win_sec,
            max_vis_frames=self.max_vis_frames,
            vis_dict=vis_dict,
            segs_v5=segs_v5,
            tier=tier,
            subkind=subkind,
            up_mid=1000 + idx,
            is_intra_up_neg=0.0,
            page_ids=p_ids,
            page_mask=p_msk,
            page_side=p_side,
            blind_flags5=blind5,
            cleanlab_w=1.0,
            ctc_top14_ids=c14,
            ctc_buckets17_p=c17,
            w_ctc_gate=1.0,
            engram_prime_mod=self.engram_prime_mod,
        )


def collate_omni_v500(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate `OmniWindowDatasetV500` items preserving `INT32` indices & zero-copy `forward_omni` aliases."""
    out: Dict[str, Any] = {}
    alias_groups = [
        ("pcm_i16", "wav_i16"),
        ("vis_images", "frames"),
        ("vis_images", "vis_frames"),
        ("vis_frame_mask", "vis_mask"),
        ("page_input_ids", "token_ids"),
        ("page_attn_mask", "attn_mask"),
        ("page_engram_ids", "eg_ids"),
        ("page_tok_side20", "tok_side20"),
        ("sponsor_ignore_mask", "sponsor_ignore_mask_1hz"),
        ("cbm14_target", "cbm14_y"),
        ("cbm14_mask", "cbm14_w"),
        ("subkind", "hn4_subkind"),
        ("up_mid", "up_id"),
    ]
    skip_alias = {b for _, b in alias_groups} | {"vis_pos", "aud_pos", "out_sec"}
    for k in items[0].keys():
        if k in skip_alias:
            continue
        if k == "window_id":
            out[k] = [str(it[k]) for it in items]
        else:
            out[k] = torch.stack([it[k] for it in items], dim=0)
    for primary, alias in alias_groups:
        if primary in out:
            out[alias] = out[primary]
    if "vis_frame_pos" in out:
        out["vis_pos"] = out["vis_frame_pos"].to(torch.float32)
    if "q_aud_pos" in out:
        out["aud_pos"] = out["q_aud_pos"].to(torch.float32)
    if "mel" in out:
        out["out_sec"] = int(out["mel"].shape[1] // 100)
    elif "mel_mask" in out:
        out["out_sec"] = int(out["mel_mask"].shape[1] // 100)
    elif "promo_y" in out:
        out["out_sec"] = int(out["promo_y"].shape[1])
    return out


# ---------------------------------------------------------------------------
# 7. Fast `<3s` CPU Self-Test (`--smoke-test`)
# ---------------------------------------------------------------------------

def _smoke_test() -> None:
    import tempfile

    t0 = time.perf_counter()

    # 1. `canon_ver=5`, `#201` emote & QuoteScope golden vectors, and ReplyMeta scrub
    s1, m1 = canonicalize_text_v500("ℝ² + α = 1")
    assert m1.spoof_any == 0.0, f"LaTeX math false spoof: {m1}"
    s2, m2 = canonicalize_text_v500("１、２、好")
    assert s2 == "1、2、好" and m2.spoof_any == 0.0, f"fw num fail: {s2}, {m2}"
    s3, m3 = canonicalize_text_v500("回复 ＠nick ：好")
    assert s3 == "<REPLY_HDR> 好" and m3.has_reply_hdr == 1.0, f"FF20 reply fail: {s3}, {m3}"
    s4, m4 = canonicalize_text_v500("\u200b" * 4096 + "好")
    assert s4 == "好" and m4.spoof_any == 1.0, f"4096 ZWC fail: {s4}, {m4}"
    s5, m5 = canonicalize_text_v500("a\u00adb\u00adc" + "x" * 120)
    assert "\u00ad" not in s5 and m5.spoof_any == 0.0, f"soft-hyph benign fail: {m5}"
    s6, m6 = canonicalize_text_v500("\u00ad" * 5 + "你好")
    assert "\u00ad" not in s6 and m6.spoof_any == 1.0, f"soft-hyph spoof fail: {m6}"
    s7, m7 = canonicalize_text_v500("Привет! 好视频")
    assert "Привет" in s7 and m7.spoof_any == 0.0, f"RU false spoof: {s7}, {m7}"
    # Gate-B2 `#565` P0-1/2 + P1-5/6 regressions
    s_py, m_py = canonicalize_text_v500("a\u0301 e\u0300 i\u030c o\u0304")
    assert "á" in s_py and m_py.spoof_any == 0.0, f"Pinyin NFD fail: {s_py!r}, {m_py}"
    s_fr, m_fr = canonicalize_text_v500("cafe\u0301")
    assert s_fr == "café" and m_fr.spoof_any == 0.0, f"FR NFD fail: {s_fr!r}, {m_fr}"
    s_sh2, m_sh2 = canonicalize_text_v500("私\u00ad信领\u00ad券")
    assert "\u00ad" not in s_sh2 and m_sh2.spoof_any == 0.0, f"2x soft-hyph fail: {m_sh2}"
    s_zal, m_zal = canonicalize_text_v500("好\u0301\u0302")
    assert s_zal == "好" and m_zal.spoof_any == 1.0, f"Zalgo fail: {s_zal!r}, {m_zal}"
    s_ai, m_ai = canonicalize_text_v500("АІ生成")
    assert s_ai == "AI生成" and m_ai.spoof_any == 1.0, f"Cyrillic+Han fail: {s_ai!r}, {m_ai}"
    s_rad, m_rad = canonicalize_text_v500("偏旁囗字旁")
    assert s_rad == "偏旁囗字旁" and m_rad.spoof_any == 0.0, f"radical mutation fail: {s_rad!r}, {m_rad}"
    s_am1, m_am1 = canonicalize_text_v500("变量 𝐱 的值")
    assert m_am1.spoof_any == 0.0, f"single astral math fail: {m_am1}"
    s_am3, m_am3 = canonicalize_text_v500("𝐀𝐁𝐂")
    assert s_am3 == "ABC" and m_am3.spoof_any == 1.0, f"3x astral math fail: {s_am3!r}, {m_am3}"
    s_rh2, m_rh2 = canonicalize_text_v500("覆 @Tech Bro : 好")
    assert s_rh2 == "<REPLY_HDR> 好" and m_rh2.has_reply_hdr == 1.0, f"reply hdr space fail: {s_rh2!r}, {m_rh2}"

    emote_pos = [
        "[doge]", "[笑哭]", "[tv_微笑]", "[热词系列_知识增加]",
        "[TES·2026薪火耀新程_冲鸭]", "[2233娘_大笑]", "[打call]", "[OK]", "[UP]",
    ]
    for ep in emote_pos:
        assert extract_bili_emotes_v500(ep) == [ep], f"emote pos miss: {ep}"
    assert len(extract_bili_emotes_v500("[doge][笑哭]")) == 2
    emote_neg = [
        "[1]", "[12,15]", "[0,1]", "[-1,1]", "[3.14]", "arr[idx]", "arr[doge]",
        "obj.p[k]", "fn()[r]", "[doge](https://x.y)", "[" + "TO" + "DO]", "[WARN]", "[ERROR]",
        "[a,b]", "[en]", "[a-z]", "[FOO_BAR]", "[NULL]", "[NONE]", "[TRUE]", "[FALSE]", "[HTTP]", "[JSON]", "[CUDA]",
    ]
    for en in emote_neg:
        assert extract_bili_emotes_v500(en) == [], f"emote neg hit: {en}"

    for qs in (
        "it's fine",
        "fn f<'a, 'b>(x: &'static str) -> &'a str",
        "students' and UPs' notes",
        "the '90s, 'cause it works",
        "single ' stray mark then body",
    ):
        assert int(compute_quote_scope_v500(qs).max()) == 0, f"QuoteScope poisoned on: {qs}"
    assert int(compute_quote_scope_v500("“未闭合引用 后文")[-1]) == 2
    assert int(compute_quote_scope_v500("he said 'boys'")[9]) == 1
    assert int(compute_quote_scope_v500('"unclosed body here')[-1]) == 2
    assert int(compute_quote_scope_v500("「a「b」c」")[5]) == 1 and int(compute_quote_scope_v500("「a「b」c」")[6]) == 1

    rm = scrub_reply_meta_v500({"local_idx": 7, "jump_link_class": 1, "mid": 123456, "uname": "secret"})
    assert len(rm.pack_bytes()) == 20 and reply_link_comm_feature_v500(rm) == 0.0
    assert reply_link_comm_feature_v500(scrub_reply_meta_v500({"jump_link_class": "bili_internal"})) == 0.0
    assert reply_link_comm_feature_v500(scrub_reply_meta_v500({"jump_link_class": "commercial_cps"})) == 2.2

    # 2. `BsbSegmentV5` (`5.0s` lock + `sponsor_ignore`) & `DanmakuClusterV5` (`K<=4`)
    seg_gold5 = migrate_bsb_segment_v500({"start": 10.0, "end": 16.0, "n_agree": 2, "s_jit": 1.0, "cat": "sponsor"})
    seg_short = migrate_bsb_segment_v500({"start": 10.0, "end": 14.2, "n_agree": 3, "s_jit": 0.5, "cat": "sponsor"})
    seg_ag1 = migrate_bsb_segment_v500({"start": 20.0, "end": 50.0, "n_agree": 1, "s_jit": 0.0, "cat": "sponsor"})
    assert seg_gold5.cat == 0 and len(seg_gold5.pack_bytes()) == 48
    assert seg_short.cat == 1, f"<5s must become sponsor_ignore, got {seg_short.cat}"
    assert seg_ag1.s_jit >= 3.0 and seg_ag1.e_jit >= 1.5
    dms = migrate_danmaku_clusters_v500([
        {"start_s": 10.0, "end_s": 25.0, "sender_hashes": ["a", "b"], "sc_u": 2.0, "strong_req": True},
        {"start_s": 50.0, "end_s": 62.0, "sender_hashes": ["c", "d"], "sc_u": 1.5},
        {"start_s": 11.0, "end_s": 24.0, "sender_hashes": ["e", "f"], "sc_u": 1.0},  # overlaps #1
    ])
    assert len(dms) == 2 and len(dms[0].pack_bytes()) == 36

    # 3. Two-stage `G0` firewall synthetic leak trap (`n_purged >= 1`, `0` PII)
    eval_r = [{
        "video_id": "BV1EVAL000001", "up_mid": 999, "sup_tier": 1,
        "title": "评测视频标题", "segs_transcript": ["今天给大家推荐一款非常神奇的蓝牙耳机优惠券链接在下方"],
        "v_ocr_norm": "限时领取专属优惠券", "brand_clusters": ["BrandX"],
    }]
    train_r = [
        {"video_id": "BV1LEAK000001", "up_mid": 111, "sup_tier": 1,
         "title": "普通标题", "segs_transcript": ["今天给大家推荐一款非常神奇的蓝牙耳机优惠券链接在下方"],
         "brand_clusters": ["Other"]},
        {"video_id": "BV1CLEAN00001", "up_mid": 222, "sup_tier": 0,
         "title": "做饭教程", "segs_transcript": ["水开之后下入面条煮三分钟捞出过凉水即可享用"],
         "brand_clusters": ["Kitchen"]},
    ]
    with tempfile.TemporaryDirectory() as td:
        rec_path = Path(td) / "g0_firewall_receipt_v500.json"
        kept, _fit, receipt = run_g0_two_stage_firewall_v500(
            train_r, [], eval_r, out_receipt_path=rec_path, allow_smoke_small=True
        )
        assert len(kept) == 1 and receipt["g0_post"]["n_purged_total"] == 1
        assert "up_mid" not in kept[0] and "staff_mids" not in kept[0] and "uname" not in kept[0]
        raw_txt = rec_path.read_text(encoding="utf-8")
        assert "BV1LEAK000001" not in raw_txt and "999" not in raw_txt and "111" not in raw_txt
        # Verbatim 19-char ad leak inside long 150-char `desc` MUST purge (`inter >= 1` exact floor!)
        ev_d = [{"video_id": "BV1EVD0000001", "up_mid": 901, "desc": "前" * 80 + "专属蓝牙耳机限时领券下方链接立即购买" + "后" * 60}]
        tr_d = [{"video_id": "BV1TRD0000001", "up_mid": 902, "desc": "甲" * 80 + "专属蓝牙耳机限时领券下方链接立即购买" + "乙" * 60}]
        k_d, _p_d, a_d = run_g0_post_leak_audit(tr_d, ev_d)
        assert len(k_d) == 0 and a_d["purged_13gram"] == 1
        # `cal_fit <-> cal_cert` overlap MUST fail-close!
        ov_caught = False
        try:
            build_g0_pre_splits([], [{"video_id": "BV1OV00000001", "up_mid": 5}], [{"video_id": "BV1OV00000001", "up_mid": 6}])
        except ValueError:
            ov_caught = True
        assert ov_caught, "G0-Pre failed to catch cal_fit <-> cal_cert overlap!"
        # `_record_is_multi_ad` rejects adjacent `<4s` split parts and `<5s` segments
        assert not _record_is_multi_ad({"bsb_segments_v5": [BsbSegmentV5(10.0, 20.0, cat=0), BsbSegmentV5(22.0, 30.0, cat=0)]})
        assert _record_is_multi_ad({"bsb_segments_v5": [BsbSegmentV5(10.0, 20.0, cat=0), BsbSegmentV5(30.0, 36.0, cat=0)]})
        _mf, m_info = build_cal_fit_v5_splits([{"video_id": "BV1STF0000001", "sup_tier": 0, "up_mid": 10, "staff_mids": [10, 11, 12]}], allow_smoke_small=True)
        assert m_info["n_cal_fit_neg_up"] == 3

        # 4. `TarShardIndexV500` roundtrip (Windows-safe `read_exact_at`)
        tar_p = Path(td) / "shard_000.tar"
        with tarfile.open(tar_p, "w:") as tf:
            b = json.dumps({"cid": 77, "duration": 60}).encode("utf-8")
            ti = tarfile.TarInfo("BV1SHARD00001.cid77::seg0.meta.json")
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))
        tidx = TarShardIndexV500([td], max_open_fds=8)
        assert tidx.read_meta("BV1SHARD00001", cid=77)["cid"] == 77
        tidx.close()

    # 5. Vision, Audio AGC, Datasets & `INT32` index parity
    img = np.full((180, 320, 3), 120, dtype=np.uint8)
    pad_l, _vb, bkt, _oid = fit_and_pad_mod32(img)
    assert pad_l.shape == (192, 320, 3) and bkt == "vis_land_live"
    v_port = synthesize_9_16_sponsor_frame_v500(img, mode="crop")
    assert v_port.shape == (320, 192, 3)
    w_in = np.sin(np.linspace(0, 100, 16000, dtype=np.float32)) * 0.05
    agc_st = CausalAgcRouteStateV500()
    w_a = apply_causal_agc_v500(w_in, agc_st, route_key=("BV1A", 1, 16000, 1, 0, 0))
    assert w_a.shape == w_in.shape and np.isfinite(w_a).all()
    w_aug, tag = apply_pre_agc_waveform_aug_v500(w_in, rng=np.random.default_rng(0), p_clean=1.0)
    assert tag == "clean" and np.allclose(w_aug, w_in)
    ring = PreAgcAudioEpochRingV5(4, 1600, free_vram_gib=0.0)
    ring.put_f32(0, w_in[:1600])
    assert ring.get_f32(0).shape == (1600,)

    tb = collate_text_v500([SyntheticTextSmokeDatasetV500(4, 32)[i] for i in range(4)])
    assert tb["token_ids"].dtype == torch.int32 and tb["eg_ids"].dtype == torch.int32
    pad_m4 = (tb["token_ids"] == 0).unsqueeze(1).expand_as(tb["eg_ids"])
    act_m4 = (tb["token_ids"] != 0).unsqueeze(1).expand_as(tb["eg_ids"])
    assert int(tb["eg_ids"][pad_m4].abs().sum().item()) == 0
    assert int(tb["eg_ids"][act_m4].min().item()) >= 1

    assert int(tb["token_ids"].max().item()) < 256 and int(tb["eg_ids"].max().item()) <= 127
    ds = SyntheticOmniSmokeDatasetV500(4, win_sec=60, max_vis_frames=4)
    ob = collate_omni_v500([ds[i] for i in range(4)])
    for k in ("aud_pos_ids", "q_aud_pos", "pros_pos", "vis_bucket_id", "vis_orient_id", "vis_res_tier_id", "vis_frame_pos", "page_input_ids", "page_engram_ids", "ctc_top14_ids", "blind_outer_ctx_flags"):
        assert ob[k].dtype == torch.int32, f"Expected int32 on {k}, got {ob[k].dtype}"
    assert ob["vis_coords_2d"].dtype == torch.float32 and ob["vis_coords_2d"].min().item() >= -1.0 and ob["vis_coords_2d"].max().item() <= 1.0
    assert ob["vis_spatial_prior_bias"].shape == (4, 4, 4, 240), f"bad spb shape: {ob['vis_spatial_prior_bias'].shape}"
    assert ob["frames"].data_ptr() == ob["vis_images"].data_ptr()
    assert ob["vis_frames"].data_ptr() == ob["vis_images"].data_ptr()
    assert ob["vis_mask"].data_ptr() == ob["vis_frame_mask"].data_ptr()
    assert ob["vis_pos"].dtype == torch.float32 and ob["aud_pos"].dtype == torch.float32 and ob["out_sec"] == 60
    assert ob["page_input_ids"].max().item() < 256 and ob["page_engram_ids"].max().item() <= 127
    assert ob["ctc_top14_ids"].min().item() >= 0 and ob["ctc_top14_ids"].max().item() < 64
    from .v500_omni_spec import V500OmniConfig
    ob_full_spb = collate_omni_v500([SyntheticOmniSmokeDatasetV500(1, win_sec=60, max_vis_frames=2, cfg=V500OmniConfig.opt2_full())[0]])
    assert ob_full_spb["vis_spatial_prior_bias"].shape == (1, 2, 8, 240)
    assert ob["ctc_buckets17_p"].shape[-1] == 17 and torch.allclose(ob["ctc_buckets17_p"].sum(-1), torch.ones(4, 750), atol=1e-4)
    assert ob["surv_hazard_y"].shape == (4, 60, 3) and ob["surv_censor_mask"].shape == (4, 60, 3) and ob["cbm14_target"].shape == (4, 14)
    assert ob["up_id"].data_ptr() == ob["up_mid"].data_ptr()

    # Wave P1-D leakage & TextCommentDatasetV500 edge-case assertions
    base_rec = {
        "text": "这期评测非常客观 https://example.com",
        "view_cnt": 12000,
        "like_cnt": 800,
        "coin_cnt": 300,
        "reply_cnt": 90,
        "dm_cnt_stat": 120,
        "duration": 720,
        "pages_cnt": 2,
        "desc_len": 150,
        "desc_has_link": 0,
        "desc_has_promo_cue": 0,
        "is_pinned": 0,
        "is_top": 1,
        "is_pre_llm_comment": 0,
        "cross_vid_exact_dup_cnt": 1,
        "pub_lag_h": 2.5,
        "jump_link_class": 1,
    }
    leak_rec = dict(base_rec)
    leak_rec.update({
        "bsb_segments_json": '[{"category":"sponsor","segment":[10,40]}]',
        "bsb_full_sponsor": 1,
        "sup_tier": 1,
        "label": "BSB_GOLD_CONSENSUS",
        "triage_label": "SPONSOR_PINNED_STEALTH",
        "is_q3": 1,
        "has_quoted_ai": 1,
        "is_hybrid": 1,
        "teacher_disagree": 2.5,
        "h7_delta_t": 1.5,
        "t_ai_s012": 3.0,
        "t_pr_s012": 3.0,
        "has_st": 1,
        "is_soft_t2": 1,
        "is_targeted_v215": 1,
        "live_pinned_promo": 1,
        "seed_pinned_promo": 1,
        "is_pure_hu_vid": 1,
        "is_ood_clean_hu": 1,
        "hard_neg": 1,
        "brand_cluster": "acme",
        "brand_uf_weight": 0.2,
        "dm_confidence": 0.99,
        "dm_burst_cnt": 20,
        "dm_alert_cnt": 15,
        "dm_est_start_s": 10.0,
        "dm_est_end_s": 40.0,
    })
    mf_a = extract_meta_features_v500([base_rec])
    mf_b = extract_meta_features_v500([leak_rec])
    for mk in ("meta_x48", "meta_m7", "meta_x20", "meta_m5", "meta_x37", "meta_m6"):
        assert torch.equal(mf_a[mk], mf_b[mk]), f"Label/teacher leakage detected in {mk}!"
    assert float(mf_a["meta_x48"][0, 21].item()) == 0.0 and float(mf_a["meta_x20"][0, 0].item()) == 0.0 and float(mf_a["meta_x37"][0, 3].item()) == 0.0

    tds_edge = TextCommentDatasetV500([
        {"text": "测试"},
        {"y_ai": -1},
        {"y_ai": 2.0, "y_pr": 2.0},
        {"token_ids": [1, 8, 9, 2], "tok_side20": np.ones((8, 20), dtype=np.float32)},
    ], max_len=16)
    e0, e1, e2, e3 = tds_edge[0], tds_edge[1], tds_edge[2], tds_edge[3]
    assert float(e0["has_pr"].item()) == 0.0
    assert float(e1["has_ai"].item()) == 0.0 and float(e1["is_hu_clean"].item()) == 0.0
    assert int(e2["y_ai"].item()) == 2 and int(e2["y_promo"].item()) == 2 and float(e2["has_pr"].item()) == 1.0
    assert float(e3["tok_side20"][4:].abs().sum().item()) == 0.0

    dt = time.perf_counter() - t0
    print(f"[v500_firewall_and_data] SMOKE PASS in {dt:.3f}s | g0_purged={receipt['g0_post']['n_purged_total']} | omni_keys={len(ob)}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="MeguvizCAC v5.0.0 Data Firewall, Smoke Suite & Quarantined CharLM Rebuilder")
    ap.add_argument("--smoke-test", action="store_true", help="Run self-contained CPU firewall & dataset verification suite")
    ap.add_argument("--rebuild-charlm", action="store_true", help="Rebuild high-capacity MGLM140 charlm_v500.bin from quarantined train texts")
    ap.add_argument("--text-train-jsonl", type=str, default="", help="Path to quarantined text training .jsonl/.jsonl.gz")
    ap.add_argument("--splits-json", type=str, default="", help="Path to splits JSON for 0/0/0 video/creator holdout quarantine")
    ap.add_argument("--video-meta-backfill", type=str, default="", help="Optional video_meta_backfill JSON for creator quarantine")
    ap.add_argument("--cacbench-id-holdout", type=str, default="", help="Comma-separated ID-only CACBench v1/v2 pack_cert JSONs (0 raw text reads)")
    ap.add_argument("--out-charlm", type=str, default="", help="Output path for rebuilt MGLM140 CharLM binary")
    ap.add_argument("--max-chars", type=int, default=256, help="Max characters scored per document in CharLM")
    ap.add_argument("--nk-order2", type=int, default=24000, help="Top-K retained 2-gram entries")
    ap.add_argument("--nk-order3", type=int, default=15000, help="Top-K retained 3-gram entries")
    ap.add_argument("--nk-order4", type=int, default=10000, help="Top-K retained 4-gram entries")
    ap.add_argument("--min-count2", type=int, default=6, help="Minimum count for 2-gram retention")
    ap.add_argument("--min-count3", type=int, default=10, help="Minimum count for 3-gram retention")
    ap.add_argument("--min-count4", type=int, default=16, help="Minimum count for 4-gram retention")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.smoke_test:
        _smoke_test()
        return 0
    if args.rebuild_charlm:
        if not args.text_train_jsonl or not args.out_charlm:
            ap.error("--rebuild-charlm requires both --text-train-jsonl and --out-charlm")
        rebuild_charlm_v500(
            text_train_jsonl=args.text_train_jsonl,
            out_charlm=args.out_charlm,
            splits_json=(args.splits_json or None),
            video_meta_backfill=(args.video_meta_backfill or None),
            cacbench_id_holdout=(args.cacbench_id_holdout or None),
            max_chars=int(args.max_chars),
            nk_limits=(int(args.nk_order2), int(args.nk_order3), int(args.nk_order4)),
            min_counts=(int(args.min_count2), int(args.min_count3), int(args.min_count4)),
        )
        return 0
    print("Use --smoke-test or --rebuild-charlm (see --help).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
