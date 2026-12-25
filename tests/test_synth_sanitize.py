"""Regression test suite for `synth_sanitize.py` covering every real-world corpus failure mode."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import synth_sanitize as ss  # noqa: E402

CONTACT = re.compile(r"[@＠]|https?://|\bwww\.|\b1[3-9][0-9]{9}\b|身份证|加我微信|加QQ群", re.I)


class TestSynthSanitize(unittest.TestCase):
    def test_strip_all_english_and_chinese_mode_prefixes(self):
        cases = [
            ("persona_agent_plugin|摸鱼记录员 归档通勤参数：12件小物", "摸鱼记录员 归档通勤参数：12件小物"),
            ("auto_comment_concise_insight|真正拖预算的是小额高频。", "真正拖预算的是小额高频。"),
            ("summary_plugin_structured：视频围绕山路热衰展开测试。", "视频围绕山路热衰展开测试。"),
            ("lyrical_or_meme_plugin：十一层挂架把衣柜变成垂直档案室。", "十一层挂架把衣柜变成垂直档案室。"),
            ("reply_second|我倾向还会这么选，7组曝光包围已经把容错拉满。", "我倾向还会这么选，7组曝光包围已经把容错拉满。"),
            ("1|课代表补充一下，单卡24G还要看量化方案。", "课代表补充一下，单卡24G还要看量化方案。"),
            ("2|15:29那里快6秒确实夸张", "15:29那里快6秒确实夸张"),
            ("凝练金句短评模式：草履虫纤毛呈波浪状协同摆动。", "草履虫纤毛呈波浪状协同摆动。"),
            ("深度长评：这条账本值得细看，前15周备料估不准才是大头。", "这条账本值得细看，前15周备料估不准才是大头。"),
            ("课代表式字幕总结：本期人力翻唱从原片抠出12句碎词。", "本期人力翻唱从原片抠出12句碎词。"),
            ("|deep_review_long|带尾竖线测试内容在这里|", "带尾竖线测试内容在这里"),
        ]
        for raw, expected in cases:
            cleaned, rem = ss.strip_leaked_prefixes(raw)
            self.assertEqual(cleaned, expected, f"Failed on: {raw}")
            self.assertTrue(len(rem) >= 1)

    def test_preserve_kaomoji_pipes_and_benign_persona(self):
        benign_samples = [
            "像素跟班报到！这集我盯着进度条数过了哦，原作13章的东西真的只塞了十分钟，跑马灯式讲完 Σ(°△°|||) 新来的原创配角倒是有整整10分钟！",
            "摸鱼记录员存档：|ω・) 不太同意前段太碎的说法，每12拍一个高燃帧是卡在节拍上的",
            "整理姬 扫完全片：火车鸣笛5次构成听觉母题，笔记存档完毕 ｜ω・）",
            "胶囊管家复核：该段落无剪辑持续13分钟，已标记为高难度调度 ○｜￣｜＿。",
            "赛博仓鼠 打卡：名义月俸才17两，换算粮价后并不够用 |( ⊙o⊙ )真要活命还得靠第5项地方火耗补贴。",
            "归档姬 记录：9镜头乱序＋全新字幕＝第13种剧情走向，这误会剪得比正片还上头 |ू･ω･` )",
            "电子书签归档 ｜13年沪上旧报刊百张已入夹，值得二刷",
            "赛博仓鼠 已入库|每10拍切高燃帧的节奏数据被我搬回窝了 仓鼠收藏.jpg",
            "备忘录精灵 已归档：老巷5年面馆｜浇头现炒有锅气｜2元一碗量足｜辣椒油香气冲 待打卡 耶",
            "像素跟班 参数记下：样本上万 / 追踪两年 / 补觉挽回7%注意力上限 / 代谢负担仍升高 辟谣得看数据",
            "本视频要点：改造总成本600元，免钉滑轨省出1平米走道，适合租户参考。",
            "0.5流速调快反而读谱清楚，这反直觉操作我服！",
            "结构版：①3层消音填充棉；②FR4定位板清脆；③卫星轴润导轨无钢丝音。",
        ]
        for txt in benign_samples:
            self.assertIsNone(ss.detect_concat_kind(txt), f"False-positive concat on benign text: {txt}")
            cleaned, _ = ss.strip_leaked_prefixes(txt)
            self.assertEqual(cleaned, txt)

    def test_detect_and_split_all_concat_dumps(self):
        # 1. HTML <br> multi-candidate dump with truncated tail
        html_dump = (
            "电子书签 记一笔：OP第12秒黑影轮廓出现14次，字幕暗一阶。<br>"
            "值班小狐已扫完：黑影在第12秒出现14次，背景钟表指针都在倒走。<br>"
            "本喵归档完毕：第12秒黑影轮廓共14次，三条暗线齐活~<br>"
            "熬夜鸽子 字幕扫完：黑影14次、字幕暗阶、钟表倒走，这三条暗线可以存进备"
        )
        self.assertEqual(ss.detect_concat_kind(html_dump), "html_br_concat")
        segs, trunc = ss.split_concatenated_candidates(html_dump, min_len=10, len_cap_threshold=120)
        self.assertEqual(len(segs), 3)
        self.assertEqual(trunc, 1)
        self.assertTrue(all("<br>" not in s for s in segs))

        # 2. Inline `|5|` numbered glue dump
        inline_num_dump = (
            "像素跟班 扫描完毕：前半段每17拍切一个高燃帧，节奏参数很清晰 (・ω<)★ |5|"
            "字幕搬运工 记一笔：前半段卡点密度每17拍一个高燃帧，冷青高反差调色压住情绪。|5|"
            "整理姬 归档完毕：四个要素已对齐，结构完整度在"
        )
        self.assertEqual(ss.detect_concat_kind(inline_num_dump), "inline_num_concat")
        segs2, trunc2 = ss.split_concatenated_candidates(inline_num_dump, min_len=10, len_cap_threshold=120)
        self.assertEqual(len(segs2), 2)
        self.assertEqual(trunc2, 1)

        # 3. Fullwidth pipe multi-candidate dump
        fw_dump = "只折叠高分会不会误伤正常讨论｜我觉得该看整体分布｜高分不一定水军｜建议给个申诉入口"
        self.assertEqual(ss.detect_concat_kind(fw_dump), "pipe_multi_concat")
        segs3, trunc3 = ss.split_concatenated_candidates(fw_dump, min_len=6, len_cap_threshold=300)
        self.assertEqual(len(segs3), 4)
        self.assertEqual(trunc3, 0)

        # 4. Multi-slash 10-comment dump
        slash_dump = "6种阈值对照挺细的 / 39条长评抽样不算少 / 只折叠高分会不会误伤 / 扩展装多了反而卡"
        self.assertEqual(ss.detect_concat_kind(slash_dump), "slash_multi_concat")
        segs4, _ = ss.split_concatenated_candidates(slash_dump, min_len=6, len_cap_threshold=300)
        self.assertEqual(len(segs4), 4)

        # 5. Multiple persona headers glued by `|` (must NOT be misclassified as benign persona!)
        persona_multi = (
            "熬夜鸽子 记下啦 一句方言配4段反向变速直接封神 (ﾟ▽ﾟ) |"
            "观影记录姬 归档 这段剪切节奏很狠喜剧张力拉满 o(*￣▽￣*)o |"
            "笔记君 参数登记 4段反向变速喜剧效果确实稳。"
        )
        self.assertEqual(ss.detect_concat_kind(persona_multi), "pipe_multi_concat")

    def test_parse_llm_batch_output_json_and_legacy_modes(self):
        raw = "\n".join([
            "```jsonl",
            '[1, "这是标准的 JSON 数组格式评论，含正常竖线颜文字 Σ(°△°|||) 很安全。"]',
            '[1, "persona_agent_plugin|笔记君 归档：这条虽然带了模式前缀，但清洗后完全可用。"]',
            "2|2|双编号前缀泄漏也能自动剥离干净。",
            "| 2 | Markdown表格行也能准确解析！ |",
            "2|第一条拼接评论在这里。|第二条拼接评论在这里。|第三条拼接评论在这里。",
            '[3, "分区:科技数码 | 模式:deep_review_long | 这条回显了Prompt字段必须拒收"]',
            '[3, "好的，以下是为您生成的三条评论："]',
            '[3, "加我微信13800138000领资料"]',
            '[3, "这是一条正常干净且过审的评论正文。"]',
            "```",
        ])
        rows, stats = ss.parse_llm_batch_output(
            raw,
            valid_keys=[1, 2, 3],
            quotas={1: 3, 2: 3, 3: 3},
            min_len=6,
            max_len=320,
            contact_re=CONTACT,
            allow_split_salvage=False,
        )
        texts = [t for _, _, t in rows]
        self.assertEqual(len(rows), 5)
        self.assertIn("这是标准的 JSON 数组格式评论，含正常竖线颜文字 Σ(°△°|||) 很安全。", texts)
        self.assertIn("笔记君 归档：这条虽然带了模式前缀，但清洗后完全可用。", texts)
        self.assertIn("双编号前缀泄漏也能自动剥离干净。", texts)
        self.assertIn("Markdown表格行也能准确解析！", texts)
        self.assertIn("这是一条正常干净且过审的评论正文。", texts)
        self.assertEqual(stats.rejected_concat, 1)
        self.assertEqual(stats.rejected_meta_or_prompt, 2)
        self.assertEqual(stats.rejected_contact, 1)
        self.assertGreaterEqual(stats.salvaged_prefix, 2)

    def test_finish_reason_length_drops_truncated_last_line(self):
        raw = '[1, "第一条完整结尾的评论。"]\n[1, "第二条在半句话被截断没有标点'
        rows, stats = ss.parse_llm_batch_output(
            raw, valid_keys=[1], quotas={1: 5}, min_len=6, finish_reason="length"
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(stats.rejected_unparsed + stats.rejected_truncated, 1)

        raw2 = "1|第一条完整结尾的评论。\n1|第二条写到一半被token上限截断在"
        rows2, stats2 = ss.parse_llm_batch_output(
            raw2, valid_keys=[1], quotas={1: 5}, min_len=6, finish_reason="length"
        )
        self.assertEqual(len(rows2), 1)
        self.assertEqual(stats2.rejected_truncated, 1)

    def test_three_hardened_scripts_integration(self):
        import bili_round01_generate as g1
        import bili_synthetic_scale as g2
        from meguviz_cac import v04_synth_250k as g3

        p1, c1 = g1.batch_prompt(1, 4)
        p2, c2 = g2.make_prompt(1, 10)
        p3, c3 = g3.make_prompt(1, 10)
        self.assertIn("[编号", p1)
        self.assertIn("[编号", p2)
        self.assertIn("[编号", p3)
        self.assertNotIn(" | 分区:", p3)

        fake_result = {
            "selection": {"modelId": "test-model", "providerId": "test-prov"},
            "finishReason": "stop",
            "text": "\n".join([
                '[1, "测试评论带颜文字 Σ(°△°|||) 完全保留且不误切。"]',
                '[2, "第一条拼接评论。|第二条拼接评论。|第三条拼接评论。"]',
                '[3, "deep_review_long|带泄漏模式前缀会被自动剥离保留正文。"]',
                '[4, "第一条评论。<br>第二条HTML拼接评论。<br>第三条"]',
            ]),
        }
        parsed = list(g1.parse_rows(fake_result, c1, 1, "sha_test"))
        texts = [r["text"] for r in parsed]
        self.assertEqual(len(parsed), 2)
        self.assertIn("测试评论带颜文字 Σ(°△°|||) 完全保留且不误切。", texts)
        self.assertIn("带泄漏模式前缀会被自动剥离保留正文。", texts)

        # Verify trailing fake platform tags, escaped kaomoji & isolated group numbers are cleaned
        c_tag, rem1 = ss.strip_leaked_prefixes("正常评论正文。[bilibili.tv]")
        self.assertEqual(c_tag, "正常评论正文。")
        self.assertIn("FAKE_PLATFORM_TAG", rem1)
        c_num, rem2 = ss.strip_leaked_prefixes("正常评论正文。17")
        self.assertEqual(c_num, "正常评论正文。")
        self.assertIn("TRAILING_GROUP_NUM", rem2)
        # Must NOT strip Unicode Arabic digit 6 (`۶`) inside kaomoji `٩(๑•̀ω•́๑)۶`!
        c_kao6, rem_k6 = ss.strip_leaked_prefixes("整理完毕 ٩(๑•̀ω•́๑)۶")
        self.assertEqual(c_kao6, "整理完毕 ٩(๑•̀ω•́๑)۶")
        self.assertEqual(rem_k6, [])
        c_kao, rem3 = ss.strip_leaked_prefixes(r"双反斜杠测试 ¯\\\\_(ツ)_/¯")
        self.assertEqual(c_kao, r"双反斜杠测试 ¯\_(ツ)_/¯")
        self.assertIn("UNESC_KAOMOJI", rem3)

    def test_v04_all_112_templates_physically_realistic_slots(self):
        import random
        from meguviz_cac import v04_synth_250k as g3

        rng = random.Random(20261127)
        checked = 0
        for part, topics in g3.PARTITION_TOPICS.items():
            for subtopic, tpl, _parent in topics:
                for _ in range(15):
                    a, b = g3.sample_realistic_slots(subtopic, tpl, rng)
                    txt = tpl.format(a, b)
                    checked += 1
                    # Never >9成, >10分熟, >5指拨弦, >3价铁, unnatural 10+百元/千元/百年
                    m_cheng = re.search(r"(\d+)成", txt)
                    if m_cheng:
                        self.assertLessEqual(int(m_cheng.group(1)), 9, f"{subtopic}: {txt}")
                    m_xuan = re.search(r"(\d+)分熟宣", txt)
                    if m_xuan:
                        self.assertLessEqual(int(m_xuan.group(1)), 9, f"{subtopic}: {txt}")
                    m_fe = re.search(r"(\d+)价铁", txt)
                    if m_fe:
                        self.assertIn(int(m_fe.group(1)), (2, 3), f"{subtopic}: {txt}")
                    m_bai = re.search(r"(\d+)[百千]元", txt)
                    if m_bai:
                        self.assertLessEqual(int(m_bai.group(1)), 9, f"{subtopic}: {txt}")
                    if subtopic == "高海拔重装徒步装备减重":
                        self.assertGreater(a, b, f"Weight must decrease: {txt}")
                    if subtopic == "夜市小吃物价实况":
                        self.assertGreater(a, b, f"Budget must exceed single item: {txt}")
                    if subtopic == "家庭版焦糖布丁翻车救场":
                        self.assertGreaterEqual(a, 155, f"Caramel temp too low: {txt}")
                    if subtopic == "海缸珊瑚微景观开缸记录":
                        self.assertTrue(24 <= a <= 26, f"Reef temp invalid: {txt}")
                    if subtopic == "笔记本续航与静音实测":
                        self.assertGreaterEqual(a, 150, f"Screen nit too low: {txt}")
        self.assertEqual(checked, 112 * 15)


if __name__ == "__main__":
    unittest.main()
