# Meguviz B 站评论无头采集器

按标签词在 B 站自动找视频，并可手动提交 BV 队列。评论采集只收录命中昵称线索、正文线索或硬露馅模式的样本。可以从 SSH 运行并导出 JSONL。命中结果用于候选筛选，仍需独立标注。

## 无头网页采集

需要 Node.js 22.13 或更新版本，以及系统已安装的 Chrome 或 Chromium。用普通 Linux 用户执行，保留浏览器沙箱。浏览器模式使用临时资料目录，读取公开网页可见的评论和页面已加载的楼中楼。

1. 解压，进入压缩包内的目录。
2. 核对 `config.browser.json` 的 `chrome` 路径，将其指向本机 Chrome 或 Chromium。

    node collect.mjs --config config.browser.json --state ./data

默认在 B 站视频搜索页按最新发布查询优先标签词。不同关键词找到的结果先按 BV 去重，再从不同关键词的结果中轮流取候选。采集器在读取评论之前从视频页核实发布日期和实际标签。日期符合、实际标签至少命中一个优先词的 BV 才会写入持久采集队列。同一目录重新运行时会继续未完成的队列，并搜索新视频。默认每词查 1 页，每轮最多核实 120 个新候选，可用 `discovery_pages` 和 `discovery_max_candidates` 调整。

需要手动指定视频时，把 `videos.example.txt` 复制为 `videos.txt`，每行写一个 BV 号或网页地址，然后附加 `--videos videos.txt`。手动模式按既有规则优先处理命中标签的视频，同批其他符合日期条件的视频也会处理。

默认只收录北京时间 2026 年 10 月 31 日当天及以后发布的视频。日期规则按视频发布日期计算。`published_since` 可指定另一个日期，改变日期范围时请使用新的 `--state` 目录。太早的视频会记录为 `before_date`。暂时无法确认发布日期的视频会记录为 `unknown_date`，重跑可补查。

默认优先词包括 AI、肥鱼、DeepSeek、插件、动漫、鲸鱼娘、AIGC、人工智能、大模型、ChatGPT、GPT、Claude、Gemini、Grok、Qwen、Kimi、豆包、GLM、Llama 等。搜索和匹配支持「肥魚」「動漫」「鯨魚娘」，英文标签忽略大小写，并接受 `DeepSeek-R1`、`Qwen2.5` 等版本写法。配置项 `priority_video_tags` 可替换默认优先词，手动队列用空数组可按原顺序采集。日志用 `matchedVideoTags` 记录命中的词。搜索或采集遇到站点限流及登录限制时暂停，已入队的视频和已保存评论可续跑。

默认复用一个无头浏览器，通过两个并发任务访问不同视频，导航和翻页动作共用 1.5 秒起步间隔。`workers` 可设为 1 做单路对照。`max_pages` 控制每视频的扫描深度。无法读到终止标记的页面会输出 `incomplete`，可用同一命令补扫。`page_limit` 表示达到设定的扫描上限，提高 `max_pages` 后可补扫。

## 用 AccessKey 连接已授权的评论服务

使用此模式需要一条已获授权、符合下述契约的 HTTPS 评论接口。此契约供接收方对接自己的授权服务。B 站开放平台公开文档中的 Access Key 是应用 `client_id`，公开 OAuth 2.0 接口还涉及签名和 `access_token`。接收方如只持有一个 AccessKey，需先确认授权服务接受该凭证及允许读取的评论范围。

1. 把 `config.api.example.json` 复制为 `config.api.json`，将 `endpoint` 改为授权服务地址。
2. 用私有文件保存 AccessKey，只写一行。Linux 文件权限设为 0600，密钥文件应放在发布目录之外。

    node collect.mjs --config config.api.json --state ./data --access-key-file /path/to/private/access-key

接口模式的自动找视频同样通过 Chrome 打开 B 站公开搜索页。由配置的 HTTPS 服务返回视频标签和评论。使用手动 `--videos` 时，接口模式可以独立于 Chrome 运行。

采集器发出 HTTPS GET，请求参数为 `bvid` 和可选 `cursor`，通过 `Authorization: Bearer` 请求头认证。分页响应为 JSON 对象，`comments` 是数组，`next_cursor` 是非空字符串或 `null`。首个分页必须提供 `video_published_at`，支持北京时间日期（YYYY-MM-DD）、带时区的 ISO 8601 或 Unix 秒。自动入队还需要首屏提供实际视频标签的字符串数组 `video_tags`。`comments` 各项至少含 `text`，可附 `author_name`、`is_reply`、`posted_at`、`loaded_reply_count`，顶层可附 `video_title`。缺少的可选信号留空。

示例响应使用合成文本。

    {
      "video_title": "示例视频",
      "video_published_at": "2026-12-02T00:00:00+08:00",
      "video_tags": ["DeepSeek-R1", "人工智能"],
      "comments": [
        {
          "text": "这一条记下",
          "posted_at": "2026-12-02T00:02:00+08:00",
          "is_reply": false,
          "loaded_reply_count": 0
        }
      ],
      "next_cursor": null
    }

## 筛选和导出

- 昵称和常见正文规则沿用原标注扩展，包括鲸、肥鱼、白饭和「这一条」「记着」「自动评论」等线索。两类规则是或关系。
- 硬露馅额外识别 `<USER>`、`已浏览 N 条视频`、`BGM：没认出来`、`［…］`。`matched_by` 记录命中的类别。全角括号及其他模式也可能出现在正常评论里，审定时需结合上下文。
- `meta_signals` 可包含北京时间的 `cron_01_02`、`cron_00_04`、`cron_30_34`、`cron_qtr15`、`is_night_cst`，以及 `pub_to_post_lag_sec`、`is_top_level`、`thread_loaded_reply_zero`、`title_lcs_len`。已加载回复数和实际总回复数是不同的观测量。
- `same_video_max_3gram_jaccard` 是同视频已收录、去重评论之间的最大字符三元组 Jaccard 相似度。计算采用倒排索引。`cross_video_template_dup_cnt` 是去空白和常见表情后，同一模板命中的其他视频数。两项均在导出时重算。缺少可比较样本时，相似度字段留空。
- 数据库和 JSONL 保存脱敏后的正文、视频号、正文派生的评论键、层级和匹配信号。昵称用于内存匹配。常见联系方式、链接、账号标识及用户提及会在正文中替换。

采集器把符合规则的批次直接提交到 `data/comments.sqlite3`，结束时刷新 `data/comments.jsonl`。正文跨视频去重，模板在不同视频出现的次数仍保留。收到访问限制或登录提示时停止派发，退出码为 2，已提交批次可继续导出。API 模式禁止重定向，以保持密钥只发送给配置的接口。

重跑同一条命令会复用 SQLite 状态，跳过已完成的视频。单独导出已有数据使用以下命令。

    node collect.mjs --export-only --state ./data

## 终端打标

创建一个项目，同时导入采集结果或其他 JSON／JSONL 文件。

    node label.mjs ./data/comments.jsonl ./more.json --state ./reviews.sqlite3

断开 SSH 或退出后，只需要重新打开同一个项目数据库。

    node label.mjs --state ./reviews.sqlite3

工作中按 `I` 可以追加文件。粘贴一个路径，或用 `|` 分隔多个路径，也可分别给路径加引号。回车后开始后台导入，可以继续打标。单个文件出错时，其余文件仍会处理。进程在导入途中中断时，重开项目会重新读取未完成的文件并去重，已写入的标签会保留。支持评论数组、单条对象、JSONL，以及用 `rows`、`comments`、`records`、`items`、`samples` 或 `data` 包裹的常见结构。正文可以用 `text`、`review_text`、`content`、`message`、`comment` 或 `content.message` 表示。

同一评论 ID 或同一视频内正文经全半角和空白归一化后相同的记录会合并。无视频号的记录在无视频号的队列内按正文去重。不同来源的可用元数据和批次上下文会聚合，字段值冲突可在右栏查看。已有的人工标签优先保留，导入报告会提示标签冲突。原文件旁有旧版 `.labels.sqlite3` 时，导入对应原文件即可接上旧标签。

宽终端左侧是正文，右侧是元数据。已知行为信号使用中文标签，未知字段、嵌套值和批次上下文也可滚动查看。窄终端用 Tab 切换正文和元数据。建议将终端开到至少 100 列，以便两栏同时显示。

正文和元数据里的已知昵称及可识别的 @ 提及用亮青色显示。终端设置 NO_COLOR 时关闭颜色。

| 键 | 动作 |
| --- | --- |
| 1 / 2 / 3 | 是 AI／不是 AI／不确定，自动保存并进入下一条待标 |
| ← / → / N | 上一条／下一条／下一个待标 |
| Tab / ↑↓ / PgUp / PgDn | 切换滚动焦点、逐行或逐页滚动 |
| I / U | 追加导入／撤销上一笔，重开项目后也可撤销 |
| E | 选择导出格式，`J` 为 JSON、`L` 为 JSONL、`T` 为 TXT |
| Q | 导出本会话最近选择的格式并退出，首次默认 JSONL |

每次按 `1`、`2`、`3` 都立即提交标签和下一条位置。SQLite 项目包含导入内容、标签和进度。未指定 `--state` 时，以第一个导入文件旁的 `.labels.sqlite3` 为项目，无文件时打开当前目录的 `reviews.sqlite3`。所有导出只包含已打标评论，「不确定」保留为独立状态。

JSON 输出为数组，JSONL 每行一个对象，两种格式均保留来源字段和元数据。`y_ai` 对应 1、0、null，外部文件原有的账号字段也会按原样导出。TXT 是带表头的 UTF-8 文本，每行包含中文标签、`y_ai` 和评论正文。可以按扩展名选格式，或用 `--format` 明确指定。只导出已有标签可用以下命令。

    node label.mjs --state ./reviews.sqlite3 --export-only --out ./result.json
    node label.mjs --state ./reviews.sqlite3 --export-only --out ./result.txt
