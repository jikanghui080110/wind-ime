#!/usr/bin/env python3
"""Generate / validate the blind evaluation sets Tests/blind_short_cases.tsv and Tests/blind_long_cases.tsv.

The sentences below were written independently as everyday typing input (not used to tune the engine).
Pinyin is produced automatically from:
  1. vendor/extra-words/phrase-pinyin-data/pinyin.txt   (primary phrase table, longest match)
  2. vendor/extra-words/cc-cedict/cc_cedict.txt         (supplementary phrase table)
  3. vendor/rime-pinyin-simp/pinyin_simp.dict.yaml      (single-character fallback: highest-frequency reading)
Tones are stripped; ü is written as "v"; output is lowercase full pinyin with no spaces or apostrophes.

A small OVERRIDES table records readings that greedy phrase matching or the single-character fallback gets
wrong in context (e.g. the particle 地 = de, 得 = děi "must", 落下 = luò xià, 还给 = hái gěi, 都会 = dōu huì).
Every override is asserted against the character it applies to, so a typo cannot silently corrupt a case.

Usage:
    python3 Tools/make_blind_cases.py            # write both TSV files
    python3 Tools/make_blind_cases.py --check    # validate the TSVs on disk (pinyin, counts, dedupe)
    python3 Tools/make_blind_cases.py --review   # print sentence / pinyin / override report for manual review
"""
import argparse
import collections
import glob
import os
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHRASE_FILES = [
    (os.path.join(ROOT, "vendor", "extra-words", "phrase-pinyin-data", "pinyin.txt"), 2),
    (os.path.join(ROOT, "vendor", "extra-words", "cc-cedict", "cc_cedict.txt"), 1),
]
RIME_DICT = os.path.join(ROOT, "vendor", "rime-pinyin-simp", "pinyin_simp.dict.yaml")
OUT_SHORT = os.path.join(ROOT, "Tests", "blind_short_cases.tsv")
OUT_LONG = os.path.join(ROOT, "Tests", "blind_long_cases.tsv")

SHORT_TAGS = [
    "greetings", "food", "weather", "travel", "work", "family", "shopping",
    "study", "health", "tech", "emotions", "time", "homophones",
]

SHORT = {
    "greetings": [
        "早上好祝你今天心情愉快",
        "好久没见了你最近怎么样",
        "谢谢你的帮助我会记住的",
        "不客气有需要随时找我",
        "晚上好今天过得怎么样",
        "新年快乐祝你们全家幸福",
        "很高兴认识你请多关照",
        "路上小心到了给我发消息",
        "周末愉快下周见",
        "抱歉让你久等了我来晚了",
        "麻烦你跑这一趟谢谢了",
        "恭喜你考试通过了",
        "请多包涵有什么问题告诉我",
        "祝你一路平安",
    ],
    "food": [
        "中午我们去吃饺子吧",
        "老板来一份蛋炒饭",
        "这碗汤有点咸了",
        "我想吃一个苹果",
        "你尝一口这个蛋糕",
        "晚饭我想吃点清淡的",
        "楼下新开了家面馆",
        "请帮我加点醋和辣椒",
        "我早饭只喝了一杯牛奶",
        "这个西瓜特别甜",
        "服务员麻烦结一下账",
        "冰箱里还有鸡蛋和青菜",
        "我今天想自己做饭吃",
        "这家店的红烧肉很香",
        "你吃饭别玩手机了",
    ],
    "weather": [
        "明天好像要降温了",
        "昨晚下了一夜的雪",
        "今天最高气温三十度",
        "出门记得带把伞",
        "下午可能会有雷阵雨",
        "这几天天气都很晴朗",
        "秋天的风很凉快",
        "雾太大了开车慢点",
        "明天是个大晴天",
        "外面刮起了大风",
        "这场雨下得真及时",
        "早上起来外面白茫茫一片",
        "我查了天气预报明天有雨",
    ],
    "travel": [
        "我们下周一出发去杭州",
        "请问去机场坐哪条地铁",
        "飞机晚点了两个小时",
        "我订了一间大床房",
        "帮我叫一辆出租车",
        "这个景点要提前预约",
        "我们明天一早坐高铁去南京",
        "行李托运在几号柜台",
        "请问附近有地铁站吗",
        "我想买张去上海的票",
        "酒店离火车站有点远",
        "你护照和身份证带了吗",
        "山顶的风景太美了",
        "我们是自驾游还是跟团",
        "车快开了我们赶紧上车",
    ],
    "work": [
        "这个方案我晚上改好",
        "领导让我明天出一份报告",
        "我们团队这周要上线新版本",
        "下午两点有个客户会议",
        "这份合同需要你签字",
        "我今天要加班到九点",
        "同事帮我解决了一个难题",
        "明天上午我要去客户那里",
        "这个月的业绩超过了目标",
        "请假需要提前一天申请",
        "我刚入职还在熟悉业务",
        "老板今天心情不太好",
        "这周的排班表已经发群了",
        "我下午三点出差去广州",
    ],
    "family": [
        "奶奶每天早上都去锻炼身体",
        "我妈妈做的菜最好吃",
        "周末我们全家一起打扫卫生",
        "我爸爸喜欢在阳台养花",
        "妹妹今年刚考上大学",
        "爷爷正在教弟弟下象棋",
        "我们一家打算暑假去旅游",
        "阿姨下个月要来我家住几天",
        "我弟弟特别调皮捣蛋",
        "外公外婆身体都挺硬朗",
        "姑姑给我织了一条围巾",
        "我叔叔在银行上班",
    ],
    "shopping": [
        "这瓶饮料多少钱一瓶",
        "有没有大一点的尺码",
        "我可以试穿一下吗",
        "这双鞋穿着有点挤脚",
        "帮我拿个新的看看",
        "我想买点水果带回家",
        "这个包打折后便宜很多",
        "超市今天人特别多",
        "我买了三斤苹果和两斤香蕉",
        "这个颜色不太适合我",
        "可以刷卡吗还是只能付现金",
        "快递说今天下午能送到",
        "我昨天在网上买了个台灯",
    ],
    "study": [
        "明天上午有两节英语课",
        "我昨晚复习到十二点",
        "这道数学题我算不出来",
        "老师让我们写一篇作文",
        "图书馆里特别安静",
        "我单词还没背完呢",
        "这门课下周三期末考试",
        "他的笔记做得非常认真",
        "我打算报个口语培训班",
        "你需要交一份读书报告",
        "上课的时候不要开小差",
        "我申请了学校的奖学金",
        "同学们都在认真听讲",
    ],
    "health": [
        "我嗓子有点疼想喝点热水",
        "昨晚没睡好今天头有点晕",
        "医生让我多喝水多休息",
        "我下午要去医院拿体检报告",
        "这几天降温记得多穿件外套",
        "我感冒了得去买点药",
        "每天坚持运动对身体好",
        "牙疼起来真是受不了",
        "我预约了明天上午的号",
        "他扭伤了脚需要休息几天",
        "吃药之前记得先吃饭",
        "我最近血压有点偏高",
        "饭后散步有助于消化",
        "我爸每天坚持吃药控制血糖",
    ],
    "tech": [
        "我的电脑突然死机了",
        "这个软件更新完打不开了",
        "我手机只剩一点电了",
        "你帮我把这张照片发给我",
        "网速太慢了视频一直卡",
        "密码忘记了怎么找回",
        "我把文件保存到桌面了",
        "这个耳机音质还不错",
        "充电器落在办公室了",
        "电脑系统要不要升级",
        "我昨天备份了所有照片",
        "请把会议链接发到群里",
        "他说这个程序有个漏洞",
    ],
    "emotions": [
        "听到这个消息我很难过",
        "我最近压力有点大",
        "别灰心下次一定会更好",
        "我紧张得手心都出汗了",
        "这件事让我特别感动",
        "我现在心情好多了",
        "我觉得有点委屈想哭",
        "他开心得跳了起来",
        "我对这次结果挺满意的",
        "想到要见面我就很激动",
        "这么晚了你怎么还没睡",
        "我真的很感激你的帮忙",
        "别生气了我不是故意的",
    ],
    "time": [
        "今天是几月几号",
        "现在已经是晚上十点了",
        "我们约在周六下午三点吧",
        "我每天七点准时起床",
        "还有十分钟就下课了",
        "去年夏天我们去海边玩了",
        "明天就是我的生日了",
        "下个月十号发工资",
        "这个月底就要放假了",
        "我们是去年认识的",
        "你什么时候方便我们聊聊",
        "中午十二点记得准时吃饭",
        "他每天六点下班回家",
    ],
    "homophones": [
        "请把桌上的杯子递给我",
        "他坐在沙发上看电视",
        "我在地铁上遇到老同学",
        "这本书我读了三遍",
        "你说的话我没听清楚",
        "我们把计划再确认一下",
        "她突然想起钥匙没带",
        "弟弟正在做数学作业",
        "这件衬衫洗得很干净",
        "天空蓝得像大海一样",
        "我想和你一起去看海",
        "你再仔细检查一遍吧",
        "他的字写得很工整",
        "我的座位在第一排",
        "树上的苹果都红了",
        "每个人都有自己的梦想",
        "已经这么晚了快回家吧",
        "我尽量把事情做好",
        "这周末我要去参加婚礼",
        "他平时很少迟到",
    ],
}

LONG = [
    ("work", "明天上午九点我要去客户公司开会讨论新项目的方案"),
    ("work", "这份报告我昨天加班到很晚才写完今天还要再修改一遍"),
    ("family", "周末我打算带爸爸妈妈去郊区的农家乐吃顿饭放松一下"),
    ("family", "奶奶今年已经八十岁了但是身体还特别硬朗每天都去公园散步"),
    ("travel", "我们下个月打算坐高铁去杭州玩两天顺便看看西湖的风景"),
    ("travel", "请问从这里坐地铁到机场大概需要多长时间路上会不会堵车"),
    ("travel", "这次出差我要去三个城市所以提前订好了酒店和高铁票"),
    ("food", "这家新开的川菜馆味道很正宗就是稍微有点辣你能吃辣吗"),
    ("food", "晚上我想自己做几个菜一个西红柿炒鸡蛋再炒个青菜就够了"),
    ("weather", "天气预报说明天下午开始降温还会下小雨出门记得多穿件衣服"),
    ("weather", "今天早上的雾特别大开车上班的路上我比平时多花了半个小时"),
    ("shopping", "我在网上看中了一件外套但是不知道尺码合不合适想先去店里试试"),
    ("shopping", "超市的水果今天打折我买了些苹果和橙子还给家里带了一箱牛奶"),
    ("study", "这学期的期末考试下周三开始我得抓紧时间把落下的内容都补上"),
    ("study", "老师布置的论文下周就要交了可是我还没想好具体写什么题目"),
    ("study", "我最近在准备英语口语考试每天早上都会抽出半个小时练习发音"),
    ("health", "医生建议我每天坚持锻炼身体少吃油腻的东西晚上尽量早点休息"),
    ("health", "我爸爸最近血压有点高所以妈妈做饭的时候都尽量少放盐和油"),
    ("health", "这几天天气变化很大我有点感冒了下午准备去医院开点药"),
    ("tech", "我的手机用了三年多了最近总是卡顿我打算换一台新的"),
    ("tech", "刚才电脑突然蓝屏了还好我提前保存了文件不然今天的工作就白做了"),
    ("tech", "这个软件更新以后界面变了不少不过用起来比以前更方便了"),
    ("emotions", "听到你找到新工作的通知我特别高兴真替你感到开心"),
    ("emotions", "虽然今天工作特别累但是看到家人都在等我吃饭就觉得值得"),
    ("time", "时间过得真快转眼间我们大学毕业已经整整十年了"),
    ("time", "每天早上的地铁都非常拥挤所以我一般提前二十分钟出门"),
    ("greetings", "好久没有见到你了最近工作忙不忙有时间出来一起吃个饭吧"),
    ("greetings", "谢谢你这段时间对我的照顾有空的话我请你喝杯咖啡吧"),
    ("travel", "周末我们一家人打算去郊外爬山听说山上的枫叶现在已经红了"),
    ("work", "下周一我要向领导汇报这个季度的销售情况所以我得提前准备好材料"),
    ("food", "早上时间太紧我通常在楼下买两个包子一杯豆浆带到公司吃"),
    ("shopping", "这件衣服款式很好看可是价格有点贵我想等打折的时候再买"),
    ("study", "图书馆的自习室每天早上八点开门去晚了就没有座位了"),
    ("family", "我妹妹今年上高一住校每个周末才回家一次我们全家都挺想她的"),
    ("health", "坚持跑步半年以后我发现自己不仅瘦了而且睡眠质量也好多了"),
    ("tech", "请你把那份表格重新整理一下然后发到我的邮箱里谢谢"),
    ("emotions", "第一次站在台上演讲的时候我紧张得手心全是汗声音都在发抖"),
    ("work", "同事昨天请了一天假所以他的工作暂时由我来负责处理"),
    ("travel", "我们本来计划昨天下午出发但是因为下大雨只好推迟到今天"),
    ("weather", "今年夏天特别热连续好几天都是三十五度以上的高温天气"),
    ("shopping", "我想给妈妈买一条围巾作为生日礼物你觉得什么颜色比较合适"),
    ("food", "这家早餐店的豆浆和油条特别好吃每天都排着很长的队"),
    ("family", "昨天是我和妻子结婚五周年的纪念日我们晚上去吃了顿大餐"),
    ("homophones", "他慢慢地走过来把手中的文件放在了桌子上然后认真地看了起来"),
    ("homophones", "他跑得非常快一下子就冲到了终点大家都高兴地为他鼓掌"),
    ("study", "我打算利用这个假期好好复习一下以前学过的内容争取考个好成绩"),
    ("work", "今天的会议开得特别顺利大家很快就达成了一致意见"),
    ("greetings", "祝你生日快乐希望你新的一年里身体健康万事如意"),
]

# Manual, context-reviewed corrections to the automatic conversion.
# sentence -> {character_index: (expected_char, pinyin)}. Verified by _validate_overrides().
OVERRIDES = {
    # 了得 was greedily matched as the word liǎode; here 了 is the particle and 得 means "must" (děi).
    "我感冒了得去买点药": {3: ("了", "le"), 4: ("得", "dei")},
    # 落下 was matched as là xià; 落下的内容 is luò xià.
    "这学期的期末考试下周三开始我得抓紧时间把落下的内容都补上": {14: ("得", "dei"), 20: ("落", "luo")},
    # 还给 was matched as huán gěi; here 还 means "also" (hái).
    "超市的水果今天打折我买了些苹果和橙子还给家里带了一箱牛奶": {18: ("还", "hai")},
    # 都会 was matched as dūhuì "metropolis"; here it is dōu huì "all will".
    "我最近在准备英语口语考试每天早上都会抽出半个小时练习发音": {16: ("都", "dou")},
    "下周一我要向领导汇报这个季度的销售情况所以我得提前准备好材料": {22: ("得", "dei")},
    # 地 as a structural particle takes the neutral reading de, not dì.
    "他慢慢地走过来把手中的文件放在了桌子上然后认真地看了起来": {3: ("地", "de"), 23: ("地", "de")},
    "他跑得非常快一下子就冲到了终点大家都高兴地为他鼓掌": {20: ("地", "de")},
}


def strip_syllable(syl):
    """Turn a tone-marked pinyin syllable into lowercase toneless pinyin (ü -> v)."""
    decomposed = unicodedata.normalize("NFD", syl.lower())
    out = []
    i = 0
    while i < len(decomposed):
        ch = decomposed[i]
        marks = ""
        j = i + 1
        while j < len(decomposed) and unicodedata.combining(decomposed[j]):
            marks += decomposed[j]
            j += 1
        if ch == "u" and "̈" in marks:  # u with diaeresis = ü
            out.append("v")
        elif "a" <= ch <= "z":
            out.append(ch)
        i = j
    return "".join(out)


def is_cjk(ch):
    return "一" <= ch <= "鿿"


class Converter:
    def __init__(self):
        self.phrases = {}
        for path, pri in PHRASE_FILES:
            with open(path, encoding="utf-8") as fh:
                for raw in fh:
                    line = raw.split("#", 1)[0].strip()
                    if not line or ":" not in line:
                        continue
                    phrase, py = line.split(":", 1)
                    phrase = phrase.strip()
                    syls = [strip_syllable(x) for x in py.split()]
                    if not phrase or len(syls) != len(phrase):
                        continue
                    if not all(is_cjk(c) for c in phrase) or not all(syls):
                        continue
                    prev = self.phrases.get(phrase)
                    if prev is None or pri > prev[0]:
                        self.phrases[phrase] = (pri, syls)
        self.max_phrase = max(len(p) for p in self.phrases)

        self.char_readings = collections.defaultdict(dict)
        with open(RIME_DICT, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        start = next(i for i, l in enumerate(lines) if l.strip() == "...") + 1
        for line in lines[start:]:
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            ch, py, weight = parts
            if len(ch) == 1 and is_cjk(ch) and py and py.isalpha():
                prev = self.char_readings[ch].get(py, 0)
                if int(weight) > prev:
                    self.char_readings[ch][py] = int(weight)

    def default_reading(self, ch):
        readings = self.char_readings.get(ch)
        if not readings:
            return None
        return sorted(readings.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    def convert(self, sentence, overrides=None):
        """Return (pinyin_string, syllables, notes). notes flags phrase-disambiguated / ambiguous readings."""
        syllables = []
        notes = []
        i = 0
        n = len(sentence)
        while i < n:
            matched = None
            for length in range(min(self.max_phrase, n - i), 1, -1):
                word = sentence[i:i + length]
                if word in self.phrases:
                    matched = word
                    break
            if matched:
                readings = self.phrases[matched][1]
                syllables.extend(readings)
                for k, ch in enumerate(matched):
                    default = self.default_reading(ch)
                    if len(self.char_readings.get(ch, {})) > 1 and readings[k] != default:
                        notes.append("%s@%d=%s (default %s)" % (ch, i + k, readings[k], default))
                i += len(matched)
            else:
                ch = sentence[i]
                readings = self.char_readings.get(ch)
                if not readings:
                    raise ValueError("no pinyin reading for %r (U+%04X) in %s" % (ch, ord(ch), sentence))
                reading = self.default_reading(ch)
                syllables.append(reading)
                if len(readings) > 1:
                    notes.append("%s@%d=%s [%s]" % (
                        ch, i, reading,
                        ",".join(k for k, _ in sorted(readings.items(), key=lambda kv: -kv[1])),
                    ))
                i += 1

        for idx, (expected_char, reading) in sorted((overrides or {}).items()):
            if idx < 0 or idx >= n or sentence[idx] != expected_char:
                raise ValueError("override index %d expects %r but sentence %r has %r" % (
                    idx, expected_char, sentence, sentence[idx] if 0 <= idx < n else "<out of range>"))
            valid = self.char_readings.get(expected_char, {})
            if reading not in valid:
                raise ValueError("override reading %r is not a known reading of %r (%s)" % (
                    reading, expected_char, ",".join(sorted(valid))))
            if syllables[idx] != reading:
                notes.append("override %s@%d: %s -> %s" % (expected_char, idx, syllables[idx], reading))
            syllables[idx] = reading

        return "".join(syllables), syllables, notes


def validate_sources(converter):
    """Sanity-check the embedded data: lengths, tags, internal and cross-set duplicates, overrides."""
    problems = []
    seen = {}
    if list(SHORT.keys()) != SHORT_TAGS:
        problems.append("SHORT keys/order differ from SHORT_TAGS")
    short_sentences = []
    for tag in SHORT_TAGS:
        lines = SHORT[tag]
        if not lines:
            problems.append("tag %s has no sentences" % tag)
        for s in lines:
            if not all(is_cjk(c) for c in s):
                problems.append("non-CJK character in short sentence: %r" % s)
            if not 6 <= len(s) <= 18:
                problems.append("short sentence length %d not in 6..18: %r" % (len(s), s))
            if s in seen:
                problems.append("duplicate sentence %r (%s and %s)" % (s, seen[s], tag))
            seen[s] = tag
            short_sentences.append((tag, s))
    for tag, s in LONG:
        if not all(is_cjk(c) for c in s):
            problems.append("non-CJK character in long sentence: %r" % s)
        if not 20 <= len(s) <= 40:
            problems.append("long sentence length %d not in 20..40: %r" % (len(s), s))
        if s in seen:
            problems.append("duplicate sentence %r (%s and %s)" % (s, seen[s], tag))
        seen[s] = "long:" + tag
    if len(short_sentences) < 150:
        problems.append("only %d short sentences (need >= 150)" % len(short_sentences))
    if len(LONG) < 40:
        problems.append("only %d long sentences (need >= 40)" % len(LONG))

    # Dedupe against the pre-existing test sets (not against our own output files).
    ours = {OUT_SHORT, OUT_LONG}
    for path in sorted(glob.glob(os.path.join(ROOT, "Tests", "*.tsv"))):
        if os.path.abspath(path) in ours:
            continue
        with open(path, encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, 1):
                line = raw.rstrip("\r\n")
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                cols = line.split("\t")
                if len(cols) < 2:
                    continue
                sentence = cols[1].strip()
                if sentence in seen:
                    problems.append("sentence %r also appears in %s:%d" % (sentence, os.path.basename(path), line_no))

    all_keys = set(OVERRIDES)
    embedded = {s for _, s in short_sentences} | {s for _, s in LONG}
    for key in all_keys:
        if key not in embedded:
            problems.append("override for sentence not in data: %r" % key)
        try:
            converter.convert(key, OVERRIDES[key])
        except ValueError as exc:
            problems.append("bad override: %s" % exc)
    return problems


def build_rows(converter):
    """Return (short_rows, long_rows), each a list of (pinyin, sentence, tag)."""
    short_rows = []
    for tag in SHORT_TAGS:
        for sentence in SHORT[tag]:
            pinyin, _, _ = converter.convert(sentence, OVERRIDES.get(sentence))
            short_rows.append((pinyin, sentence, tag))
    long_rows = []
    for tag, sentence in LONG:
        pinyin, _, _ = converter.convert(sentence, OVERRIDES.get(sentence))
        long_rows.append((pinyin, sentence, tag))
    # No duplicate pinyin inside or across the new sets.
    seen = {}
    for name, rows in (("short", short_rows), ("long", long_rows)):
        for pinyin, sentence, _ in rows:
            if pinyin in seen:
                print("warning: duplicate pinyin %s: %s / %s" % (pinyin, seen[pinyin], sentence), file=sys.stderr)
            seen[pinyin] = sentence
    return short_rows, long_rows


def write_tsv(path, comment_lines, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for c in comment_lines:
            fh.write("# %s\n" % c)
        for pinyin, sentence, tag in rows:
            fh.write("%s\t%s\t%s\n" % (pinyin, sentence, tag))


def read_tsv(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            line = raw.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) != 3:
                raise ValueError("%s:%d: expected 3 columns, got %d" % (path, line_no, len(cols)))
            rows.append(tuple(c.strip() for c in cols))
    return rows


def cmd_generate(converter, short_rows, long_rows):
    write_tsv(
        OUT_SHORT,
        [
            "Blind short-sentence evaluation set: %d everyday sentences (6-18 characters), written independently" % len(short_rows),
            "of the tuning sets and not used to adjust the engine. Do not tune against these rows.",
            "Pinyin is lowercase full pinyin without spaces or apostrophes, generated from the phrase table plus",
            "character fallback (see Tools/make_blind_cases.py) and manually reviewed for polyphonic characters.",
            "Columns: pinyin<TAB>expected_sentence<TAB>tag",
        ],
        short_rows,
    )
    write_tsv(
        OUT_LONG,
        [
            "Blind long-sentence evaluation set: %d everyday sentences (20-40 characters), written independently" % len(long_rows),
            "of the tuning sets and not used to adjust the engine. Do not tune against these rows.",
            "Pinyin is lowercase full pinyin without spaces or apostrophes, generated from the phrase table plus",
            "character fallback (see Tools/make_blind_cases.py) and manually reviewed for polyphonic characters.",
            "Columns: pinyin<TAB>expected_sentence<TAB>tag",
        ],
        long_rows,
    )
    print("wrote %s (%d rows)" % (OUT_SHORT, len(short_rows)))
    print("wrote %s (%d rows)" % (OUT_LONG, len(long_rows)))


def cmd_check(converter, short_rows, long_rows):
    problems = []
    for path, expected in ((OUT_SHORT, short_rows), (OUT_LONG, long_rows)):
        if not os.path.isfile(path):
            problems.append("missing file: %s" % path)
            continue
        try:
            actual = read_tsv(path)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if len(actual) != len(expected):
            problems.append("%s: %d rows on disk, expected %d" % (path, len(actual), len(expected)))
        for idx, (got, want) in enumerate(zip(actual, expected)):
            if got != want:
                problems.append("%s row %d mismatch: disk=%r generated=%r" % (os.path.basename(path), idx + 1, got, want))
    if problems:
        for p in problems:
            print("FAIL:", p)
        return 1
    print("OK: %s (%d rows) and %s (%d rows) match the reviewed generation" % (
        os.path.basename(OUT_SHORT), len(short_rows), os.path.basename(OUT_LONG), len(long_rows)))
    return 0


def cmd_review(converter, short_rows, long_rows):
    def show(label, rows):
        print("== %s (%d rows) ==" % (label, len(rows)))
        for pinyin, sentence, tag in rows:
            _, syllables, notes = converter.convert(sentence, OVERRIDES.get(sentence))
            flags = [n for n in notes if "override" in n or "default" in n]
            print("%s [%s] %s" % (sentence, tag, " ".join(syllables)))
            if flags:
                print("    !! " + "; ".join(flags))
    show("short", short_rows)
    show("long", long_rows)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate or validate the blind sentence TSVs.")
    ap.add_argument("--check", action="store_true", help="validate Tests/blind_*_cases.tsv against the reviewed generation")
    ap.add_argument("--review", action="store_true", help="print sentence / syllable / polyphone report for manual review")
    args = ap.parse_args(argv)

    converter = Converter()
    source_problems = validate_sources(converter)
    if source_problems:
        for p in source_problems:
            print("FAIL:", p)
        return 1
    short_rows, long_rows = build_rows(converter)
    if args.check:
        return cmd_check(converter, short_rows, long_rows)
    if args.review:
        return cmd_review(converter, short_rows, long_rows)
    cmd_generate(converter, short_rows, long_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
