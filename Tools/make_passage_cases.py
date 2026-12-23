#!/usr/bin/env python3
"""Generate and validate Tests/passage_cases.tsv: multi-hundred-character Chinese passages.

Each row is a realistic passage of roughly 350-550 Chinese characters (including punctuation).
Pinyin is generated with the same reviewed converter used for the blind sentence sets
(Tools/make_blind_cases.py: phrase tables + single-character fallback + explicit context
overrides for polyphonic readings).

Columns (TAB-separated):
    id                       passage identifier (p1 ...)
    expected_text            passage text with Chinese punctuation
    pinyin                   continuous toneless full pinyin of all Han characters (no separators)
    clauses                  pinyin for each Han run, joined by '|' (one chunk between punctuation)
    han_count                number of Han characters
    tag                      topic tag

The passage evaluator (`pinyin-cli --passage-eval Tests/passage_cases.tsv`) uses `clauses`
to type the text naturally (committing each clause with Space, clearing context at punctuation)
and `pinyin` to stress-test the entire passage as one continuous composition.

Usage:
    python3 Tools/make_passage_cases.py            # write Tests/passage_cases.tsv
    python3 Tools/make_passage_cases.py --check    # validate the TSV on disk
    python3 Tools/make_passage_cases.py --review   # print conversion notes
"""
import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "Tools"))
from make_blind_cases import Converter  # noqa: E402

OUT = os.path.join(ROOT, "Tests", "passage_cases.tsv")

# Overrides are keyed by the character index in the *Han-only* concatenation of the passage.
# Every override is asserted by the converter against the expected character.
PASSAGES = [
    (
        "p1",
        "work",
        "早上七点闹钟准时响起，我起床洗漱后简单吃了点早餐，然后背着包出门赶地铁。今天的天气比昨天凉快一些，"
        "路上没有堵车，所以到公司的时候还不到八点半。上午我先把昨天剩下的报告整理完，又和同事讨论了下周的"
        "项目安排，大家觉得原来的方案有些复杂，需要再简化一下流程。中午我们去了楼下新开的面馆，点了一碗"
        "牛肉面和一盘青菜，味道还不错，价格也很实惠。下午两点有一个客户会议，我提前准备好了资料，会议进行"
        "得比较顺利，对方对我们的产品很感兴趣，希望下周能再详细谈一次。下班以后我去超市买了些水果和牛奶，"
        "回家做了一顿简单的晚饭，然后坐在沙发上看了会儿书，十一点左右就休息了。回到家以后，我把第二天要穿"
        "的衣服提前准备好，又把冰箱里过期的食物清理干净。临睡前我看了会儿手机，顺便把明天的日程记在备忘录"
        "里，提醒自己上午十点别忘了给客户回电话。窗外很安静，偶尔能听到远处汽车经过的声音，这一天虽然忙碌，"
        "但是过得很充实。第二天是周末，我打算好好睡个懒觉，然后去附近的菜市场买些新鲜的蔬菜和水果。中午约了"
        "两个老朋友一起吃饭，我们已经很久没有见面了，大家聊了很多以前的事情，也分享了各自最近的生活和工作。"
        "下午我们沿着河边慢慢走了一段路，天气不冷不热，路边的树已经长出了新叶子。晚上回到家，我把这一周的"
        "花费记在账本上，又列了一份下个月的购物清单。虽然都是些平常的小事，但是认真安排以后，生活看起来更"
        "有条理了。",
        {},
    ),
    (
        "p2",
        "family",
        "周末一大早，我和家人开车去郊区的公园玩。路上孩子们特别兴奋，一直在讨论等会儿要放风筝还是骑自行车。"
        "到了公园以后，我们先在湖边找了一块草地铺上垫子，把带来的水果、面包和饮料摆好。中午阳光很好，微风"
        "吹过来很舒服，爸爸妈妈坐在树下聊天，我和妹妹沿着小路走了一圈，看到很多人在拍照。下午忽然飘来几片"
        "乌云，没过多久就下起了小雨，我们赶紧收拾东西回到车里。回家的路上交通有点拥挤，到家已经快六点了。"
        "晚上大家一起包饺子，虽然形状不太好看，但是吃起来特别香。吃完饭我们看了一部老电影，父母笑得很开心，"
        "我觉得这样的周末过得很有意义。第二天早上起床后，我把昨天拍的照片整理好发给了家人，大家还在群里讨论"
        "下次去哪里玩。妈妈建议等天气再暖和一点，我们可以去海边住两天，让孩子们看看大海。我觉得这个主意不错，"
        "于是开始查酒店和路线，顺便把需要带的东西列了一张清单。",
        {134: ("没", "mei")},
    ),
    (
        "p3",
        "study",
        "这段时间我正在准备一个重要的考试，每天早上都会提前一个小时到图书馆复习。图书馆里非常安静，大家都在"
        "认真看书，我也尽量把手机放在包里，不看消息。上午主要复习数学和英语，遇到不懂的题目就记在本子上，"
        "晚上回去再查资料或者请教同学。中午在食堂吃饭的时候，我会顺便散步二十分钟，让眼睛休息一下。下午一般"
        "做两套练习题，做完以后对照答案把错误的地方重新整理一遍。医生说过，长时间坐着对身体不好，所以每隔"
        "一个小时我都会站起来活动活动，喝几杯温水。晚上回到宿舍以后，我尽量早点洗澡睡觉，保证第二天有精神。"
        "虽然复习很辛苦，但是看到自己的进步，心里还是很有成就感。周末我也没有完全放松，上午会去操场跑几圈，"
        "出一身汗以后感觉整个人都清醒了。下午偶尔和朋友去咖啡馆坐坐，聊聊最近的学习计划，互相鼓励一下。老师"
        "曾经告诉我们，坚持比聪明更重要，只要每天进步一点点，时间久了就会看到明显的变化。我把这句话写在书桌"
        "前，每当想偷懒的时候就抬头看一眼。",
        {20: ("都", "dou"), 183: ("都", "dou")},
    ),
    (
        "p4",
        "travel",
        "上个月我和朋友计划了一次短途旅行，出发前我们在网上查了很多攻略，也提前订好了酒店和火车票。出发那天"
        "早上人特别多，我们比平时提早半个小时到了车站，幸好没有迟到。到了目的地以后，我们坐公交车去了市中心，"
        "先参观了一座历史悠久的博物馆，里面收藏着许多珍贵的文物。中午我们在街边一家小店吃了当地特色的面条，"
        "老板非常热情，还给我们推荐了几个值得去的景点。下午我们去逛了附近的商业街，买了一些纪念品和礼物准备"
        "带回家。傍晚的时候，我们站在桥上看了日落，风景美得让人舍不得离开。这次旅行虽然时间不长，但是安排得"
        "很充实，大家都说以后有机会还要再来一次。旅行结束以后，我把照片洗出来寄给了家里的老人，他们看到我们"
        "开心的样子也跟着笑了。整理行李的时候，我发现自己的背包里多了几样没来得及吃的小零食，还有一些门票和"
        "车票，我舍不得扔掉，就把它们夹进了笔记本里当作纪念。朋友说，下一次我们想去更远的地方看看，也许要"
        "提前半年开始存钱和做计划。",
        {76: ("的", "de"), 129: ("了", "le"), 143: ("还", "hai")},
    ),
    (
        "p5",
        "health",
        "最近这段时间气温变化很大，办公室里感冒的人明显多了起来。上周我也觉得喉咙有点疼，头也有点晕，"
        "下班以后就赶紧去社区医院看了看。医生量了体温，又仔细听了听肺部，说只是普通的感冒，让我多喝温水，"
        "按时吃药，注意休息。回到家以后，我按照医嘱吃了药，很早就上床睡觉了。第二天早上醒来，感觉身体轻松了"
        "不少，但还是请了半天假在家里休息。中午妈妈特意熬了一锅鸡汤送过来，还带了几个橙子和一袋梨。她说生病"
        "的时候不要硬撑，工作再忙也要把身体放在第一位。我听了觉得很有道理。平时总觉得年轻，熬夜加班也不当"
        "回事，可是真正病倒了才发现，健康才是最宝贵的东西。下午我打开电脑处理了几封邮件，又把没做完的表格"
        "整理完，然后就关掉手机躺下休息了。晚上出了一身汗，烧也退了，整个人舒服了很多。第二天回到公司，同事"
        "们都很关心我的身体，还有人给我推荐了几种锻炼的方法。我决定从这周开始，每天晚饭后出去快走半小时，"
        "周末再去公园跑跑步，争取把身体锻炼得更结实一些。",
        {112: ("觉", "jue")},
    ),
    (
        "p6",
        "city",
        "这几年城市里的变化真的很大。以前我们小区门口只有一家小卖部，买东西要走很远，现在楼下开了便利店、"
        "水果店和药店，生活方便了很多。每个路口都装上了新的红绿灯，人行道上还划出了专门的自行车道。晚上"
        "路灯亮起来以后，很多人在附近的广场上散步、跳舞或者锻炼身体。周末的时候，我常常骑着共享单车沿着"
        "河边一直往前骑，路边的绿化带里种满了我叫不出名字的花草。河边原来有一片废弃的工厂，去年被改造成了"
        "一个开放式的公园，里面有篮球场、儿童游乐区和一条长长的跑道。每天早上都有不少人在那里跑步，傍晚则"
        "有很多家长带着孩子来玩。公园旁边还建了一座图书馆，里面的书可以免费借阅，只需要用身份证办一张读者"
        "证就行。我觉得这些公共设施比多建几栋高楼更能让人感到幸福。当然，城市发展也带来了一些新的问题，比如"
        "停车位越来越紧张，高峰时段地铁里非常拥挤，快递和外卖产生的包装垃圾也越来越多。希望以后在规划的"
        "时候，能够多考虑普通居民的实际需要，让大家的生活既方便又舒适。",
        {47: ("和", "he"), 223: ("长", "chang")},
    ),
]


def is_han(ch):
    return "一" <= ch <= "鿿"


def build_rows(converter, verbose=False):
    rows = []
    for pid, tag, text, overrides in PASSAGES:
        han = "".join(ch for ch in text if is_han(ch))
        pinyin, syllables, notes = converter.convert(han, overrides)
        if verbose:
            print("== %s: %d Han chars, %d letters" % (pid, len(han), len(pinyin)))
            for note in notes:
                print("   " + note)
        clauses = []
        syllable_index = 0
        i = 0
        while i < len(text):
            if is_han(text[i]):
                j = i
                while j < len(text) and is_han(text[j]):
                    j += 1
                count = j - i
                clauses.append("".join(syllables[syllable_index:syllable_index + count]))
                syllable_index += count
                i = j
            else:
                i += 1
        if syllable_index != len(syllables) or "".join(clauses) != pinyin:
            raise SystemExit("clause pinyin mismatch for %s" % pid)
        rows.append((pid, text, pinyin, "|".join(clauses), str(len(han)), tag))
    return rows


def write_tsv(rows):
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("# Multi-hundred-character passage evaluation set (generated by Tools/make_passage_cases.py)\n")
        fh.write("# id\ttext_with_punctuation\tcontinuous_pinyin\tclause_pinyin_pipe_separated\than_count\ttag\n")
        for row in rows:
            fh.write("\t".join(row) + "\n")


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) != 6:
                raise SystemExit("bad row in %s: expected 6 columns" % path)
            rows.append(cols)
    return rows


def check(converter):
    rows = build_rows(converter)
    on_disk = load_rows(OUT) if os.path.isfile(OUT) else []
    if [list(row) for row in rows] != on_disk:
        raise SystemExit("Tests/passage_cases.tsv is out of date; rerun Tools/make_passage_cases.py")
    for pid, text, pinyin, clauses, han_count, tag in rows:
        if int(han_count) < 300:
            raise SystemExit("%s has only %s Han chars (need >= 300)" % (pid, han_count))
        if not re.fullmatch(r"[a-z']+", pinyin.replace("v", "u")):
            raise SystemExit("%s continuous pinyin has unexpected characters" % pid)
        if len(clauses.split("|")) != sum(1 for m in re.finditer(r"[\u4e00-\u9fff]+", text)):
            raise SystemExit("%s clause count mismatch" % pid)
    print("passage check OK: %d passages, Han chars=%s, pinyin letters=%s" % (
        len(rows),
        sum(int(r[4]) for r in rows),
        sum(len(r[2]) for r in rows),
    ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--review", action="store_true")
    args = ap.parse_args()
    converter = Converter()
    if args.check:
        check(converter)
        return
    rows = build_rows(converter, verbose=args.review)
    write_tsv(rows)
    print("wrote %s: %d passages, Han chars=%d, pinyin letters=%d" % (
        OUT, len(rows), sum(int(r[4]) for r in rows), sum(len(r[2]) for r in rows)))
    if args.review:
        for row in rows:
            print("%s: %s Han chars, %s letters" % (row[0], row[4], len(row[2])))


if __name__ == "__main__":
    main()
