#!/usr/bin/env python3
"""Build and validate the independent generalization evaluation sets (Tests/independent_*.tsv).

These sets were written separately from the tuned dev/regression sets and from Tests/sealed/.
They cover ten new everyday topics (farming, legal, insurance, sports, music, museum, outdoor,
cybersecurity, livestream commerce, gardening) and 30 fresh long sentences (20-40 Han chars).

Discipline: only aggregate metrics should be used for progress tracking; do not tune individual
rules or dictionary entries against these sentences. Run Tools/eval_sentences.py without
--show-failures to keep them as an independent estimate of generalization.

Pinyin conversion reuses the shared Converter (phrase table + character readings); overrides
fix polyphonic characters where needed. Usage:
    python3 Tools/make_independent_cases.py            # write the TSVs
    python3 Tools/make_independent_cases.py --check    # validate existing TSVs
    python3 Tools/make_independent_cases.py --review   # print conversion notes
"""
import argparse
import glob
import os
import sys

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from make_blind_cases import Converter, is_cjk  # noqa: E402

ROOT = os.path.dirname(TOOLS_DIR)
SHORT_PATH = os.path.join(ROOT, "Tests", "independent_short_cases.tsv")
LONG_PATH = os.path.join(ROOT, "Tests", "independent_long_cases.tsv")

SHORT = [
    ("farming", "今年地里的玉米长得特别好"),
    ("farming", "爷爷每天早上都去菜园浇水"),
    ("farming", "村口新修了一条水泥路"),
    ("farming", "拖拉机停在场院中间"),
    ("farming", "这批西瓜再过几天就能摘了"),
    ("farming", "今年的雨水比往年多不少"),
    ("farming", "合作社帮农民把水果卖到城里"),
    ("farming", "田里的麦子已经收割完了"),
    ("farming", "养鸡场每天都要清理两次"),
    ("farming", "收购商今天下午会来村里看货"),
    ("legal", "签合同之前一定要仔细看条款"),
    ("legal", "律师建议我们保留所有证据"),
    ("legal", "这份协议下周一正式生效"),
    ("legal", "法院驳回了对方的上诉请求"),
    ("legal", "双方最终同意庭外和解"),
    ("legal", "合同里没有写清楚违约责任"),
    ("legal", "证人明天上午到法庭作证"),
    ("legal", "他请了一位律师帮忙处理纠纷"),
    ("legal", "调解会上大家都做出了让步"),
    ("legal", "判决书已经送达双方当事人"),
    ("insurance", "我今年续保了车险和医疗险"),
    ("insurance", "理赔材料要准备齐全再提交"),
    ("insurance", "保险公司三天后就打款了"),
    ("insurance", "这份保单的保障范围很有限"),
    ("insurance", "出险以后要第一时间报案"),
    ("insurance", "保费每年都会根据记录调整"),
    ("insurance", "业务员详细解释了免责条款"),
    ("insurance", "住院费用可以通过医保报销"),
    ("insurance", "我的电子保单存在手机里"),
    ("insurance", "续约前记得比较不同公司的报价"),
    ("sports", "昨晚的足球比赛踢得非常精彩"),
    ("sports", "主队在上半场先进了一球"),
    ("sports", "裁判判给客队一个点球"),
    ("sports", "观众席上坐满了加油的球迷"),
    ("sports", "守门员扑出了对方的射门"),
    ("sports", "第四节比赛双方比分咬得很紧"),
    ("sports", "教练叫了暂停重新布置战术"),
    ("sports", "这支球队已经连续赢了五场"),
    ("sports", "加时赛最后时刻绝杀了对手"),
    ("sports", "队员们的表现赢得了全场掌声"),
    ("music", "她从五岁开始学习弹钢琴"),
    ("music", "这首曲子听起来忧伤又温柔"),
    ("music", "吉他琴弦断了需要换新的"),
    ("music", "合唱团的演出定在周五晚上"),
    ("music", "他每天坚持练两个小时的琴"),
    ("music", "这首歌的歌词写得很感人"),
    ("music", "交响乐团的票早就卖光了"),
    ("music", "妹妹正在房间里练习吹长笛"),
    ("music", "鼓手的节奏感真的特别好"),
    ("music", "音乐会结束后观众久久不愿离场"),
    ("museum", "博物馆的青铜器展厅刚开放"),
    ("museum", "这幅油画的色彩非常鲜艳"),
    ("museum", "讲解员耐心地介绍每件展品"),
    ("museum", "周末带孩子去美术馆看展览"),
    ("museum", "雕塑表面留下了岁月的痕迹"),
    ("museum", "古代的瓷器保存得相当完好"),
    ("museum", "展厅里禁止触摸和拍照"),
    ("museum", "这幅山水画是画家晚年创作的"),
    ("museum", "文物修复需要非常细致的手艺"),
    ("museum", "展览门票可以在网上提前预约"),
    ("outdoor", "周末我们准备去山里露营"),
    ("outdoor", "帐篷搭在湖边的一片草地上"),
    ("outdoor", "清晨的雾还没有完全散去"),
    ("outdoor", "他坐在岸边安静地等着鱼上钩"),
    ("outdoor", "山上的路有些陡要小心脚下"),
    ("outdoor", "我们带了两瓶水和一些干粮"),
    ("outdoor", "傍晚的篝火把大家的脸照得通红"),
    ("outdoor", "夜里能看到满天的星星"),
    ("outdoor", "背包里还装着一件厚外套"),
    ("outdoor", "下山的时候突然下起了小雨"),
    ("security", "请定期修改重要账号的密码"),
    ("security", "陌生链接千万不要随便点击"),
    ("security", "手机验证码绝对不能告诉别人"),
    ("security", "系统提示需要安装安全补丁"),
    ("security", "这个网站正在使用加密连接"),
    ("security", "备份数据可以有效防止勒索病毒"),
    ("security", "公共无线网络尽量不要转账"),
    ("security", "异常登录提醒让我立刻警觉"),
    ("security", "两步验证能够提高账号的安全性"),
    ("security", "密码管理器帮我记住复杂密码"),
    ("livestream", "主播正在介绍一款新面霜"),
    ("livestream", "直播间的优惠券几秒钟就抢光了"),
    ("livestream", "她每天晚上八点准时开播"),
    ("livestream", "下单以后可以在订单里查看物流"),
    ("livestream", "这款产品的主图拍得很有吸引力"),
    ("livestream", "粉丝们在评论区不停地提问"),
    ("livestream", "带货主播需要熟悉每件商品"),
    ("livestream", "售后问题可以直接联系店铺客服"),
    ("livestream", "今天的直播间观看人数破了十万"),
    ("livestream", "退款申请提交后很快就处理了"),
    ("gardening", "阳台上的月季最近开了很多花"),
    ("gardening", "这盆绿萝的叶子有点发黄了"),
    ("gardening", "给花浇水要见干见湿"),
    ("gardening", "春天适合给植物换个大一点的花盆"),
    ("gardening", "我在网上买了几包蔬菜种子"),
    ("gardening", "多肉植物放在窗台上长得很好"),
    ("gardening", "剪掉枯枝以后植株长得更精神了"),
    ("gardening", "窗台的薄荷散发出一股清香"),
    ("gardening", "肥料用多了反而会烧伤根系"),
    ("gardening", "邻居送了我一株小小的仙人掌"),
]

LONG = [
    ("weather", "明天天气预报说有中到大雨出门记得带伞并注意路上安全"),
    ("work", "这次项目能够按时完成多亏了团队成员之间的密切配合和互相支持"),
    ("travel", "我打算下个月请几天年假带着父母去南方看看海边的风景"),
    ("health", "医生说我的血压有点偏高建议少吃盐多运动并且按时回来复查"),
    ("community", "昨天晚上小区突然停电物业很快派人检查并恢复了正常供电"),
    ("work", "刚入职的新同事对业务流程还不太熟悉需要有人耐心地带一带"),
    ("food", "这家餐厅虽然藏在巷子深处但是每到周末依然有很多人排队等位"),
    ("study", "为了准备这次演讲她连续几天熬夜修改稿子并反复练习语气和动作"),
    ("nature", "春天来了公园里的柳树抽出新芽湖面上的冰也慢慢融化了"),
    ("tech", "我在网上下单的电脑昨天下午送到但是开机后发现屏幕有坏点"),
    ("family", "周末去看望爷爷奶奶他们准备了一大桌菜还不停往我碗里夹"),
    ("tech", "这款新手机拍照效果确实不错电池续航也比上一代提升明显"),
    ("study", "他每天早上坚持跑步半小时晚上还会抽空读一会儿专业书籍"),
    ("work", "会议原本定在十点开始临时改到了下午两点请大家互相转告"),
    ("travel", "由于高速公路发生交通事故我们被困在路上将近两个小时才到"),
    ("family", "妹妹收到大学录取通知书那天全家人激动得差点掉下眼泪"),
    ("finance", "理财经理提醒我不要把全部积蓄都投进风险较高的产品里"),
    ("community", "社区新开的老年食堂饭菜便宜又卫生受到附近居民的欢迎"),
    ("travel", "这次旅行我们提前订好了民宿和门票所以整个过程特别顺利"),
    ("study", "我觉得学习一门外语最重要的是坚持每天听和说而不是死记硬背"),
    ("health", "医院新推出的线上挂号系统让患者不用一大早就去窗口排队"),
    ("family", "他把这些年收藏的旧照片整理成册送给了家里的每一位亲人"),
    ("nature", "傍晚的时候雨终于停了天边露出一道漂亮的彩虹大家都跑出来拍照"),
    ("nature", "为了保护环境我们应该减少使用一次性塑料制品并做好垃圾分类"),
    ("service", "这家公司的客服态度很好解决问题的速度也比我想象中快很多"),
    ("study", "期末考试前老师把重点内容又讲了一遍并提醒我们注意审题"),
    ("shopping", "我在二手平台上卖掉了闲置的书桌买家当天下午就上门取走了"),
    ("sports", "虽然这次比赛没有拿到名次但是队员们都表示收获了很多经验"),
    ("family", "爷爷习惯早起泡一壶茶坐在院子里听一会儿广播再看看报纸"),
    ("city", "夜色渐渐深了街上的店铺陆续关门只有几家便利店还亮着灯"),
]

# (index in Han-only sentence, expected char, pinyin) — filled after --review.
SHORT_OVERRIDES = {
    25: {4: ("都", "dou")},   # 每年都会
    52: {5: ("地", "de")},    # 耐心地介绍
    63: {7: ("地", "de")},    # 安静地等着
    85: {9: ("地", "de")},    # 不停地提问
}
LONG_OVERRIDES = {
    5: {23: ("地", "de")},    # 耐心地带一带
}


def build(converter, items, overrides, min_len, max_len, label, verbose=False):
    rows = []
    for i, (tag, sentence) in enumerate(items):
        if not all(is_cjk(ch) for ch in sentence):
            raise SystemExit("%s row %d has non-CJK chars: %r" % (label, i + 1, sentence))
        if not min_len <= len(sentence) <= max_len:
            raise SystemExit("%s row %d length %d not in %d..%d: %r" % (
                label, i + 1, len(sentence), min_len, max_len, sentence))
        pinyin, syllables, notes = converter.convert(sentence, overrides.get(i))
        if verbose:
            print("%s %02d [%s] %s -> %s" % (label, i + 1, tag, sentence, pinyin))
            if notes:
                print("    notes: " + "; ".join(notes))
        rows.append((pinyin, sentence, tag))
    return rows


def all_existing_cases():
    seen = {}
    for path in glob.glob(os.path.join(ROOT, "Tests", "**", "*.tsv"), recursive=True):
        if path in (SHORT_PATH, LONG_PATH):
            continue
        with open(path, encoding="utf-8") as fh:
            for raw in fh:
                line = raw.rstrip("\r\n")
                if not line or line.startswith("#"):
                    continue
                cols = line.split("\t")
                if len(cols) >= 2:
                    seen[cols[1]] = os.path.relpath(path, ROOT)
    return seen


def validate(short_rows, long_rows):
    existing = all_existing_cases()
    seen = {}
    problems = []
    for label, rows, lo, hi in (("short", short_rows, 8, 18), ("long", long_rows, 20, 40)):
        for pinyin, sentence, tag in rows:
            n = len(sentence)
            if not lo <= n <= hi:
                problems.append("%s length %d: %r" % (label, n, sentence))
            if not pinyin or not all("a" <= ch <= "z" or ch == "v" for ch in pinyin):
                problems.append("%s bad pinyin %r" % (label, pinyin))
            if sentence in existing:
                problems.append("collides with %s: %r" % (existing[sentence], sentence))
            if sentence in seen:
                problems.append("duplicate %r (%s / %s)" % (sentence, seen[sentence], label))
            seen[sentence] = label
    if problems:
        raise SystemExit("\n".join(problems))


def write_tsv(path, header, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for line in header:
            fh.write("# " + line + "\n")
        for pinyin, sentence, tag in rows:
            fh.write("%s\t%s\t\t%s\n" % (pinyin, sentence, tag))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--review", action="store_true")
    args = ap.parse_args()
    converter = Converter()
    short_rows = build(converter, SHORT, SHORT_OVERRIDES, 8, 18, "short", args.review)
    long_rows = build(converter, LONG, LONG_OVERRIDES, 20, 40, "long", args.review)
    validate(short_rows, long_rows)
    if args.check:
        for path, rows in ((SHORT_PATH, short_rows), (LONG_PATH, long_rows)):
            if not os.path.isfile(path):
                raise SystemExit("missing %s" % path)
            on_disk = []
            with open(path, encoding="utf-8") as fh:
                for raw in fh:
                    line = raw.rstrip("\r\n")
                    if not line or line.startswith("#"):
                        continue
                    cols = line.split("\t")
                    on_disk.append((cols[0], cols[1], cols[3] if len(cols) > 3 else ""))
            if on_disk != rows:
                raise SystemExit("%s is out of date; rerun Tools/make_independent_cases.py" % path)
        print("independent cases check OK: short=%d long=%d" % (len(short_rows), len(long_rows)))
        return
    write_tsv(SHORT_PATH, [
        "Independent short evaluation set: pinyin<TAB>expected_sentence<TAB><empty><TAB>tag.",
        "100 sentences across 10 new topics; aggregate-only progress tracking, do not tune on these.",
        "Generated by Tools/make_independent_cases.py.",
    ], short_rows)
    write_tsv(LONG_PATH, [
        "Independent long evaluation set: pinyin<TAB>expected_sentence<TAB><empty><TAB>tag.",
        "30 sentences of 20-40 Han chars; aggregate-only progress tracking, do not tune on these.",
        "Generated by Tools/make_independent_cases.py.",
    ], long_rows)
    print("wrote independent sets: short=%d long=%d" % (len(short_rows), len(long_rows)))


if __name__ == "__main__":
    main()
