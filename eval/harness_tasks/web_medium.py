"""Three original, offline Solo tasks for overnight_eval. 10–30 min is a target, not a measured time.

Run the stock checks, then use each task's review list on the saved frames and page.
Opening a page and passing structural checks alone never establishes visual quality.
"""
from eval.harness_tasks.overnight_v2 import _t

_COMMON = (
    "交付单文件 index.html，中文界面，所有样式和脚本内嵌，离线打开。"
    "在 960×540 和 390×844 都要完整可用，无横竖滚动条。"
    "以下括号中英文是对应元素的 id，请在 HTML 里直接写出。"
    "请实际检查页面和交互再交卷。"
)


def _page(name, prompt, ids, clicks, review, *, animated=True, extra=()):
    checks = [{"type": "web", "path": "index.html", "animated": animated, "required_ids": ids},
              {"type": "file_has", "path": "index.html",
               "regex_all": [r"[\u4e00-\u9fff]", r"(?i)<(?:svg|canvas)\b"],
               "regex_none": [r"(?i)<(?:script|link|img)\b[^>]*\b(?:src|href)\s*=\s*['\"]?https?://"]},
              *extra]
    for width, height in ((960, 540), (390, 844)):
        checks.append({"type": "storyboard", "path": "index.html", "width": width, "height": height,
                       "times": [0.4, 1.1, 2.1, 3.2, 4.4, 5.5], "no_scrollbars": True, "clicks": clicks})
    task = _t(name, _COMMON + prompt, checks, tags=["web", "medium"], deadline=1800.0)
    return dict(task, effort="xhigh", review=review)


NORTH = [12, 18, 15, 21, 24, 18, 25]
SOUTH = [8, 11, 14, 13, 17, 19, 16]


def _summary():
    totals = [n + s for n, s in zip(NORTH, SOUTH)]
    return {"north": sum(NORTH), "south": sum(SOUTH), "total": sum(totals),
            "peak_day": totals.index(max(totals)) + 1, "peak": max(totals)}


TASKS = [
    _page("medium_dog", "做一幅用 Canvas 或 SVG 绘制的草地追球动画。开场就跑，红皮球抛起、落地衰减弹跳，"
          "小狗追上后叼回起点再抛出，循环，一轮 6 到 10 秒。画清四条交替迈步的腿、随跑动弹起的耳朵、"
          "摇摆的尾巴和落地影子。显示阶段文字（phase）和接球次数（catches）。"
          "暂停/继续（btn-toggle）要冻结整幅动画，速度滑块（speed）从 0.5 到 2 倍，"
          "再抛一次（throw）从起点抛球但保留计数，重置（reset）恢复初始速度、位置和计数。",
          ["phase", "catches", "btn-toggle", "speed", "throw", "reset"],
          [(1300, "btn-toggle"), (2400, "btn-toggle"), (3600, "throw"), (4700, "reset")],
          ["腿与身体相连，耳尾有独立动作，球落地后反弹高度递减。",
           "连续看两轮，衔球时嘴和球重合，次数每轮只加一，暂停时位置和计数都不变。",
           "实拖滑块比较快慢，再抛保留计数，重置归零并回到一倍速。"],
          extra=[{"type": "file_has", "path": "index.html",
                  "regex_all": [r"""(?i)<input\b(?=[^>]*\bid=['"]speed['"])[^>]*\btype=['"]range['"]"""]}]),
    _page("medium_game", "用 Canvas 或 SVG 制作原创 2D 游戏《接住星光》。玩家左右移动纸船接金星，避开雨滴。"
          "打开即开始，第一颗星落向初始船位，前 6 秒不落雨。支持左右方向键和按住屏幕左（left）、右（right）移船，"
          "船不能越界。每接一星加 10 分，碰雨扣一颗心，初始三颗心，每个物体只结算一次。"
          "每 50 分升一级并加快掉落，零心或倒计时 60 秒结束，显示结算。"
          "显示分数（score）、生命（lives）、等级（level）和秒数（timer）。"
          "暂停/继续（btn-toggle）停住游戏及计时，重开（reset）清空旧物体、恢复初始状态。",
          ["left", "right", "score", "lives", "level", "timer", "btn-toggle", "reset"],
          [(1400, "btn-toggle"), (2600, "btn-toggle"), (4700, "reset")],
          ["星、雨、船清晰可辨，左右移动用键盘和触屏都能到达两侧且不越界。",
           "接星一次加 10，撞雨一次扣一心，50 分升一级，暂停时倒计时和物体都停止。",
           "耗尽生命和超时分别能结算，重开恢复三心、零分、一级和 60 秒。"]),
    _page("medium_dashboard", f"用 Canvas 或 SVG 做一页两家门店的周销量看板。按周一至周日，北店 {NORTH}，"
          f"南店 {SOUTH}，单位为杯。默认合计两店，提供全部（all）、北店（north）、南店（south）按钮。"
          "显示周总量（total）、日均保留一位小数（average）、最高日和销量（peak）。"
          "折线图（trend）画出所选范围每日销量；柱图（bars）显示对应七天的门店构成。"
          "点折线图某天展示当天明细（detail），切换门店要同步更新数字、图表和明细。"
          "再交一份 summary.json，只有数字字段 north、south、total、peak_day、peak，"
          "分别为北店、南店、两店周总量、两店合计最高日编号（周一为 1）和该日总量。",
          ["all", "north", "south", "total", "average", "peak", "trend", "bars", "detail"],
          [(1400, "north"), (2700, "south"), (4700, "all")],
          ["两店合计 231、33.0、周五 41；北店 133、19.0、周日 25；南店 98、14.0、周六 19。",
           "切换门店时两张图与数字同时更新，点周二分别得到 29、18、11，图例和标注清楚。",
           "手机和桌面均能点到七天数据，明细不遮挡筛选按钮。"],
          animated=False, extra=[{"type": "json_equals", "path": "summary.json", "value": _summary()}]),
]
