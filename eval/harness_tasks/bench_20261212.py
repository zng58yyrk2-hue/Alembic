"""12-12 follow-up benchmark: the octopus Three.js page (measures the finish window after a web pass) and two
reruns of v2_s09_log_forensics (it failed once in the regression run; check whether that is model variance)."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("overnight_v2", Path(__file__).with_name("overnight_v2.py"))
_v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v2)
_by_id = {t["id"]: t for t in _v2.TASKS}

OCTOPUS = ("生成基于 Three.js 的「章鱼骑自行车」3D 交互网页应用。它包含带有程序化动态触手与吸盘的 Q 弹章鱼、"
           "复古薄荷绿海滨巡航自行车、无限滚动的木栈道与蔚蓝海景，以及支持晴天/落日/夜骑切换和音效互动的极简毛玻璃中文界面。")

TASKS = [
    dict(_by_id["v2_s09_log_forensics"], id="v2_s09_log_forensics_r1"),
    dict(_by_id["v2_s09_log_forensics"], id="v2_s09_log_forensics_r2"),
    dict(_v2._t("octopus_web", OCTOPUS,
                [{"type": "web", "path": "index.html", "animated": True}],
                tags=["web", "3d"], deadline=7200.0), effort="xhigh"),
]
