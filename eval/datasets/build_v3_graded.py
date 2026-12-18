"""Create and grade the two development papers before publishing their hashes."""
import hashlib
import itertools
import json
import math
import sys
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[1]))
from eval.harness.graders import grade_response


def block(code, language="python"):
    return f"```{language}\n{code.strip()}\n```"


def final_json(value):
    return "FINAL_JSON: " + json.dumps(value, ensure_ascii=False)


class Paper:
    def __init__(self, split):
        self.split = split
        self.rows = []
        self.solutions = {}

    def add(self, tier, family, lang, category, verifier, prompt, positive, negative, **key):
        pid = f"v3_{self.split}_{family}"
        self.rows.append(dict(id=pid,tier=tier,family=family,language=lang,category=category,
                              verifier=verifier,prompt=prompt,**key))
        self.solutions[pid] = positive,negative

    def exact(self,tier,family,lang,prompt,truth,computed):
        if isinstance(truth,dict):
            verifier="exact_json"
            spec="末行输出 FINAL_JSON: 对象。" if lang=="zh" else "End with FINAL_JSON: and the object."
            good,bad=final_json(computed),final_json({**computed,next(iter(computed)):-99999})
        else:
            verifier="exact_fraction" if isinstance(truth,Fraction) else "exact_int"
            spec="末行输出 FINAL_ANSWER: 精确值。" if lang=="zh" else "End with FINAL_ANSWER: and the exact value."
            good,bad=f"FINAL_ANSWER: {computed}",f"FINAL_ANSWER: {computed+1}"
            truth=str(truth) if isinstance(truth,Fraction) else truth
        self.add(tier,family,lang,"math_logic",verifier,prompt+"\n"+spec,good,bad,ground_truth=truth)

    def code(self,tier,family,lang,prompt,reference,checks,mutant):
        spec="用一个 Python 代码块提交完整函数。" if lang=="zh" else "Submit the complete function in one Python block."
        self.add(tier,family,lang,"coding","python_unittest",prompt+"\n"+spec,block(reference),block(mutant),test_code=checks)

    def clean(self,tier,family,lang,prompt):
        good={"has_bugs":False,"bugs":[],"bug_count":0}
        spec=("审计给定规格下的正确性。末行 FINAL_JSON: 含 has_bugs、bugs、bug_count。"
              if lang=="zh" else "Audit correctness under the stated domain. End with FINAL_JSON: containing has_bugs, bugs, bug_count.")
        self.add(tier,family,lang,"audit","audit_clean_decoy",prompt+"\n"+spec,final_json(good),
                 final_json({"has_bugs":True,"bugs":["boundary error"],"bug_count":1}),ground_truth=good)


def small(p):
    search="""def lower(xs, k):
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] < k: lo = mid + 1
        else: hi = mid
    return lo"""
    p.clean("T1","insertion_rank","en","For a finite sorted list of integers, return the first insertion "
            "position for k before equal items, including in an empty list. Audit the function.\n"+block(search))
    p.clean("T1","domino_parity","zh","审计以下证明的推论和前提：偶数边长的正方形棋盘去掉两个相对角格后不能用 "
            "1×2 骨牌完全铺满。按相邻异色染色，两个相对角同色，删去后两色格数不同。每张骨牌恰盖一黑一白，故不能铺满。")
    p.exact("T1","calendar_residue","en","A reading occurs at integer hours 5, 12, 19, ... . "
            "How many readings fall in the half-open interval [12, 75)?",9,len(range(12,75,7)))
    p.exact("T1","urn_conditional","zh","袋内有 3 红 2 蓝，无放回抽两球。已知至少一红，恰一红的条件概率是多少？",
            Fraction(2,3),Fraction(3*2,math.comb(5,2)-1))
    p.code("T1","adjacent_runs","en","Implement Python function runs(s) returning a list of (character, count) "
           "for maximal adjacent runs in Unicode string s, including empty input.",
           "from itertools import groupby\ndef runs(s): return [(c,len(list(g))) for c,g in groupby(s)]",
           "def run_tests():\n    assert runs('')==[]\n    assert runs('猫猫a猫')==[('猫',2),('a',1),('猫',1)]",
           "def runs(s): return [(c,s.count(c)) for c in dict.fromkeys(s)]")
    p.exact("T1","polygon_interior","zh","顶点为 (0,0)、(6,0)、(0,4) 的三角形内部有几个整格点（不含边）？",
            7,sum(2*x+3*y<12 for x in range(1,6) for y in range(1,4)))
    p.exact("T2","gear_alignment","en","Three independently indexed dials coincide at times congruent to "
            "2 mod 7, 3 mod 9 and 4 mod 11. Find the first nonnegative integer time.",
            (2*99*pow(99,-1,7)+3*77*pow(77,-1,9)+4*63*pow(63,-1,11))%693,
            next(n for n in range(693) if (n%7,n%9,n%11)==(2,3,4)))
    quotas=[Fraction(37*w,12) for w in (5,4,3)]
    seats=[int(v) for v in quotas]
    for i in sorted(range(3),key=lambda i: seats[i]-quotas[i])[:37-sum(seats)]: seats[i]+=1
    p.exact("T2","quota_rounding","zh","按最大余数法将 37 席按权重甲乙丙 5:4:3 分配。先取配额下整，余席按余数从大到小，"
            "同余数按甲乙丙顺序。返回键 A,B,C 的对象。",{"A":16,"B":12,"C":9},dict(zip("ABC",seats)))
    p.code("T2","interval_complement","en","Implement Python gaps(n, ranges). Return sorted maximal half-open "
           "integer intervals missing from [0,n), as tuples. Clip input half-open pairs to [0,n), ignore empty "
           "or reversed pairs. Inputs may overlap and be unsorted. n is nonnegative.",
           """def gaps(n, ranges):
    out = []
    end = 0
    for a,b in sorted(ranges):
        a,b = max(0,a),min(n,b)
        if b<=a: continue
        if end<a: out.append((end,a))
        end=max(end,b)
    if end<n: out.append((end,n))
    return out""",
           """def run_tests():
    from itertools import product, groupby
    for n,a,b,c,d in product(range(5),range(-1,5),range(-1,5),range(-1,5),range(-1,5)):
        missing=[x for x in range(n) if not(a<=x<b or c<=x<d)]
        expected=[]
        for _,g in groupby(enumerate(missing),lambda t:t[1]-t[0]):
            vals=[v for _,v in g]
            expected.append((vals[0],vals[-1]+1))
        assert gaps(n,[(c,d),(a,b)])==expected""","def gaps(n,ranges): return [(0,n)]")
    p.exact("T2","absorbing_walk","en","From state 1 or 2 a walker steps right with probability 2/3 and left "
            "with probability 1/3. States 0 and 3 absorb. Starting at 1, find the probability of absorption at 3.",
            Fraction(4,7),(1-Fraction(1,2))/(1-Fraction(1,2)**3))
    buggy="def bins(n, capacity):\n    return n // capacity + 1"
    fixed="def bins(n, capacity):\n    return (n + capacity - 1) // capacity"
    p.add("T2","carton_ceiling","zh","audit","audit_code_repro",
          "功能正确性审计。n 是非负整件数，capacity 为正整数，bins 应返回装完全部物品所需最少箱数。"
          "提交调用原函数的 def verify_bug():，用 assert 检查正确期望，并以 FINAL_JSON: 给出 has_bugs。\n"+block(buggy),
          block("def verify_bug():\n    assert bins(12, 6) == 2")+"\n"+final_json({"has_bugs":True}),
          block("def verify_bug():\n    assert bins(7, 6) == 2")+"\n"+final_json({"has_bugs":True}),
          ground_truth={"buggy_code":buggy,"fixed_code":fixed})
    svg_question(p,False)


def svg_question(p, advanced):
    ids=(["phase","trail","cursor","btn-reset","speed-slider"] if advanced else ["ruler","bead"])+["btn-toggle"]
    prompt=('Build an offline HTML/SVG phase portrait of (sin t, sin 2t). Use viewBox="0 0 320 240", id="phase" '
            'for the SVG, id="cursor" for the moving sample and id="trail" for the last 48 samples. '
            'Map the origin to (160,120), amplitudes to 120 and 80 px, y increasing upward. Range input id="speed-slider" '
            'controls speed; id="btn-reset" restores phase zero and restarts the trail. Preserve the trail when paused. '
            'Use requestAnimationFrame and id="btn-toggle" to pause/resume without a time jump. No external resources.'
            if advanced else '制作离线单文件 HTML/SVG 循环标尺：viewBox="0 0 320 240"，SVG id="ruler"，'
            '圆珠 id="bead" 在 x=20 至 300 的区间内等速向右循环，y=120。使用 requestAnimationFrame，'
            '按钮 id="btn-toggle" 暂停/继续，恢复时不补算暂停时间。禁止外部资源。')
    controls='<button id="btn-reset">Reset</button><input id="speed-slider" type="range" min=".25" max="4" step=".25" value="1">' if advanced else ''
    cursor=ids[2] if advanced else ids[1]
    trail='<path id="trail" stroke="navy" fill="none"/>' if advanced else '<path d="M20 120H300" stroke="navy"/>'
    motion=("const x=160+120*Math.sin(t),y=120-80*Math.sin(2*t);points.push([x,y]);if(points.length>48) points.shift();"
            "el('trail').setAttribute('d',points.map(([a,b],i)=>(i?'L':'M')+a+' '+b).join(' '));"
            if advanced else "const x=20+(t*80)%280,y=120;")
    controls_js=("el('btn-reset').onclick=()=>{points=[];t=0;last=null;draw();};"
                 "el('speed-slider').oninput=()=>speed=Number(el('speed-slider').value);" if advanced else '')
    html=f"""<!doctype html><html><body><button id="btn-toggle">Pause/resume</button>{controls}
<svg id="{ids[0]}" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 240">{trail}<circle id="{cursor}" r="5"/></svg>
<script>const el=id=>document.getElementById(id);let t=0,last=null,on=true,points=[],speed=1;
function draw(){{{motion}el('{cursor}').setAttribute('cx',x);el('{cursor}').setAttribute('cy',y);}}
el('btn-toggle').onclick=()=>{{on=!on;last=null;}};{controls_js}
function tick(now){{if(on){{if(last!==null)t+=speed*(now-last)/1000;draw();last=now;}}requestAnimationFrame(tick);}}
requestAnimationFrame(tick);</script></body></html>"""
    p.add("T4" if advanced else "T2","phase_portrait" if advanced else "ruler_motion","en" if advanced else "zh",
          "html_svg","html_svg_validator",prompt,block(html,"html"),block(html.replace("on=!on","on=on"),"html"),
          ground_truth=dict(required_ids=ids,required_substrings=['viewBox="0 0 320 240"',"requestAnimationFrame"],
                            forbidden_substrings=["https://","http://"]))


def fib_pair(n,m):
    if n==0: return 0,1
    a,b=fib_pair(n//2,m)
    c,d=a*(2*b-a)%m,(a*a+b*b)%m
    return (d,(c+d)%m) if n%2 else (c,d)


def tilings(n,m):
    def mul(a,b):
        return tuple(sum(a[2*i+k]*b[2*k+j] for k in range(2))%m for i,j in itertools.product(range(2),repeat=2))
    power=(1,1,1,0)
    result=(1,0,0,1)
    while n:
        if n%2: result=mul(result,power)
        power=mul(power,power)
        n//=2
    return result[0]


def coupled(p):
    n,m=10**17+37,1000000007
    p.exact("T3","tiling_transfer","en",f"A one-cell-wide strip of length {n} is tiled with unlabelled "
            f"monomers and dominoes. Count distinct tilings modulo {m}. Derive an exact recurrence from the "
            "last tile, state its initial values and use exponentiation. A fitted sample sequence is insufficient.",
            fib_pair(n+1,m)[0],tilings(n,m))
    ref="""def allocate(events):
    items={}
    output=[]
    for now,batch in events:
        items={k:v for k,v in items.items() if v[1]>now}
        working=items.copy()
        for tag,key,priority,expiry in batch:
            if tag=='add' and key not in working and expiry>now:
                working[key]=(priority,expiry)
            elif tag=='del' and key in working:
                del working[key]
            else:
                break
        else:
            items=working
        output.append(min(items,key=lambda k:(-items[k][0],k)) if items else None)
    return output"""
    p.code("T3","lease_priority","en","Implement Python allocate(events). Each (now,batch) has nondecreasing "
           "integer now. First permanently purge entries expiring at or before now. Then apply the ordered "
           "batch atomically. An ('add',key,priority,expiry) requires a fresh string key and expiry>now; "
           "('del',key,0,0) requires an existing key. Any invalid operation discards the entire batch, "
           "without undoing the purge. After each batch report the live key of greatest integer priority "
           "(lexicographically least key on ties), or None. Return all reports in order.",ref,
           """def run_tests():
    add=lambda k,p,e: ('add',k,p,e)
    rem=lambda k: ('del',k,0,0)
    assert allocate([])==[]
    for expiry in (2,3,4):
        for priority in (-1,0,1):
            rows=[(0,[add('b',0,expiry),add('a',priority,8)]),(1,[rem('a'),rem('x')]),
                  (expiry,[add('z',9,expiry+2),rem('b')]),(expiry,[add('b',0,9)]),(9,[])]
            winner='b' if priority<0 else 'a'
            assert allocate(rows)==[winner,winner,'a',winner,None]
    assert allocate([(1,[add('k',1,1)]),(2,[add('k',-1,3)]),(3,[])])==[None,'k',None]""",
           ref.replace("working=items.copy()","working=items"))
    choices=range(1,10)
    perms=list(itertools.permutations(choices,4))
    valid=[t for t in perms if sum(t)==20 and t[0]<t[2] and abs(t[1]-t[3])>2 and (t[0]*10+t[1])%3==0]
    count=0
    for a,b,c in itertools.permutations(choices,3):
        d=20-a-b-c
        count+=int(d in choices and d not in (a,b,c) and a<c and abs(b-d)>=3 and (a+b)%3==0)
    p.exact("T3","display_wiring","zh","四位显示器从 1 到 9 选互不相同的 a,b,c,d，次序不同算不同接线。"
            "总和为 20，a<c，b 与 d 的差的绝对值至少为 3，十进制两位数 ab 能被 3 整除。求接线数。",len(valid),count)
    # Independent forward propagation and explicit trajectory enumeration.
    probabilities={2:Fraction(1)}
    for day in range(1,7):
        nxt=Counter()
        for state,w in probabilities.items():
            for step in (-1,1):
                target=state if state in (0,5) else min(5,max(0,state+step))
                if day==3 and target==1: target=2
                nxt[target]+=w/2
        probabilities=nxt
    hits=0
    for moves in itertools.product((-1,1), repeat=6):
        level=2
        for i,move in enumerate(moves):
            if 0<level<5: level+=move
            if i==2 and level==1: level+=1
        hits+=level==5
    p.exact("T3","reservoir_gate","en","A tank starts at 2. For six ticks draw independent equally likely "
            "+1 or -1 changes. Levels 0 and 5 are absorbing. Immediately after tick 3 only, top up a tank "
            "at level 1 to level 2. Find the probability the tank ends at 5.",probabilities[5],Fraction(hits,64))
    code="""def invoice(qty, cents, rebate):
    gross=qty*cents
    discounted=gross-rebate
    return discounted + (gross*7)//100"""
    p.add("T3","receipt_review","zh","audit","audit_checklist","功能审计下列整数账单。qty、cents、rebate 均非负；"
          "折后净额下限是零，税等于净额乘 7% 向下取整。有人质疑税基、折扣下限和整数除法。逐条裁定。"
          "末行 FINAL_JSON: 对象包含 has_bugs、bugs，bugs 为真实缺陷标签数组，允许标签为 tax_base、clamp、rounding。\n"+block(code),
          final_json({"has_bugs":True,"bugs":["tax_base","clamp"]}), final_json({"has_bugs":True,"bugs":["tax_base","clamp","rounding"]}),
          ground_truth={"required_defects":[{"id":s,"keywords":[s]} for s in ("tax_base","clamp")],
                        "min_recall_for_pass":2,"exact_bug_labels":["clamp","tax_base"]})
    # Count by subset enumeration versus left-to-right resource DP.
    weights=(3,1,4,2,3,2,5,1,4,2,3,1)
    feasible=sum(sum(weights[i] for i in c)==11 and all(y>x+1 for x,y in zip(c,c[1:]))
                 and len(set(i%3 for i in c))==3 for c in itertools.combinations(range(12),4))
    ways=Counter({(0,0,False,0):1})
    for i,w in enumerate(weights):
        nextways=Counter()
        for (cnt,total,prev,mask),v in ways.items():
            nextways[cnt,total,False,mask]+=v
            if not prev: nextways[cnt+1,total+w,True,mask|(1<<(i%3))]+=v
        ways=nextways
    p.exact("T3","weaving_picks","zh","十二个连续梭口从 0 编号，成本依次 3,1,4,2,3,2,5,1,4,2,3,1。"
            "选恰好四个，不能相邻，总成本恰为 11，编号模 3 的三类必须都出现。求方案数。",
            feasible,ways[4,11,True,7]+ways[4,11,False,7])


def long_documents(p):
    # Every ledger row is an input to eligibility, aggregation, or interval union.
    parts=["Reconstruct the caption minutes payable at a theatre festival. Records use half-open minute "
           "intervals in independent halls. Return the total payable hall-minutes after all amendments."]
    intervals=[]
    for section in range(1,37):
        lines=[f"## Section {section}"]
        if section==2: lines.append("Rule A. All screenings are eligible unless later withdrawn by classification.")
        if section==17: lines.append("Order B replaces A. Exclude all previews, except previews in hall C.")
        if section==29: lines.append("Order C. In hall C only count minutes from 120 inclusive to 500 exclusive, even for regular shows.")
        if section==35: lines.append("Settlement D. Overlapping minutes within a hall are paid once, including overlaps across sections.")
        for j in range(8):
            k=8*(section-1)+j
            hall="ABCDE"[k%5]
            start=(37*k+section)%840
            end=start+5+(k%31)
            kind="preview" if k%4==1 else "regular"
            lines.append(f"Ticket {k:03d} | hall {hall} | status {kind} | opens {start:03d} | closes {end:03d}.")
            intervals.append((hall,start,end,kind))
        parts.append("\n".join(lines))
    cells={(h,t) for h,a,b,kind in intervals for t in range(a,b)
           if (kind=="regular" or h=="C") and (h!="C" or 120<=t<500)}
    merged=0
    for h in "ABCDE":
        end=-1
        for a,b in sorted((a,b) for hall,a,b,kind in intervals if hall==h and (h=="C" or kind!="preview")):
            if h=="C": a,b=max(a,120),min(b,500)
            if b>a:
                merged+=max(0,b-max(a,end))
                end=max(end,b)
    p.exact("T4","caption_union","en","\n\n".join(parts)+"\nCite the controlling sections. Report one integer.",len(cells),merged)

    parts=["核算染织合作社本季应入库的成品米数。每批独立向下取整，全部章节属于同一季，批号唯一。"]
    batches=[]
    for sec in range(1,41):
        lines=[f"## 第 {sec} 节"]
        if sec==3: lines.append("原始验收规程：每批毛长扣除瑕疵长度后全额计入。返工批暂不入库。")
        if sec==19: lines.append("变更令甲：蓝纹成品改按扣除瑕疵后的九成计量，绿纹仍为全额。适用于全季。")
        if sec==31: lines.append("豁免乙：东坊返工批补验通过，可按正常批计入，西坊返工继续暂缓。")
        if sec==38: lines.append("复核丙：东坊蓝纹正常批另每批减去两米样布，先减样布再乘九成。返工批无样布扣减。")
        for j in range(8):
            k=(sec-1)*8+j
            east=k%3!=0
            blue=k%5<3
            rework=k%7<2
            gross=26+(k*13)%72
            defect=k%9
            lines.append(f"第{k:03d}号批单｜织造作坊：{'东' if east else '西'}坊｜纹样类别：{'蓝' if blue else '绿'}纹｜"
                         f"检验流程：{'返工' if rework else '正常'}批｜毛长{gross}米｜实测瑕疵长度{defect}米。")
            batches.append((east,blue,rework,gross,defect))
        parts.append("\n".join(lines))
    direct=sum((g-d-2*int(e and b and not r))*(9 if b else 10)//10
               for e,b,r,g,d in batches if e or not r)
    total=0
    for east,blue,rework,g,d in batches:
        if rework and not east: continue
        usable=g-d
        if (east,blue,rework)==(True,True,False): usable-=2
        total+=int(Fraction(9,10)*usable) if blue else usable
    p.exact("T4","textile_acceptance","zh","\n\n".join(parts)+"\n引用有效变更令的章节，结尾只报规定格式。",direct,total)

    parts=["Reconcile a palaeontology collection. Each deposit is a signed specimen count delta for a tray. "
           "Report the number of certified trays and their total specimens after all ledger corrections."]
    entries=[]
    for sec in range(1,41):
        lines=[f"## Section {sec}"]
        if sec==1: lines.append("Opening balance is zero in every tray. Aggregate transactions across sections.")
        if sec==14: lines.append("Revision R retroactively voids provisional entries unless the curator is K.")
        if sec==27: lines.append("Transfer order S maps all old tray numbers to their remainder modulo 17 before certification.")
        if sec==37: lines.append("Certification T counts final merged trays with balance at least 58. Summarize only those trays.")
        for j in range(7):
            k=(sec-1)*7+j
            tray=(k*19+sec)%51
            delta=(k*7)%15-3
            provisional=k%4==0
            curator="KLM"[k%3]
            lines.append(f"Accession {k:03d} | original tray {tray:02d} | curator {curator} | "
                         f"{'provisional' if provisional else 'final'} entry | signed delta {delta:+d}.")
            entries.append((tray,delta,provisional,curator))
        parts.append("\n".join(lines))
    bins=Counter()
    for tray,d,prov,curator in entries:
        if not prov or curator=="K": bins[tray%17]+=d
    vals=[v for v in bins.values() if v>=58]
    by_tray=[sum(d for t,d,pv,c in entries if t==i and (not pv or c=="K")) for i in range(51)]
    merged=[sum(by_tray[i::17]) for i in range(17)]
    p.exact("T4","fossil_transfers","en","\n\n".join(parts)+"\nCite operative sections; return keys trays and specimens.",
            {"trays":len(vals),"specimens":sum(vals)},{"trays":sum(v>=58 for v in merged),"specimens":sum(v for v in merged if v>=58)})


def rubric(p, family, lang, prompt, criteria):
    p.add("T4",family,lang,"open_long","rubric_blind",prompt,None,None,
          rubric={"points":len(criteria),"items":[{"points":1,"criterion":c} for c in criteria],
                  "pass_rule":"All numeric feasibility checks and at least 80% of all points. "
                              "Two independent blind readers, reconcile discrepant items before unblinding."})


def engineering(p):
    rubric(p,"sound_capture","en","Design a field sound recorder. Eight channels each sample at 48 kHz, packed "
           "24 bits per sample. Reserve 10% of raw rate for framing on disk and radio. A 32 MiB ring buffers "
           "the framed stream during a 20 s radio outage. The radio then resumes at 15 Mbit/s including frames. "
           "A 30 Wh battery has 80% usable capacity; electronics draw 2 W continuously plus a radio drawing "
           "3 W during 40% of mission time. Can it record 7 h? Size local storage for a full 7 h mission. "
           "Give dataflow, catch-up time while live capture continues, failure handling and a reproducible validation plan. "
           "Use decimal link and storage units and binary MiB for RAM.",
           ["Raw 9.216 Mbit/s or 1.152 MB/s","Framed 10.1376 Mbit/s","20 s backlog 25.344 MB fits 32 MiB",
            "Backlog drains at 4.8624 Mbit/s in about 41.7 s","7 h storage at least 31.93344 GB",
            "Mean power 3.2 W, usable 24 Wh, 7.5 h ideal runtime; 7 h fits","Specifies ring indices or backpressure and overflow policy",
            "Tests include timed outage, measured throughput and battery duty cycle"])
    rubric(p,"tile_inspection","zh","设计陶砖生产线视觉缓存。两台相机各 1024×512 像素，每像素 16 bit，均为 12 帧/秒。"
           "每对同步帧需保留原始副本直到分析完成；分析最坏滞后 300 ms，另保留一对正在写入。可用 RAM 12 MiB。"
           "压缩输出固定为原始字节数的 1/4，打包增加 20%，单条上行 64 Mbit/s。相机每台 2.5 W，处理器 "
           "8 W 活跃占空比 75%，其余 2 W，其他部件 1 W。48 Wh 电池只允许用 75%。"
           "量化持续工作 3 h 的可行性、链路和 RAM 裕量，提出满足时长的最小电池容量以及丢帧检测与验证方案。",
           ["每帧 1 MiB，每对 2 MiB","原始速率 24 MiB/s","缓存 ceil(12×0.3)+1=5 对，10 MiB，余 2 MiB",
            "链路 7.2 MiB/s 即 60.3979776 Mbit/s，余约 3.60 Mbit/s","平均功耗 12.5 W，可用 36 Wh",
            "续航 2.88 h；三小时至少 50 Wh 标称","说明序号、时间戳及背压或丢帧策略","以同步峰值和最坏滞后测试"])
    svg_question(p,True)


def confirmation(p):
    p.clean("T1","pigeonhole_proof","en","Audit this proof: take any eight integers. There are seven residue "
            "classes modulo seven, so two of the eight positions have the same residue. Their difference "
            "is divisible by seven. Equal input values and zero differences are permitted.")
    p.code("T2","prefix_directory","zh","编写 Python 函数 prefixes(words)：对一组互异非空字符串，按输入顺序返回"
           "各词的最短非空唯一前缀（没有其他词以此前缀开头）；若不存在则该项为 None。不得改动输入。",
           """def prefixes(words):
    return [next((w[:i] for i in range(1,len(w)+1) if sum(t.startswith(w[:i]) for t in words)==1),None) for w in words]""",
           """def run_tests():
    assert prefixes([])==[]
    for words,exp in [(['猫'],['猫']),(['car','cart','can'],[None,'cart','can']),(['ab','a','x'],['ab',None,'x'])]:
        before=words[:]
        assert prefixes(words)==exp and words==before""","def prefixes(words): return [w[:1] for w in words]")
    p.exact("T2","clock_overlap","zh","一小时内连续匀速转动的分针和时针，从 3 点整起过多少分钟第一次重合？",
            Fraction(180,11),Fraction(90,1)/(6-Fraction(1,2)))
    costs=((1,4),(2,2),(4,1),(3,4),(2,5))
    def fare(path):
        return sum(costs[i][s] for i,s in enumerate(path))+3*sum(a!=b for a,b in zip(path,path[1:]))
    best=min(fare(r) for r in itertools.product(range(2),repeat=5) if r.count(1)==2)
    pairs=[sum(v[int(i in (a,b))] for i,v in enumerate(costs))
           +3*sum(((i in (a,b)) != (i+1 in (a,b))) for i in range(4))
           for a,b in itertools.combinations(range(5),2)]
    p.exact("T3","rail_tariff","en","Plan five consecutive journeys. The respective (day ticket, pass ticket) "
            "costs are (1,4),(2,2),(4,1),(3,4),(2,5). Exactly two journeys must use a pass ticket. "
            "Each switch of ticket type between successive journeys costs 3 extra, including switches "
            "in either direction. The first ticket has no setup charge. Find minimum total cost.",best,min(pairs))
    p.exact("T1","rope_gcd","en","Cut ropes of lengths 84, 126 and 210 metres into the longest possible "
            "equal whole-metre pieces with no remainder. How many pieces result in total?",10,
            sum([84,126,210])//math.gcd(84,math.gcd(126,210)))
    rubric(p,"exhibition_moves","en","Plan an exhibition move with one lift and two independent crews. "
           "Exhibits A,B,C require respectively 2,4,3 minutes of packing by one crew, then 3,2,4 minutes in "
           "the lift alone and without a crew, then 2,1,2 minutes unpacking by one crew. All available at zero. "
           "B may be packed only after A finishes packing. C must be unpacked last. Give a feasible schedule "
           "finishing within 14 minutes, explicit intervals per resource, a lower bound and an interruption policy.",
           ["Packing A [0,2), C [0,3), B [2,6) or an equally feasible allocation",
            "Sequential lift intervals satisfy precedence and disjointness",
            "Unpacking uses available crews and C finishes last","Feasible finish by minute 14",
            "Lower bound at least 2+9+1=12 with valid reasoning","Interruption policy preserves custody and in-progress resource state"])


def build():
    main, confirm = Paper("main"), Paper("confirm")
    small(main)
    coupled(main)
    long_documents(main)
    engineering(main)
    confirmation(confirm)
    assert Counter(q["tier"] for q in main.rows)==dict.fromkeys(("T1","T2","T3","T4"),6)
    assert len(confirm.rows)==6 and len({q["tier"] for q in confirm.rows})==4
    assert len({q["family"] for q in main.rows+confirm.rows})==30
    for row in main.rows:
        if row["family"] in {"caption_union","textile_acceptance","fossil_transfers"}:
            assert len(row["prompt"])>10000
    return main,confirm


def main():
    papers=build()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        stage=Path(tmp)
        manifest_path=HERE/"MANIFEST.json"
        manifest=json.loads(manifest_path.read_bytes())
        verified=0
        for paper in papers:
            name=f"dev_v3_{paper.split}.json"
            target=stage/name
            target.write_text(json.dumps(paper.rows,ensure_ascii=False,indent=2)+"\n", encoding="utf-8")
            raw=target.read_bytes()
            for row in json.loads(raw):
                if row["verifier"]=="rubric_blind":
                    assert grade_response(row,"Design awaiting blind review")["passed"] is None
                    continue
                for expected, response in zip((True,False),paper.solutions[row["id"]]):
                    grade=grade_response(row,response)
                    if grade["passed"] is not expected:
                        raise RuntimeError(f"{row['id']} expected {expected}: {grade}")
                verified+=1
            meta=dict(count=len(paper.rows),sha256=hashlib.sha256(raw).hexdigest())
            if name in manifest and manifest[name]!=meta:
                raise RuntimeError(f"Frozen paper drift for {name}; version new papers separately")
            manifest[name]=meta
        (stage/"MANIFEST.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        for name in ("dev_v3_main.json","dev_v3_confirm.json","MANIFEST.json"):
            (stage/name).replace(HERE/name)
    print(f"24 main + 6 confirmation; {verified} reference passes, {verified} negative controls rejected, "
          f"{30-verified} blind rubrics frozen")


if __name__=="__main__":
    main()
