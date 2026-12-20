"""fuku_tan_consistency.py の出力CSVを使った感度分析(F/L等のレース除外・レース単位ブートストラップ・R<1の3連複を人気帯別に)。
実行: py -X utf8 explore/fuku_tan_sensitivity.py(boat直下で)"""
import csv,random,sqlite3
from collections import defaultdict
con=sqlite3.connect("file:Y:/マイドライブ/boat/boat.db?mode=ro",uri=True,timeout=120)
fl={r for (r,) in con.execute("select distinct race_id from results where arrival_order is null and (st_time is null or st_time<0)")}
rows=list(csv.DictReader(open("explore/out/fuku_tan_groups.csv",encoding="utf-8-sig")))
for r in rows:
    R=float(r["R"]); r["R"]=R
    r["buy"]=float(r["pay_tan200"]) if R>1 else float(r["pay_fuku200"])
random.seed(1)
for thr in (0.10,0.20,0.33,0.50):
    for lab,rs in (("全",rows),("F/L等のレース除外",[r for r in rows if r["race_id"] not in fl])):
        sel=[r for r in rs if abs(r["R"]-1)>=thr]
        roi=sum(r["buy"] for r in sel)/(200*len(sel))
        # レース単位ブートストラップ
        by=defaultdict(list)
        for r in sel: by[r["race_id"]].append(r["buy"])
        keys=list(by); bs=[]
        for _ in range(1000):
            s=[by[random.choice(keys)] for _ in keys]
            bs.append(sum(map(sum,s))/(200*sum(map(len,s))))
        bs.sort()
        print(f"thr{thr:.2f} {lab:<12} 組{len(sel):>6} 回収{roi*100:6.1f}% 95%幅 {bs[25]*100:5.1f}〜{bs[975]*100:5.1f}%")
# R<1 fuku buys by band
print("R<1 を3連複で買う:")
for lo,hi in ((0,0.5),(0.5,0.67),(0.67,0.8),(0.8,0.9),(0.9,1.0)):
    sel=[r for r in rows if lo<=r["R"]<hi]
    for rb in ((1,3),(4,8),(9,14),(15,20)):
        s=[r for r in sel if rb[0]<=int(r["fuku_rank"])<=rb[1]]
        if s:
            p=[float(r["pay_fuku200"]) for r in s]
            print(f"  R{lo}-{hi} 複人気{rb[0]}-{rb[1]} 組{len(s):>6} 的中{sum(x>0 for x in p):>5} 回収{sum(p)/(200*len(s))*100:6.1f}% 最大除{(sum(p)-max(p))/(200*len(s))*100:6.1f}%")
