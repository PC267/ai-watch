#!/usr/bin/env python3
"""截面優選：振幅<3.0 且 只保留 |p_ma5| 或 |p_ma10| 在 2%~10% 的标的（12月口径）

对比：
  当前生产: 振幅<3.0 & 剔±2%内
  新方案  : 振幅<3.0 & 留 2%~10% 区间
"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd
BASE='/vol1/1000/docker/ai-watch'
sys.path.insert(0,BASE)
replay=pd.read_pickle(os.path.join(BASE,'results','csma60_replay_800.pkl')); replay['date']=pd.to_datetime(replay['date']); replay['code']=replay['code'].astype(str)
ma=pd.read_pickle(os.path.join(BASE,'results','csma_ma5_10.pkl')); ma['date']=pd.to_datetime(ma['date']); ma['code']=ma['code'].astype(str)
df=replay.merge(ma[['date','code','p_ma5','p_ma10']],on=['date','code'],how='left')
pv=pd.read_pickle(os.path.join(BASE,'results','csma_predvol_800.pkl')); pv['date']=pd.to_datetime(pv['date']); pv['code']=pv['code'].astype(str)
df=df.merge(pv,on=['date','code'],how='left')
FW={"atr_pct":0.30,"rsi14":0.18,"p_ma60":0.20,"ma60_slope":0.12,"vol_ratio":0.12,"ret20":0.08}
NEG=("atr_pct","rsi14","p_ma60","vol_ratio","ret20")
tot=pd.Series(0.0,index=df.index)
for c,w in FW.items():
    v=pd.to_numeric(df[c],errors='coerce'); r=v.groupby(df['date']).rank(pct=True,na_option='keep').fillna(0.5)
    if c in NEG: r=1.0-r
    tot=tot+r*w
df['cs_score']=tot*5.0
df['cs_cut']=df.groupby('date')['cs_score'].transform(lambda s:np.nanquantile(s,0.80))
base=df[df['cs_score']>=df['cs_cut']].copy()
base['month']=base['date'].dt.month
other=base[~base['month'].isin([2,4,10])].copy()

a5=other['p_ma5'].abs(); a10=other['p_ma10'].abs()
# 当前生产：振幅<3 & 剔 ±2%内（即 |p_ma5|>2 或 |p_ma10|>2）
cur = other[other['pred_vol']<3.0]
cur = cur[(cur['p_ma5'].abs()>2)|(cur['p_ma10'].abs()>2)]
# 新方案：振幅<3 & 至少一个 in 2~10%
new_any = other[other['pred_vol']<3.0]
new_any = new_any[((new_any['p_ma5'].abs()>=2)&(new_any['p_ma5'].abs()<=10)) |
                  ((new_any['p_ma10'].abs()>=2)&(new_any['p_ma10'].abs()<=10))]
# 新方案2：两者都在 2~10%
new_both = other[other['pred_vol']<3.0]
new_both = new_both[((new_both['p_ma5'].abs()>=2)&(new_both['p_ma5'].abs()<=10)) &
                    ((new_both['p_ma10'].abs()>=2)&(new_both['p_ma10'].abs()<=10))]
# 当前被剔掉的 2~10%（看它的质量）
in_band = other[other['pred_vol']<3.0]
in_band = in_band[((in_band['p_ma5'].abs()>=2)&(in_band['p_ma5'].abs()<=10)) |
                  ((in_band['p_ma10'].abs()>=2)&(in_band['p_ma10'].abs()<=10))]

print(f"其他月截面優選池: {len(other)} 条")
print(f"  {'方案':<44}{'信号数':>8}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
print("  "+"-"*78)
def ev(label, sub):
    if len(sub)<50:
        print(f"  {label:<42}{len(sub):>8}  样本不足"); return
    print(f"  {label:<42}{len(sub):>8}{sub['ret1'].mean():>9.3f}{sub['ret5'].mean():>9.3f}"
          f"{(sub['ret5']>0).mean()*100:>8.1f}%")
ev("A 截面優選原(其他月)", other)
ev("B 振幅<3.0 仅此", other[other['pred_vol']<3.0])
ev("C 振幅<3.0+剔±2%内(当前生产)", cur)
ev("D 振幅<3.0+留2~10%(任一)", new_any)
ev("E 振幅<3.0+留2~10%(两者都)", new_both)
ev("F D中在2~10%的部分(当前被剔)", in_band)
print("\n按年份(D方案):")
for yr,g in new_any.groupby(new_any['date'].dt.year):
    if len(g)<10: continue
    print(f"  {yr}: {len(g):>4}条 T+5 {g['ret5'].mean():>6.2f}% 胜率 {(g['ret5']>0).mean()*100:>5.1f}%")
