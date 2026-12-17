#!/usr/bin/env python3
"""截面優選：振幅<3.0 + 剔±2%内 + 剔±4%外（其他月）—— 模拟对比

对比：
  当前生产: 振幅<3.0 & 剔±2%内
  新增    : 再剔 ±4% 外（即只留 2%~4% 区间）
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
STRONG={2,4,10}
other=base[~base['month'].isin(STRONG)].copy()

def ev(label, sub):
    if len(sub)<50:
        print(f"  {label:<44}{len(sub):>8}  样本不足"); return
    print(f"  {label:<44}{len(sub):>8}{sub['ret1'].mean():>9.3f}{sub['ret5'].mean():>9.3f}{(sub['ret5']>0).mean()*100:>8.1f}%")

print(f"其他月截面優選池: {len(other)}")
print(f"  {'方案':<44}{'信号数':>8}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
print("  "+"-"*78)
ev("A 振幅<3.0 仅此", other[other['pred_vol']<3.0])
cur=other[other['pred_vol']<3.0]; cur=cur[(cur['p_ma5'].abs()>2)|(cur['p_ma10'].abs()>2)]
ev("B 振幅<3.0+剔±2%内(当前生产)", cur)
new=cur[(cur['p_ma5'].abs()<=4)&(cur['p_ma10'].abs()<=4)]
ev("C B + 剔±4%外(只留2~4%)", new)
mid=cur[(cur['p_ma5'].abs()>4)|(cur['p_ma10'].abs()>4)]
ev("D C 中被剔的 ±4%外部分", mid)
# 对比：±10%
n10=cur[(cur['p_ma5'].abs()<=10)&(cur['p_ma10'].abs()<=10)]
ev("E B + 剔±10%外(只留2~10%)", n10)

# 全年两段式对比（强势月不变）
st=base[base['month'].isin(STRONG)].copy()
st=st[(st['pred_vol']<3.5)]; st=st[~(st['p_ma5'].abs()<=2)]
full_cur=pd.concat([st, cur]); full_new4=pd.concat([st, new]); full_new10=pd.concat([st, n10])
print("\n全年两段式（强势月不变）:")
for label, s in (("H 当前生产", full_cur), ("I 其他月剔±4%外", full_new4), ("J 其他月剔±10%外", full_new10)):
    print(f"  {label:<44}{len(s):>8}{s['ret1'].mean():>9.3f}{s['ret5'].mean():>9.3f}{(s['ret5']>0).mean()*100:>8.1f}%")
