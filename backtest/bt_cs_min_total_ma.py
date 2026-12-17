#!/usr/bin/env python3
"""×1.0 min_total 门槛 + MA 过滤组合测试"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd
BASE='/vol1/1000/docker/ai-watch'; sys.path.insert(0,BASE)
replay=pd.read_pickle(f'{BASE}/results/csma60_replay_800.pkl'); replay['date']=pd.to_datetime(replay['date']); replay['code']=replay['code'].astype(str)
ma=pd.read_pickle(f'{BASE}/results/csma_ma5_10.pkl'); ma['date']=pd.to_datetime(ma['date']); ma['code']=ma['code'].astype(str)
pv=pd.read_pickle(f'{BASE}/results/csma_predvol_800.pkl'); pv['date']=pd.to_datetime(pv['date']); pv['code']=pv['code'].astype(str)
ft=pd.read_pickle(f'{BASE}/results/cs_fac_total_800.pkl'); ft['date']=pd.to_datetime(ft['date']); ft['code']=ft['code'].astype(str)
df=replay.merge(ma[['date','code','p_ma5','p_ma10']],on=['date','code'],how='left')
df=df.merge(pv,on=['date','code'],how='left').merge(ft[['date','code','fac_total']],on=['date','code'],how='left')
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

for mult in (1.0, 1.35):
    cut=2.4*mult
    pool=base[base['fac_total']>=cut]
    print(f"\n{'='*70}")
    print(f"min_total × {mult} 门槛 → 池 {len(pool)} 条")
    def ev(label, s):
        if len(s)<30: print(f"  {label:<38}{len(s):>7} 样本不足"); return
        print(f"  {label:<38}{len(s):>7}{s['ret1'].mean():>8.3f}{s['ret5'].mean():>8.3f}{(s['ret5']>0).mean()*100:>7.1f}%")
    print(f"  {'方案':<38}{'n':>7}{'T+1':>8}{'T+5':>8}{'胜率':>8}")
    ev("A 门槛后原样", pool)
    cur=pool[(pool['pred_vol']<3.0)&(pool['month']!=0)]
    cur2=pool[pool['month'].isin(STRONG)]
    oth=pool[~pool['month'].isin(STRONG)]
    # 其他月：振幅<3 & 剔±2%内
    o=oth[(oth['pred_vol']<3.0)]
    o=o[~((o['p_ma5'].abs()<=2)|(o['p_ma10'].abs()<=2))]
    # 强势月：振幅<3.5 & 剔MA5±2%内
    s=oth; s=st=pool[pool['month'].isin(STRONG)]
    s=st[(st['pred_vol']<3.5)]; s=s[~(s['p_ma5'].abs()<=2)]
    ev("B +两段式MA过滤(不含±10%)", pd.concat([s,o]))
    # 加 ±10%
    o10=o[(o['p_ma5'].abs()<=10)&(o['p_ma10'].abs()<=10)]
    ev("C +两段式+其他月剔±10%外", pd.concat([s,o10]))
    if mult==1.0:
        # 只看其他月/强势月
        print("  --- 分月段 ---")
        ev("  强势月(振幅3.5+剔MA5±2)", s)
        ev("  其他月(振幅3+剔±2)", o)
        ev("  其他月(再剔±10%外)", o10)
