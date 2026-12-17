#!/usr/bin/env python3
"""用修正版 pred_vol 重跑：截面優選 + MA过滤 + 振幅 组合"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd
BASE='/vol1/1000/docker/ai-watch'; sys.path.insert(0,BASE)
r=pd.read_pickle(f'{BASE}/results/csma60_replay_800.pkl'); r['date']=pd.to_datetime(r['date']); r['code']=r['code'].astype(str)
ma=pd.read_pickle(f'{BASE}/results/csma_ma5_10.pkl'); ma['date']=pd.to_datetime(ma['date']); ma['code']=ma['code'].astype(str)
pv=pd.read_pickle(f'{BASE}/results/csma_predvol_800_v2.pkl'); pv['date']=pd.to_datetime(pv['date']); pv['code']=pv['code'].astype(str)
ft=pd.read_pickle(f'{BASE}/results/cs_fac_total_800.pkl'); ft['date']=pd.to_datetime(ft['date']); ft['code']=ft['code'].astype(str)
df=r.merge(ma[['date','code','p_ma5','p_ma10']],on=['date','code'],how='left')
df=df.merge(pv,on=['date','code'],how='left').merge(ft[['date','code','fac_total']],on=['date','code'],how='left')
FW={"atr_pct":0.30,"rsi14":0.18,"p_ma60":0.20,"ma60_slope":0.12,"vol_ratio":0.12,"ret20":0.08}
NEG=("atr_pct","rsi14","p_ma60","vol_ratio","ret20")
tot=pd.Series(0.0,index=df.index)
for c,w in FW.items():
    v=pd.to_numeric(df[c],errors='coerce'); x=v.groupby(df['date']).rank(pct=True,na_option='keep').fillna(0.5)
    if c in NEG: x=1.0-x
    tot=tot+x*w
df['cs_score']=tot*5.0
df['cs_cut']=df.groupby('date')['cs_score'].transform(lambda s:np.nanquantile(s,0.80))
base=df[df['cs_score']>=df['cs_cut']].copy()
base['month']=base['date'].dt.month
print(f"截面優選池 {len(base)} 条")
print(f"修正后 pred_vol 在池内的分布: mean={base['pred_vol'].mean():.2f} p50={base['pred_vol'].median():.2f}")

def ev(label, s):
    if len(s)<30: print(f"  {label:<40}{len(s):>7} 样本不足"); return
    print(f"  {label:<40}{len(s):>7}{s['ret1'].mean():>8.3f}{s['ret5'].mean():>8.3f}{(s['ret5']>0).mean()*100:>7.1f}%")
print(f"\n  {'方案':<40}{'n':>7}{'T+1':>8}{'T+5':>8}{'胜率':>8}")
print("  "+"-"*72)
ev("A 截面優選原池", base)
ev("B +振幅<3.0", base[base['pred_vol']<3.0])
ev("C +振幅<4.0", base[base['pred_vol']<4.0])
ev("D +振幅<5.0", base[base['pred_vol']<5.0])
ev("E +振幅<3.0 & 剔±2%内", base[(base['pred_vol']<3.0)&~((base['p_ma5'].abs()<=2)|(base['p_ma10'].abs()<=2))])
ev("F +振幅<4.0 & 剔±2%内", base[(base['pred_vol']<4.0)&~((base['p_ma5'].abs()<=2)|(base['p_ma10'].abs()<=2))])
ev("G +剔±2%内(不限振幅)", base[~((base['p_ma5'].abs()<=2)|(base['p_ma10'].abs()<=2))])
print("\n分月段（修正后）:")
STRONG={2,4,10}
for tag,sub in (("强势月",base[base['month'].isin(STRONG)]),("其他月",base[~base['month'].isin(STRONG)])):
    print(f"  {tag} ({len(sub)})")
    ev("  原样", sub)
    ev("  振幅<3.0", sub[sub['pred_vol']<3.0])
    ev("  振幅<4.0", sub[sub['pred_vol']<4.0])
