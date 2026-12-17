#!/usr/bin/env python3
"""5 年滑窗对比：其他月不做过滤(当前生产) vs 其他月剔±10%外(强势月不变)"""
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
base['year']=base['date'].dt.year
STRONG={2,4,10}

# 两段式：强势月 = 振幅<3.5 & 剔MA5±2%内
st_all=base[base['month'].isin(STRONG)].copy()
st_all=st_all[st_all['pred_vol']<3.5]; st_all=st_all[~(st_all['p_ma5'].abs()<=2)]
# 其他月：A=当前生产（振幅<3 & 剔±2%内）
ot_all=base[~base['month'].isin(STRONG)].copy()
ot_all=ot_all[ot_all['pred_vol']<3.0]; ot_all=ot_all[~((ot_all['p_ma5'].abs()<=2)|(ot_all['p_ma10'].abs()<=2))]
#      B=再剔±10%外
ot_b=ot_all[(ot_all['p_ma5'].abs()<=10)&(ot_all['p_ma10'].abs()<=10)]

mon=pd.DatetimeIndex(base['date'].unique()).to_period('M').to_timestamp() if False else None
years=sorted(base['year'].unique())
print("可用年份:", years)

# 5 年滑窗（每窗5年，滚动）
print(f"\n{'窗口':<14}{'A_n':>6}{'A_T+5':>8}{'A胜率':>7}{'B_n':>6}{'B_T+5':>8}{'B胜率':>7}{'差':>8}")
print("-"*70)
for i in range(0, len(years)-4):
    ys=years[i:i+5]
    if max(ys)-min(ys) != 4: continue
    lo, hi = ys[0], ys[-1]
    A=pd.concat([st_all[st_all['year'].between(lo,hi)], ot_all[ot_all['year'].between(lo,hi)]])
    B=pd.concat([st_all[st_all['year'].between(lo,hi)], ot_b[ot_b['year'].between(lo,hi)]])
    if len(A)<50: continue
    print(f"{lo}-{hi:<10}{len(A):>6}{A['ret5'].mean():>8.2f}{(A['ret5']>0).mean()*100:>6.1f}%"
          f"{len(B):>6}{B['ret5'].mean():>8.2f}{(B['ret5']>0).mean()*100:>6.1f}%{B['ret5'].mean()-A['ret5'].mean():>8.2f}")

# 逐年
print(f"\n逐年对比:")
print(f"{'年':<6}{'A_n':>6}{'A_T+5':>8}{'A胜率':>7}{'B_n':>6}{'B_T+5':>8}{'B胜率':>7}{'差':>8}")
print("-"*60)
for y in years:
    A=pd.concat([st_all[st_all['year']==y], ot_all[ot_all['year']==y]])
    B=pd.concat([st_all[st_all['year']==y], ot_b[ot_b['year']==y]])
    if len(A)<20: continue
    print(f"{y:<6}{len(A):>6}{A['ret5'].mean():>8.2f}{(A['ret5']>0).mean()*100:>6.1f}%"
          f"{len(B):>6}{B['ret5'].mean():>8.2f}{(B['ret5']>0).mean()*100:>6.1f}%{B['ret5'].mean()-A['ret5'].mean():>8.2f}")
