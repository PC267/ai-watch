#!/usr/bin/env python3
"""验证 MIN_PRED_VOL（推送门槛 pred_vol<3.0）的影响 —— 修正版 pred_vol"""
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
STRONG={2,4,10}

# 截面優選池已含 MA±2%剔除（当前生产）
strang=base[base['month'].isin(STRONG)].copy()
oth=base[~base['month'].isin(STRONG)].copy()
# 强势月：剔MA5±2%内（先不带振幅）
s=strang[~(strang['p_ma5'].abs()<=2)]
# 其他月：剔MA5或MA10 ±2%内
o=oth[~((oth['p_ma5'].abs()<=2)|(oth['p_ma10'].abs()<=2))]
pool=pd.concat([s,o])
print(f"MA过滤后池: {len(pool)} 条 (强势月 {len(s)} / 其他月 {len(o)})")
print(f"pred_vol 分布: mean={pool['pred_vol'].mean():.2f} p50={pool['pred_vol'].median():.2f} "
      f"p75={pool['pred_vol'].quantile(.75):.2f} p90={pool['pred_vol'].quantile(.9):.2f}")

print(f"\n{'门槛':<22}{'n':>8}{'占比':>8}{'T+1':>8}{'T+5':>8}{'胜率':>8}")
print("-"*64)
for th in (99, 6, 5, 4.5, 4.0, 3.5, 3.0, 2.5):
    x=pool[pool['pred_vol']<th]
    if len(x)<30: 
        print(f"  pred_vol<{th:<14}{len(x):>8} 样本不足"); continue
    lab = "不限(当前无门槛)" if th==99 else f"pred_vol<{th}"
    print(f"  {lab:<20}{len(x):>8}{len(x)/len(pool)*100:>7.1f}%{x['ret1'].mean():>8.3f}"
          f"{x['ret5'].mean():>8.3f}{(x['ret5']>0).mean()*100:>7.1f}%")

# 只截剖面: 3.0 阈值损失多少
cur=pool[pool['pred_vol']<3.0]
print(f"\n当前门槛 pred_vol<3.0: {len(cur)}/{len(pool)} = {len(cur)/len(pool)*100:.1f}% 的信号会被保留")
print(f"被挡掉的: {len(pool)-len(cur)} 条, T+5 {pool[pool['pred_vol']>=3.0]['ret5'].mean():.3f}% "
      f"胜率 {(pool[pool['pred_vol']>=3.0]['ret5']>0).mean()*100:.1f}%")
