#!/usr/bin/env python3
"""截面優選：振幅<3.0 + 剔除 MA5/MA10 ±2% 内 + 剔除 ±10% 外 —— 模拟测试

对比：
  基线(当前12月规则): 振幅<3.0 & 剔 MA5或MA10 ±2%内
  新增: 再剔除 MA5或MA10 超出 ±10% 的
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

def ev(label, sub):
    if len(sub)<50:
        print(f"  {label:<44}{len(sub):>8}  样本不足")
        return
    r1=sub['ret1'].mean(); r5=sub['ret5'].mean(); w5=(sub['ret5']>0).mean()*100
    print(f"  {label:<44}{len(sub):>8}{r1:>9.3f}{r5:>9.3f}{w5:>8.1f}%")

def head(t):
    print(f"\n=== {t} ===")
    print(f"  {'方案':<42}{'信号数':>8}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
    print("  "+"-"*76)

# ---- 其他月(当前12月口径) ----
other=base[~base['month'].isin([2,4,10])].copy()
cur=other[(other['pred_vol']<3.0)]                                  # 振幅<3.0
cur=cur[~(((cur['p_ma5']>=-2)&(cur['p_ma5']<=2))|((cur['p_ma10']>=-2)&(cur['p_ma10']<=2)))]  # 剔±2%内
out10=cur[(cur['p_ma5']<-10)|(cur['p_ma5']>10)|(cur['p_ma10']<-10)|(cur['p_ma10']>10)]      # 待剔除的 ±10%外
new=cur[~((cur['p_ma5']<-10)|(cur['p_ma5']>10)|(cur['p_ma10']<-10)|(cur['p_ma10']>10))]     # 剔除后

head("其他月（当前 12 月口径）")
ev("A 振幅<3.0 仅此", other[other['pred_vol']<3.0])
ev("B +剔±2%内 (当前生产)", cur)
ev("C B +剔±10%外 (新增)", new)
ev("D C 中被剔掉的±10%外部分", out10)

# ---- 强势月(2,4,10) ----
st=base[base['month'].isin([2,4,10])].copy()
cur_s=st[(st['pred_vol']<3.5)]
cur_s=cur_s[~((cur_s['p_ma5']>=-2)&(cur_s['p_ma5']<=2))]
out_s=cur_s[(cur_s['p_ma5']<-10)|(cur_s['p_ma5']>10)|(cur_s['p_ma10']<-10)|(cur_s['p_ma10']>10)]
new_s=cur_s[~((cur_s['p_ma5']<-10)|(cur_s['p_ma5']>10)|(cur_s['p_ma10']<-10)|(cur_s['p_ma10']>10))]

head("强势月（2/4/10）")
ev("E 振幅<3.5+剔MA5±2%内 (当前)", cur_s)
ev("F E +剔±10%外 (新增)", new_s)
ev("G F 中被剔掉的±10%外部分", out_s)

# ---- 全年两段式对比 ----
full_cur=pd.concat([cur_s, cur]); full_new=pd.concat([new_s, new])
head("全年（两段式）")
ev("H 当前(12月规则+强势月规则)", full_cur)
ev("I 增加剔±10%外", full_new)

# 按年份看新增后的稳定性
print("\n新增方案按年份(全年):")
for yr,g in full_new.groupby(full_new['date'].dt.year):
    if len(g)<20: continue
    print(f"  {yr}: {len(g):>5}条  T+5 {g['ret5'].mean():>6.2f}%  胜率 {(g['ret5']>0).mean()*100:>5.1f}%")
