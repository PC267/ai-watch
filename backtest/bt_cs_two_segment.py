#!/usr/bin/env python3
"""全年两段式截面優選策略模拟测试

  强势月(2,4,10): MA5剔[-2,+2] + 振幅<3.5
  其他月      : MA5&MA10双剔[-2,+2] (不带振幅)

对比: 单段方案 vs 两段式 vs 原参数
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
df['cs_score']=tot*5.0; df['final']=df['cs_score']*0.72
df['cs_cut']=df.groupby('date')['cs_score'].transform(lambda s:np.nanquantile(s,0.80))
base=df[df['cs_score']>=df['cs_cut']].copy()
base['month']=base['date'].dt.month

STRONG={2,4,10}
m5ex=lambda s:s[~((s['p_ma5']>-2)&(s['p_ma5']<2))]
m10ex=lambda s:s[~((s['p_ma10']>-2)&(s['p_ma10']<2))]

# 两段式
strong=base[base['month'].isin(STRONG)]
strong_f=m5ex(strong[strong['pred_vol']<3.5])
other=base[~base['month'].isin(STRONG)]
other_f=m5ex(m10ex(other))
two=pd.concat([strong_f, other_f])

print(f"两段式组合: 强势月{len(strong_f)} + 其他月{len(other_f)} = {len(two)} 条")

def ev(label, sub):
    if len(sub)<100:
        print(f"  {label:<34}{len(sub):>7}  样本不足")
        return
    r1=sub['ret1'].mean(); r5=sub['ret5'].mean(); w5=(sub['ret5']>0).mean()*100
    # 年化近似：信号覆盖约X年
    yrs=(sub['date'].max()-sub['date'].min()).days/365
    print(f"  {label:<34}{len(sub):>7}{r1:>9.3f}{r5:>9.3f}{w5:>8.1f}%  区间{yrs:.1f}年")

print(f"\n{'方案':<36}{'信号数':>7}{'T+1均收%':>9}{'T+5均收%':>9}{'T+5胜率%':>9}")
print("-"*70)
ev("A 截面優選原", base)
ev("B 强势月只MA5剔+振幅", m5ex(base[base['pred_vol']<3.5]))
ev("C 其他月只MA双剔", m5ex(m10ex(other)))
ev("D 全年MA5剔+振幅3.5", m5ex(base[base['pred_vol']<3.5]))
ev("E 两段式(推荐)", two)

# 两段式按年表现
print("\n两段式按年份:")
for yr,grp in two.groupby(two['date'].dt.year):
    if len(grp)<10: continue
    r5=grp['ret5'].mean(); w5=(grp['ret5']>0).mean()*100
    print(f"  {yr}: 信号{len(grp):>3}条 T+5均收{r5:>6.2f}% 胜率{w5:>5.1f}%")

# 两段式按月份
print("\n两段式按月份:")
for m,grp in two.groupby('month'):
    r5=grp['ret5'].mean(); w5=(grp['ret5']>0).mean()*100
    tag=" [强]" if m in STRONG else " [其他]"
    print(f"  {m}月{tag}: 信号{len(grp):>3}条 T+5均收{r5:>6.2f}% 胜率{w5:>5.1f}%")

# 回撤/连亏分析
print("\n两段式连亏统计(按交易日信号依次):")
sr=two.sort_values('date')['ret5']
max_dd=0; cur_dd=0; pos_run=0; max_pos_run=0; neg_run=0; max_neg_run=0
for v in sr:
    if v>0:
        pos_run+=1; max_pos_run=max(max_pos_run,pos_run); neg_run=0
    else:
        neg_run+=1; max_neg_run=max(max_neg_run,neg_run); pos_run=0
print(f"  最长连赢 {max_pos_run} 次, 最长连亏 {max_neg_run} 次")
