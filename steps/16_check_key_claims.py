from pathlib import Path
import pandas as pd, numpy as np, json
import os
root=Path(__file__).resolve().parents[1];out=Path(os.environ.get('AKI_REPLAY_OUTPUT',root/'outputs'));p=out/'tables'
T={i:pd.read_csv(p/f'T{i:02}.csv') for i in range(1,18)}
tests=[]
def check(label,data,observed,manuscript):
 assert np.allclose(observed,manuscript,rtol=0,atol=0.000001),(label,observed,manuscript)
 tests.append({'claim':label,'evidence':data,'observed':str(list(observed))})
for quota,counts in [(10,[373,71,72]),(20,[743,100,105]),(30,[1115,121,119])]:
 rows=T[3].query("cohort=='full' and capacity_pct==@quota").groupby('strategy')[['selected','all_aki','stage23']].sum()
 check(f'术前两方案 {quota}% 配额','图1 / T03',[rows.loc['9','selected'],rows.loc['9','all_aki'],rows.loc['27','all_aki']],counts)
 if quota==20:check('中重度术前入选','图1 / T03',rows.stage23.loc[['9','27']],[26,28])
z=pd.read_csv(root/'inputs/Figure_1A_case_overlap.csv')
check('两术前名单AKI重合/仅9/仅27/均未选','图1A',z[['both','nine_only','twentyseven_only','neither']].sum(),[87,13,18,87])
for key,a in {'both':[376,54,40,14],'pre_only':[111,6,6,0],'end_only':[111,14,14,0],'neither':[1830,64,46,18]}.items():
 check(key,'图2 / T04',T[4].set_index('strategy').loc[key,['operations','all_aki','stage1','stage23']],a)
z=T[5].groupby('strategy')[['selected','all_aki','stage1','stage23']].sum()
check('术前匹配名单','图3 / T05',z.loc['pre_matched'],[598,66,51,15])
check('分阶段名单','图3 / T05',z.loc['staged'],[598,74,60,14])
h=T[5].pivot(index='center',columns='strategy',values='all_aki')
check('四中心净差','图3相关资料 / T05',h.staged-h.pre_matched,[1,6,1,0])
for k,a in [('all_AKI',[8,1,14,-1,16]),('stage_2_3',[-1,-3,0,-4,0])]:
 r=T[6].query("outcome==@k and metric=='increment_over_equal_capacity'").iloc[0]
 check(k,'图3F / T06',r[['estimate','lower95','upper95','family_lower','family_upper']].astype(float),a)
for line,rows in [('geography',[[232,232,232,33,34,37],[232,174,116,33,34,30]]),('temporal',[[203,203,203,20,24,19],[203,152,101,20,19,14]])]:
 for cost,a in zip([0,.05],rows):
  r=T[8].query('line==@line and cost27==@cost').iloc[0]
  check(f'{line} cost27={cost}','图4 / T07,T08',r[['slots9','slots27','slots38','capture9','capture27','capture38']].astype(float),a)
for line,a in [('geography',[6,8,6]),('temporal',[6,6,7])]:
 r=T[9].query("branch==@line and metric=='captured_n'").set_index('model').estimate
 check(line,'图5 / T09及600条资料逐行评分复核',r.loc[['nine','full27','endop38']],a)
for k,a in [('all_AKI',[624,62,66,4,-4,10]),('stage_2_3_72h',[623,13,14,1,-3,3])]:
 r=T[11].query('outcome==@k').set_index('metric')
 check(k,'图5 / T11',list(r.estimate.loc[['total_k','one_stage_same_n_captured','union_captured']])+list(r.loc['increment_over_equal_capacity',['estimate','lower95','upper95']]),a)
check('原切点及前20%','T12',T[12].set_index(['line','rule']).loc[[('geography','source_sensitivity80'),('temporal','source_sensitivity80'),('geography','capacity20'),('temporal','capacity20')]].k,[3910,2849,1209,1209])
r=T[17].iloc[-1];check('72小时试验基线','S5 / T17',r[['original_slots','known_preop_KRT','outcome_unknown_after_KRT_exclusion','ascertainable','stage23_72h']].astype(float),[484,1,1,482,12])
a=T[15].query('odds_ratio==.60').set_index('realised_effect_fraction')
check('全效及半效试验规模','S5 / T14–T16',a.total_randomised_for_80pct_power.loc[[1,.5]],[6392,28640])
check('模拟把握度（百分数）','T16',[round(100*T[16].set_index('trial_total_n').loc[5422,'estimated_power'],1)],[80.6])
pod=pd.read_excel(p/'T19.xlsx',sheet_name='固定名额')
for label,a in [('geography',[1065,12,213,5,4,6]),('temporal',[753,7,151,3,3,5])]:
 rr=pod[pod.context.eq(label+'_matched')].set_index('model')
 observed=list(rr.loc['matched_pod1__LR',['n','events','capacity20_reviewed_n']])+list(rr.loc[['matched_preop__LR','matched_endop__LR','matched_pod1__LR'],'capacity20_captured_n'])
 check('POD1 '+label,'T19 / 固定名额',observed,a)
points=pd.read_excel(p/'T18.xlsx',sheet_name='Frozen point estimates').set_index(['context','model'])
for context,models,expected_ in [
 ('SIM_geography',['our_endop_cal','SIM_original_2009'],[230,36,28]),('SIM_temporal',['our_endop_cal','SIM_original_2009'],[200,19,16]),
 ('Chen_geography',['Chen_Table4_ordinal_score','our_full_preop_carryforward_cal'],[9,6,3]),('Chen_temporal',['Chen_Table4_ordinal_score','our_full_preop_carryforward_cal'],[19,5,4])]:
 sub=points.loc[context].loc[models]
 check(context,'T18 / frozen point estimates',[sub.capacity20_reviewed_n.iloc[0],*sub.capacity20_captured_n],expected_)
d=T[13].query("scale=='calibrated_probability'")
for name,features in [('geography_paired_endop_full',['PreopHospitalDays','PreopAlb','Age']),('temporal_paired_endop_full',['IntraopBloodLoss','IntraopPlasma','PreopHospitalDays']),('geography_preop_preop_compact',['PreopCr','PreopAlb','Age']),('temporal_preop_preop_compact',['Age','PreopAlb','Sex'])]:
 obs=d[d.route.eq(name)].nlargest(3,'mean_absolute_SHAP').feature.tolist()
 assert obs==features,(name,obs)
 tests.append({'claim':name+' SHAP前三','evidence':'S1–S2 / T13 calibrated probability','observed':str(obs)})


from zipfile import ZipFile
with ZipFile(root/'inputs/SUPPLEMENT_DATA.zip') as bundle:
 integrated=pd.read_csv(bundle.open('S06/INTEGRATED_CAPACITY.csv')).set_index('cohort')
 check('10–30%平均每千台覆盖差','S06 / integrated capacity',np.round(integrated.loc['full',['delta_per1000','low','high']].astype(float),2),[.21,-1.95,2.36])
 overlap=pd.read_csv(bundle.open('S02/FORENSIC_SEVERE_BRANCHES.csv')).set_index(['recorded_stage23','lab_stage23'])
 check('两套中重度定义重合、仅记录、仅肌酐','图S6 / S02',overlap.loc[[(1,1),(1,0),(0,1)],'operations'],[30,29,1])

pd.DataFrame(tests).to_csv(out/'key_claims.csv',index=False,encoding='utf-8-sig')
print(len(tests))

