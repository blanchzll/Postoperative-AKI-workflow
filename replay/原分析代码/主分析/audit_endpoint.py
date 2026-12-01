"""Reconstruct the recorded endpoint and a distinct creatinine-only sensitivity."""
from collections import Counter
import json
from pathlib import Path

from openpyxl import load_workbook
import numpy as np
import pandas as pd

from iecv import ROOT, RUN, LOCK, digest

def read(name):
    return pd.read_csv(LOCK/name).set_index('excel_row', verify_integrity=True)

def main():
    accept = json.loads((LOCK/'FINAL_RELEASE_ACCEPTANCE.json').read_text())
    raw_path = ROOT/'raw/inter3.xlsx'
    assert digest(raw_path) == accept['source_sha256']
    book = load_workbook(raw_path, data_only=True, read_only=True)
    sheet = book['Sheet1']
    header = next(sheet.values)
    assert ['术前最近一次肌酐', '术后POD1 肌酐', '术后POD2 或 POD3 肌酐'] == [header[i] for i in (95,102,108)]
    sex_idx = next(i for i,h in enumerate(header) if str(h).strip().startswith('性别'))
    selected = [10,11,20,sex_idx]
    raw = pd.DataFrame(((i,*[r[j] for j in selected]) for i,r in
                        enumerate(sheet.iter_rows(min_row=2, values_only=True),2)),
                       columns=['excel_row','raw_y','raw_stage','raw_rrt','raw_sex']).set_index('excel_row')
    book.close()
    pre = read('clinical/preop_cohort.csv').join(raw, validate='one_to_one')
    paired = read('clinical/paired_cohort.csv')
    original = pre.clinical_y_before_rrt_revision.eq(1)
    rrt = pre.acute_postop_RRT_confirmed.eq(True)
    base = pre.base.where(pre.base.gt(0))
    p1 = pre.pod1.where(pre.pod1.gt(0))
    p23 = pre.pod23.where(pre.pod23.gt(0))
    peak = pd.concat([p1,p23],axis=1).max(axis=1)
    ratio = peak/base
    rel = ratio.ge(1.5)
    pre_rrt = original | rrt
    combined = pre_rrt | rel
    added = ~pre_rrt & rel
    raw_y = pre.raw_y.eq(1)
    historic_mask = raw.raw_sex.isin([0,1]) & raw.raw_y.isin([0,1])
    historic = raw.loc[historic_mask]
    old_only = historic.index.difference(pre.index)
    new_only = pre.index.difference(historic.index)
    assert len(historic)==3710 and historic.raw_y.eq(1).sum()==152
    assert len(old_only)==len(new_only)==282
    trace = pd.read_csv(ROOT/'outputs/cohort_v2_rrt_days_20261017/preop_cohort.csv').set_index('excel_row')
    assert original.equals(trace.loc[pre.index].clinical_y_before_rrt_revision.eq(1))
    assert not (raw_y & ~original).any() and (original & ~raw_y).sum()==2
    assert pre.rrt_y_revised.eq(True).equals(rrt & ~original)
    assert (pre.y.eq(1)==combined).all()
    assert combined.loc[paired.index].sum()==138
    ledger=read('OUTCOME_RECLASSIFICATION_LEDGER.csv')
    assert set(ledger.index[ledger.old_y.eq(0) & ledger.new_y.eq(1)]).intersection(pre.index)==set(pre.index[added])
    new_stage = np.select([ratio.ge(3)|peak.ge(353.6),ratio.ge(2),ratio.ge(1.5)],[3,2,1],default=0)
    stage = pre.clinical_stage_before_rrt_revision.where(~rrt,3).where(~added,new_stage)
    reviewed_stage_only=ledger.loc[ledger.old_y.eq(1) & ledger.new_y.eq(1)]
    stage.update(reviewed_stage_only.new_stage)
    assert np.array_equal(stage.to_numpy(),pre.stage.to_numpy())
    assert set(stage.unique())=={0,1,2,3}
    assert stage.value_counts().to_dict()=={0:3505,1:146,2:30,3:29}
    assert original.sum()==157 and pre_rrt.sum()==171 and added.sum()==34 and combined.sum()==205

    # Use chronological order of the recorded fields for the creatinine-only sensitivity.
    measurable = base.notna() & peak.notna()
    abs_p1 = (p1-base).ge(26.5)
    abs_binned = abs_p1 | (p23-base).ge(26.5) | (p23-p1).ge(26.5)
    possible = rel | abs_binned
    severe_lab = ratio.ge(2) | (peak.ge(353.6) & possible)
    assert not (severe_lab & ~possible).any()
    pre = pre.assign(year=pd.to_datetime(pre.surgery_date,format='ISO8601').dt.year,
                     original=original, acute_rrt=rrt, relative=rel,
                     observed_sCr=measurable, POD1_available=p1.notna(),
                     POD23_available=p23.notna(), both_POD_values=(p1.notna() & p23.notna()),
                     absolute_POD1=abs_p1, binned_laboratory=possible,
                     stage23=pre.stage.ge(2), binned_stage23=severe_lab,
                     paired=pre.index.isin(paired.index))
    pre['period']=np.where(pre.year.lt(2022),'before_2022','2022_onward')
    values=['y','original','acute_rrt','relative','observed_sCr','POD1_available','POD23_available',
            'both_POD_values','absolute_POD1','binned_laboratory','stage23','binned_stage23','paired']

    def groups(keys):
        result=pre.groupby(keys,dropna=False)[values].sum()
        result['n']=pre.groupby(keys,dropna=False).size()
        result['median_age']=pre.groupby(keys,dropna=False).Age.median()
        result['median_baseline_sCr_umol_L']=pre.groupby(keys,dropna=False).base.median()
        return result.reset_index()

    groups('center').to_csv(RUN/'results/COHORT_BY_CENTER.csv',index=False)
    groups(['year','center']).to_csv(RUN/'results/COHORT_BY_YEAR_CENTER.csv',index=False)
    period=groups('period')
    period.to_csv(RUN/'results/ENDPOINT_BY_PERIOD.csv',index=False)
    groups(['period','center','TumorGroup']).to_csv(RUN/'results/CASEMIX_BY_PERIOD_CENTER_TUMOR.csv',index=False)

    std=[]
    for tag, frame in [('all',pre),('both_POD_fields',pre.loc[pre.both_POD_values])]:
        cell=frame.groupby(['center','period']).y.agg(['size','sum']).unstack()
        overlap=cell.dropna()
        assert len(overlap)>0
        w=overlap['size'].sum(axis=1)
        for label in ['before_2022','2022_onward']:
            part=frame.loc[frame.period.eq(label)]
            std.append({'cohort':tag,'period':label,'n':len(part),'events':int(part.y.sum()),
                        'raw_risk':part.y.mean(),'centers_with_overlap':len(overlap),
                        'standardized_center_risk':float(np.average(overlap['sum'][label]/overlap['size'][label], weights=w))})
    pd.DataFrame(std).to_csv(RUN/'results/PERIOD_STANDARDIZATION.csv',index=False)

    branches=pre.assign(raw=original,rrt=rrt,relative=rel).groupby(['raw','rrt','relative']).size().rename('n')
    branches.to_csv(RUN/'results/ENDPOINT_BRANCHES.csv')
    profile=[]
    for label,frame in [('all',pre),('paired',pre.loc[pre.paired]),('excluded',pre.loc[~pre.paired])]:
        for c in ['Age','Sex','TumorGroup','TumorSite','BMI','PreopCr','PreopBUN','PreopHb','PreopAlb','Diabetes',
                  'Hypertension','HeartDisease','SurgicalApproach','OperationTime','IntraopBloodLoss',
                  'IntraopFluid','IntraopVasoactive']:
            z=frame[c]
            row={'cohort':label,'variable':c,'n':len(z),'missing':int(z.isna().sum())}
            if c in {'Age','BMI','PreopCr','PreopBUN','PreopHb','PreopAlb','OperationTime','IntraopBloodLoss','IntraopFluid'}:
                row.update(median=z.median(),q1=z.quantile(.25),q3=z.quantile(.75))
            else:
                row['levels']=json.dumps({str(k):int(v) for k,v in z.value_counts().items()})
            profile.append(row)
    pd.DataFrame(profile).to_csv(RUN/'results/CASEMIX_PROFILE.csv',index=False)
    pre[['y','stage','original','acute_rrt','relative','observed_sCr','binned_laboratory','binned_stage23']].to_csv(RUN/'private/ENDPOINT_REPLAY.csv')
    summary={'n':len(pre),'raw_historical_proxy_n':len(historic),'raw_historical_proxy_events':int(historic.raw_y.eq(1).sum()),
             'historical_proxy_shared_n':len(historic)-len(old_only),'historical_proxy_only_n':len(old_only),
             'current_only_n':len(new_only),'historical_proxy_only_events':int(raw.loc[old_only].raw_y.eq(1).sum()),
             'current_only_events_before_label_corrections':int(raw.loc[new_only].raw_y.eq(1).sum()),
             'raw_charts_in_current_cohort':int(raw_y.sum()),'prior_source_level_label_corrections':int((original & ~raw_y).sum()),
             'clinical_labels_before_rrt':int(original.sum()),'new_acute_RRT_only_vs_clinical':int((rrt & ~original).sum()),
             'clinical_or_acute_RRT':int(pre_rrt.sum()),'additional_relative_SCr':int(added.sum()),
             'recorded_composite':int(combined.sum()),'stage_counts':{str(k):int(v) for k,v in stage.value_counts().items()},
             'measurable_SCr':int(measurable.sum()),
             'POD1_absolute_vs_baseline':int(abs_p1.sum()),'day_binned_laboratory':int(possible.sum()),
             'day_binned_laboratory_stage_2_3':int(severe_lab.sum()),
             'casewise_replay_verified':True,'raw_workbook_sha256':digest(raw_path),
             'timing':'The first postoperative serum creatinine sample was collected within 48 h after surgery (author confirmation, 2026-11-27). The analysis uses recorded POD1 and POD2/3 fields.',
             'historical_discrepancy':'The raw numeric-sex filter reproduces n=3710 and 152 events, but the actual early manuscript member list has not been recovered. Early main text reports 152 overall and historical supplementary methods gives the same total for development.',
             'stage_rule':'Replays recorded stage and source-reviewed correction; the creatinine-only severe counts are reported separately.'}
    payload=json.dumps(summary,indent=2)+'\n'
    (RUN/'qa/ENDPOINT_ACCEPTANCE.json').write_text(payload)
    print(payload)

if __name__=='__main__':
    main()
