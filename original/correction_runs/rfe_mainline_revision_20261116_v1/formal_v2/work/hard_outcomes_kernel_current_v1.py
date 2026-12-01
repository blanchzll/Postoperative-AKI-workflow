def outcomes():
 raw=P/'raw/inter3.xlsx';sha(raw)
 cols=['O','P','U','V','W','X'];d=pd.read_excel(raw,sheet_name='Sheet1',usecols=','.join(cols),dtype=object,engine='openpyxl');d.columns=cols;d.index=np.arange(2,len(d)+2);d.index.name='excel_row'
 overlay=read(P/'outputs/full_data_audit_20261025_v1/candidate_release/SOURCE_VALUE_OVERLAY.csv',dtype=str);amended=js(O/'corrected_support_sources/CONFIRMED_ADDITIONAL_DATE_RULES.json')
 for r in overlay.to_dict('records'):
  if r['sheet']!='Sheet1':continue
  col=''.join(x for x in r['cell'] if x.isalpha());row=int(''.join(x for x in r['cell'] if x.isdigit()))
  if col in cols:d.loc[row,col]=r['analysis_value']
 for row,r in amended.items():
  if r.get('duration_amended'):
   for col in ['O','P']:
    if col in r.get('durations',{}):d.loc[int(row),col]=r['durations'][col]
 for col in cols:d[col]=pd.to_numeric(d[col],errors='coerce')
 table('audit/REGISTRY_OUTCOME_SCHEMA.csv',[{'column':col,'meaning':meaning,'recorded_n':int(d[col].notna().sum()),'missing_n':int(d[col].isna().sum()),'negative_n':int((d[col]<0).sum()),'nonbinary_n':int((d[col].notna()&~d[col].isin([0,1])).sum()) if col not in ['O','P'] else None} for col,meaning in zip(cols,['recorded_total_LOS_days','recorded_postoperative_LOS_days','recorded_RRT_flag','recorded30d_reoperation_flag','recorded30d_readmission_flag','recorded90d_death_flag'])])
 meta=read(O/'v4_development_inputs_20261018/preop_metadata.csv').set_index('excel_row');clin=read(P/'outputs/full_data_audit_20261025_v1/candidate_release/clinical/preop_cohort.csv').set_index('excel_row');np.testing.assert_array_equal(meta.loc[clin.index,'y'],clin.y)
 # RRT analyzed with explicit incorporation/time ambiguity; use unchanged accepted source flag, not missing=>0.
 d.loc[clin.index,'U']=clin.acute_postop_RRT_confirmed.astype(int)
 table('private/REGISTRY_OUTCOMES.csv',d.reset_index().to_dict('records'))
 stats=[];assoc=[];los=[];sources=[]
 def evaluate(label,g,pp,xx,yy,cut=None):
  g=np.asarray(g);pp=np.asarray(pp); yy=np.asarray(yy,float);valid=np.isfinite(yy)&np.isfinite(pp);ev=yy[valid];pr=pp[valid];gr=g[valid];N=len(ev)
  if not N:return
  w=weights(gr,SEED+42);is_binary=xx not in ['total_LOS_days','postoperative_LOS_days','operation_end_to_discharge_days']
  if is_binary:
   assert set(np.unique(ev)).issubset({0,1});E=int(ev.sum());au=aucboot(ev,pr,w);e=w@ev;den=w.sum(1);rate=e/den;valid_auc=int(np.isfinite(au[1:]).sum())
   stats.append({'population_model':label,'outcome':xx,'N':N,'missing_or_ineligible_n':int(len(yy)-N),'events':E,'event_rate':float(ev.mean()),'event_rate_lo':ci(rate[1:])[0],'event_rate_hi':ci(rate[1:])[1],'AUROC':float(au[0]) if np.isfinite(au[0]) else None,'AUROC_lo':ci(au[1:])[0],'AUROC_hi':ci(au[1:])[1],'valid_AUROC_replicates':valid_auc,'model_probability_target':'AKI, not this hard outcome; discrimination/association only','implementation_benefit':False})
   if E>=5 and N-E>=5:
    predictor=np.log2(np.clip(pr,1e-8,1));X=sm.add_constant(predictor)
    try:
     fit=sm.GLM(ev,X,family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':gr});beta=float(fit.params[1]);ci_beta=np.asarray(fit.conf_int())[1];oo=np.exp(np.r_[beta,ci_beta]);ok=bool(fit.converged) and np.isfinite(oo).all()
     assoc.append({'population_model':label,'outcome':xx,'N':N,'events':E,'effect':'unadjusted odds ratio per doubling frozen predicted AKI risk','OR':float(oo[0]) if ok else None,'lo':float(oo[1]) if ok else None,'hi':float(oo[2]) if ok else None,'status':'association_only_small_event_Wald_cluster_CI' if ok else 'not_estimable','confounding_control':'none; prognostic descriptive association, not treatment effect'})
    except Exception as exc:assoc.append({'population_model':label,'outcome':xx,'N':N,'events':E,'status':'not_estimable_'+type(exc).__name__})
   else:assoc.append({'population_model':label,'outcome':xx,'N':N,'events':E,'status':'too_few_events_for_regression_no_advanced_substitute'})
  else:
   good=ev>=0;ev=ev[good];pr=pr[good];gr=gr[good];w=weights(gr,SEED+43);rho=float(spearmanr(pr,ev).statistic) if np.unique(ev).size>1 and np.unique(pr).size>1 else None;rr=[];med=[]
   for ww in w[1:]:
    idx=np.repeat(np.arange(len(ev)),ww);med.append(float(np.median(ev[idx]))); rr.append(float(spearmanr(pr[idx],ev[idx]).statistic) if rho is not None else np.nan)
   los.append({'population_model':label,'outcome':xx,'N':len(ev),'missing_or_negative_n':len(yy)-len(ev),'median_days':float(np.median(ev)),'Q1_days':float(np.quantile(ev,.25)),'Q3_days':float(np.quantile(ev,.75)),'median_lo':ci(med)[0],'median_hi':ci(med)[1],'Spearman_rho':rho,'rho_lo':ci(rr)[0],'rho_hi':ci(rr)[1],'death_competing_risk':'not modelled; shorter death stays may distort LOS','implementation_benefit':False})
 for line in ['geography','temporal']:
  for stage in ['compact']:
   files=[CURRENT_PREDICTION_FILES[line]];assert len(files)==1;pr=read(files[0]).set_index('excel_row');xx=d.loc[pr.index];yy=pr.y.to_numpy();assert set(pr.index)==set(meta.index[meta[line+'_partition_v2'].eq('validation')]);label=f'Chinese_{line}_{CURRENT_INPUT_COUNTS[line]}'
   for col,name in [('X','recorded90d_death'),('U','recorded_RRT'),('V','recorded30d_reoperation'),('W','recorded30d_readmission'),('O','total_LOS_days'),('P','postoperative_LOS_days')]:evaluate(label,pr.group_hash,pr.prob_calibrated,name,xx[col])
   sources.append({'population_model':label,'N':len(pr),'source_sheet':'Sheet1+accepted_overlay+date_duration_confirmations; RRT from accepted confirmed acute-postop flag','90d_followup_dates_available':False,'RRT_start_stop_available':False,'implementation_exposure_available':False,'RRT_incorporated_into_AKI_endpoint':True})
 # Existing public6043cohort, new qualified7/2scores and recorded operation/outcome clocks.
 fp=read(O/'public_eligibility_refinement_20261022_v1/PRIVATE_FIRST_OPERATION_PROFILE.csv').set_index('op_id');mm=read(O/'public_eligibility_refinement_20261022_v1/PRIVATE_COMMON6_METADATA.csv').set_index('record_key');assert len(mm)==6043
 for line in ['geography','temporal']:
  pp=PUBLIC_PREDICTIONS(line);m=mm.loc[pp.index];prof=fp.loc[m.op_id];assert len(pp)==6043;np.testing.assert_array_equal(pp.y_scr,m.y_scr)
  death=prof.inhosp_death_time.notna().to_numpy();validdeath=((prof.inhosp_death_time>=prof.opend_time)&(prof.inhosp_death_time<=prof.discharge_time)).to_numpy();bad=death&~validdeath; raw_death=death.copy(); death=death&validdeath
  label='INSPIRE_'+line+'_'+str(CURRENT_INPUT_COUNTS[line]);evaluate(label,pp.group_hash,pp.prob_calibrated,'recorded_inhospital_death',death.astype(int));evaluate(label,pp.group_hash,pp.prob_calibrated,'recorded_postwindow_RRT',pd.to_numeric(m.post_window_RRT_positive).to_numpy());length=(prof.discharge_time-prof.opend_time).to_numpy()/1440;evaluate(label,pp.group_hash,pp.prob_calibrated,'operation_end_to_discharge_days',length)
  sources.append({'population_model':label,'N':len(pp),'source_sheet':'locked INSPIRE first-operation profile6043','in_hospital_death_recorded_n':int(death.sum()),'death_outside_index_admission_n':int(bad.sum()),'all_recorded_inhospital_death_timestamps':int(raw_death.sum()),'exact_operation_end_available':True,'implementation_exposure_available':False,'selection_on_Cr_observation':True,'blank_death_meaning':'no recorded index-admission death timestamp; later institutional deaths retained separately, external followup incomplete','RRT_prior_positive_n':int(pd.to_numeric(m.recorded_prior_RRT_positive).sum())})
 table('results/HARD_OUTCOME_DISCRIMINATION.csv',stats);table('results/HARD_OUTCOME_ASSOCIATIONS.csv',assoc);table('results/LOS_ASSOCIATIONS.csv',los);table('audit/HARD_OUTCOME_SOURCE_AUDIT.csv',sources)
 save('audit/CAUSAL_IDENTIFIABILITY.json',{'implementation_treatment_recorded':False,'actual_action_and_stop_times':False,'common_implementation_time_zero':False,'indications_and_rescue_rules':False,'time_varying_confounding_observed_for_action':False,'positivity_for_implementation_treatment_assessable':False,'implementation_effect_estimated':False,'valid_answer':'frozen AKI-score prognostic associations; no clinical implementation effect; no IV invented'})
 print('OUTCOME_ANALYSES_DONE',flush=True)
