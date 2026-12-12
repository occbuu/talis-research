"""Render tables and figures for the expanded comparative specification."""
from pathlib import Path
import json
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analyse_international import random_synthesis, shortage_meta_regression
from statsmodels.stats.multitest import multipletests

BASE=Path(__file__).resolve().parents[1]
RESULT=BASE/'outputs'
DEST=BASE/'outputs/assets'
DEST.mkdir(exist_ok=True)
J=json.loads((RESULT/'international_results.json').read_text(encoding='utf8'))
D=pd.read_csv(RESULT/'country_descriptives.csv')
F=pd.read_csv(RESULT/'sample_flow.csv')
ORDER=J['selected'];FOCAL=[c for c in J['focal'] if c in ORDER]
LABELS={'support':'Support contrast','shortage':'Shortage contrast',
 'principal_instruction':'Principal instructional leadership','teacher_leadership':'Teacher leadership',
 'collaboration':'Professional collaboration','efficacy':'Digital self-efficacy',
 'shortage_x_collaboration':'Shortage × collaboration','shortage_x_efficacy':'Shortage × efficacy',
 'pd':'Digital professional learning','pd_ai':'AI professional learning','private':'Private management',
 'intercept':'Intercept','T4INSTLE':'Teacher-rated instructional leadership',
 'T4RELEAD':'Teacher-rated relational leadership'}
KEYS=['support','shortage','principal_instruction','teacher_leadership','collaboration','efficacy']
OUTCOMES=['T4DRTWCI','T4DRTIIA']
def number(x,digits=3):
 q=Decimal(str(float(x))).quantize(Decimal(1).scaleb(-digits),rounding=ROUND_HALF_UP)
 if q==0:q=abs(q)
 return f'{q:.{digits}f}'
def ci(v,percent=False):
 if v is None:return '--'
 multiplier=100 if percent else 1
 b=v.get('estimate',v.get('mean'))
 lo=v.get('lower',b-1.96*v['se']);hi=v.get('upper',b+1.96*v['se'])
 digits=1 if percent else 3
 return f'{number(multiplier*b,digits)} [{number(multiplier*lo,digits)}, {number(multiplier*hi,digits)}]'
def probability(p):
 return r'$<.001$' if p<.001 else number(p)
def tab(filename,caption,label,spec,headers,rows,note,long=False):
 spec=spec.replace('p{',r'>{\raggedright\arraybackslash}p{')
 env='longtable' if long else 'tabular'
 compact=filename in ['selection_ipw.tex','context_sensitivity.tex','moderation_full.tex','school_ipw.tex']
 if compact:spec=spec.replace('p{2.6cm}','p{2.1cm}')
 if long:
  lines=[r'{\small\setlength{\tabcolsep}{3pt}',r'\begin{longtable}{'+spec+'}',r'\caption{'+caption+r'}\label{tab:'+label+r'}\\']
 else:
  lines=[r'\begin{table}[htbp]\centering\small\setlength{\tabcolsep}{3pt}',r'\caption{'+caption+r'}\label{tab:'+label+'}',r'\begin{adjustbox}{max width=\linewidth}\begin{tabular}{'+spec+'}']
 if compact:
  font='scriptsize' if filename=='moderation_full.tex' else 'footnotesize'
  lines=[line.replace(chr(92)+'small',chr(92)+font).replace('{3pt}','{2pt}') for line in lines]
 header=' & '.join(headers)+r'\\\midrule'
 lines += [r'\toprule',header]
 if long:lines += [r'\endfirsthead',r'\toprule',header,r'\endhead']
 lines += [' & '.join(map(str,row))+r'\\' for row in rows]
 lines += [r'\bottomrule',r'\end{'+env+'}']
 if not long:lines += [r'\end{adjustbox}']
 lines += [r'\par\smallskip\footnotesize\raggedright '+note+(r'\par' if long else ''),'}' if long else r'\end{table}']
 (DEST/filename).write_text(chr(10).join(lines)+chr(10),encoding='utf8')

def outcome_name(o):return 'WCI' if o=='T4DRTWCI' else 'IIA'

rows=[]
included=F[F.included]
for c in FOCAL:
 r=F[F.system.eq(c)].iloc[0]
 rows.append([J['names'][c],int(r.practice_administered),int(r.complete),number(r.retained_pct,1),
              int(r.schools),number(r['mean'],1),int(r.singleton_schools),int(r.fe_teachers)])
rows.append(['All included',int(included.practice_administered.sum()),int(included.complete.sum()),
 number(100*included.complete.sum()/included.practice_administered.sum(),1),int(included.schools.sum()),
 number(included.complete.sum()/included.schools.sum(),1),int(included.singleton_schools.sum()),int(included.fe_teachers.sum())])
tab('flow.tex','Analytic coverage and contributing within-school samples','flow','lrrrrrrr',
 ['System','Block given','$n$','Retained \\%','Schools','Mean size','Singletons','FE $n$'],rows,
 r'Focal primary systems and the total across all included systems. Descriptive Figure 2 includes Singapore. Detailed appendix Table S10 reports its subject-free regression estimates. FE counts exclude singleton schools explicitly; standardisation still uses the common full sample. Detailed appendix Table S1 reports coverage and exclusions for every reporting unit.')
rows=[]
for key,label in [('support','Frequent principal support'),('shortage','Substantial tool shortage'),
 ('coexistence','Support and shortage'),('pd','Digital professional learning'),('need','Moderate/high digital PL need'),
 ('presentation','Frequent digital presentation'),('assessment','Frequent digital assessment'),('self_monitoring','Frequent learner self-monitoring')]:
 vn=D[D.system.eq('VNM')&D.variable.eq(key)].iloc[0].to_dict()
 benchmark=D[D.system.eq('OECD27')&D.variable.eq(key)].iloc[0].to_dict()
 rows.append([label,ci(vn,True),int(vn['n']),ci(benchmark,True)])
tab('profiles.tex','Viet Nam and OECD-27 descriptive benchmarks','profiles','p{5cm}rrr',
 ['Indicator','Viet Nam \\% [95\\% CI]','Valid $n$','OECD-27 \\% [95\\% CI]'],rows,
 r'Principal indicators use school weights; other indicators use teacher weights and item-specific denominators. OECD-27 is an arithmetic average across 27 systems with independent-sample variance. PL denotes professional learning.')
rows=[]
for o in OUTCOMES:
 for term in ['support','shortage','principal_instruction']:
  full=J['synthesis'][o]['full'][term]
  rows.append([outcome_name(o),LABELS[term],ci(J['synthesis'][o]['basic'][term]),ci(J['synthesis'][o]['pd_adjusted'][term]),ci(full)])
tab('synthesis.tex','School-report associations across nested adjustment sets','synthesis','lp{3cm}rrr',
 ['Outcome','Predictor','Basic [95\\% CI]','+ Digital PL','Full [95\\% CI]'],rows,
 r'REML means with modified Hartung--Knapp intervals across 49 systems. Basic includes subject, experience, management and location when observed, excluding digital PL and professional-resource scales. Full adds these four variables. Support/shortage contrasts average fitted upper-two versus lower-two category predictions. Attenuation does not establish mediation.')
rows=[]
for o in OUTCOMES:
 for term in KEYS:
  v=J['synthesis'][o]['full'][term]
  rows.append([outcome_name(o),LABELS[term],ci(v),f"[{number(v['minimum'])}, {number(v['maximum'])}]",f"[{number(v['prediction_lower'])}, {number(v['prediction_upper'])}]",number(100*v['I2'],1),f"{v['fdr_positive']} / {v['fdr_negative']}"])
tab('full_synthesis.tex','Full-model synthesis, dispersion and multiplicity','fullsynthesis','lp{3cm}rrrrr',
 ['Outcome','Predictor','Mean [95\\% CI]','Range [min, max]','95\\% PI','$I^2$ \\%','FDR (+/$-$)'],rows,
 r'All rows contain 49 systems. Range describes observed point estimates, PI an approximate model-based prediction interval, and FDR counts positive/negative BH discoveries in the 588-test family. These intervals refer to different quantities.')
rows=[]
for o in OUTCOMES:
 for model in ['basic','full','school_fe']:
  v=J['models']['VNM'][o][model]
  rows.append([outcome_name(o),model.replace('_',' '),v['n'],v['schools'],
               number(v['r2']) if v['r2'] is not None else '--',number(v['r2_between']) if v['r2_between'] is not None else '--',
               number(v['r2_within'])])
tab('variance.tex','Viet Nam: sample contributions and variance decomposition','variance','llrrrrr',
 ['Outcome','Model','$n$','Schools','Total $R^2$','$R^2_B$','$R^2_W$'],rows,
 r'$R^2_B$ and $R^2_W$ decompose the predictions of the pooled model into weighted between-school and within-school components. They describe different variance denominators. The FE rows report within-school fit only. Pooled between-school fit uses observed and fitted means from the same sampled teachers and is an in-sample diagnostic. Detailed appendix Table S3 reports system-specific values.')
rows=[]
sensitivity={}
flow_by_system=F.set_index('system')
for o in OUTCOMES:
 for model in ['moderation','moderation_fe']:
  for term in ['shortage_x_collaboration','shortage_x_efficacy']:
   v=J['synthesis'][o][model][term]
   fields=['fe_shortage_0','fe_shortage_1'] if model=='moderation_fe' else ['no_shortage_schools','shortage_schools']
   supported=[c for c in ORDER if min(flow_by_system.loc[c,fields])>=10]
   restricted=random_synthesis([J['models'][c][o][model]['terms'][term] for c in supported])
   sensitivity[f'{o}/{model}/{term}']=restricted
   rows.append([outcome_name(o),'FE' if model.endswith('_fe') else 'Pooled',LABELS[term],v['systems'],ci(v),
      f"{v['fdr_positive']} / {v['fdr_negative']}",restricted['systems'],ci(restricted)])
tab('moderation.tex','Differences in professional-resource slopes by shortage status','moderation',
 'llp{3.4cm}rrrrr',['Outcome','Model','Interaction','$K$','Mean [95\\% CI]','FDR (+/$-$)',r'$K_{\geq 10}$','Restricted mean [95\\% CI]'],rows,
 r'Both interactions enter together. The restriction requires at least ten contributing schools in each shortage stratum. Pooled and FE system tests use separate BH families. Detailed appendix Table S6 gives system estimates. Prediction intervals are in the aggregate results.')
rows=[]
for o in OUTCOMES:
 for k in KEYS:
  rows.append([outcome_name(o),LABELS[k],*[ci(J['models']['VNM'][o][m]['terms'].get(k)) for m in ['basic','pd_adjusted','full','school_fe']]])
tab('vietnam_coefficients.tex','Viet Nam: focal coefficients across adjustment sets','vncoeff','lp{3cm}rrrr',
 ['Outcome','Predictor','Basic','+ Digital PL','Full','School FE'],rows,
 r'Nominal 95\% Fay intervals for 2,842 teachers in 200 schools. School-constant predictors are absorbed in the FE model.')

coverage=[]
for r in F.itertuples():
 coverage.append([J['names'].get(r.system,r.system),r.linked,r.not_administered,r.complete,r.schools,
  'Yes' if r.included else 'No',str(r.reason) if pd.notna(r.reason) else '',str(r.omitted_controls) if pd.notna(r.omitted_controls) else ''])
tab('coverage.tex','Coverage of every public-use reporting unit','coverage','lrrrrlp{3.2cm}l',
 ['System','All','No block','Complete','Schools','Included','Reason','Omitted'],coverage,
 r'Eligibility requires an observed target-class subject and at least 200 complete teachers in 30 schools. Entirely unavailable school management or location controls are omitted and disclosed. All four subject-suppressed systems are analysed separately without subject adjustment.',True)
rows=[]
for c in ORDER:
 for o in OUTCOMES:
  for k in KEYS:
   v=J['models'][c][o]['full']['terms'].get(k)
   rows.append([J['names'][c],outcome_name(o),LABELS[k],ci(v),probability(v.get('q',1)) if v else '--'])
tab('full_results.tex','Full-model focal coefficients in all eligible systems','fullresults','llp{3.5cm}rr',
 ['System','Outcome','Predictor','Estimate [95\\% CI]','BH $q$'],rows,
 r'All intervals are nominal Fay intervals. The BH family and its size are stated in the main text. Support and shortage are marginal category-distribution contrasts. Every fitted category coefficient and control is exported in the aggregate coefficient export.',True)
rows=[];flat=[]
for c in ORDER:
 r=F[F.system.eq(c)].iloc[0]
 for o in OUTCOMES:
  b=J['models'][c][o]['basic'];v=J['models'][c][o]['full'];fe=J['models'][c][o]['school_fe']
  rows.append([J['names'][c],outcome_name(o),int(r.singleton_schools),int(r.two_teacher_schools),fe['n'],
   number(J['clustering'][c][o]['icc']),number(b['r2_between']),number(v['r2_between']),number(v['r2_within'])])
tab('clusters.tex','Clustering, singletons and variance components','clusters','llrrrrrrr',
 ['System','Outcome','One','Two','FE $n$','ICC','Basic $R^2_B$','Full $R^2_B$','Full $R^2_W$'],rows,
 r'One and Two count common-sample schools with one and two teachers. ICC is an unweighted unconditional REML diagnostic. Pooled-model $R^2$ components use survey weights. The definitions and variance denominators differ.',True)
rows=[]
for c in ORDER:
 diagnostic=J['ipw'][c]['diagnostic']
 for o in OUTCOMES:
  model=J['ipw'][c]['models'][o]
  rows.append([J['names'][c],outcome_name(o),diagnostic['eligible'],diagnostic['retained'],
    number(diagnostic['effective_n'],1),number(diagnostic['max_multiplier'],2),
    ci(model['terms']['collaboration']),ci(model['terms']['efficacy'])])
tab('selection_ipw.tex','Background-based retention-weight sensitivity','selectionipw','llrrrrrr',
 ['System','Outcome','Eligible','Retained','Eff. $n$','Max factor','Collaboration','Efficacy'],rows,
 r'Retention propensity uses available subject, age, experience and digital-PL categories, including missing categories, with a small ridge penalty. Propensities and adjusted weights are refitted in every Fay replicate. A .05 propensity floor is fixed in advance. These models rely on selection being ignorable given these observed predictors and cannot recover unobserved school differences.',True)
rows=[]
for c in ORDER:
 for o,result in J['context'].get(c,{}).items():
  model=result['augmented'];many=result.get('five_peers')
  for term in ['teacher_leadership','collaboration','efficacy']:
   rows.append([J['names'][c],outcome_name(o),model['n'],result['peer_one_count'],
                many['n'] if many else '--',LABELS[term],ci(model['terms'][term]),
                ci(many['terms'][term]) if many else '--'])
tab('context_sensitivity.tex','School composition, peer context and peer-count sensitivity','context','llrrrp{2.6cm}rr',
 ['System','Outcome','$n$','One peer','Five-peer $n$','Predictor','All peers','At least five'],rows,
 r'The augmented model uses categorical school disadvantage, full subject/experience categories and leave-one-out teacher leadership/collaboration. The peer pool uses every observed teacher in a school. One peer counts target teachers with only one other respondent for either scale. The five-peer sensitivity requires at least five peers on both scales.',True)
rows=[]
for c in ORDER:
 r=flow_by_system.loc[c]
 for o in OUTCOMES:
  for k,short in [('shortage_x_collaboration','Collaboration'),('shortage_x_efficacy','Efficacy')]:
   pooled=J['models'][c][o]['moderation']['terms'][k]
   fe=J['models'][c][o]['moderation_fe']['terms'][k]
   rows.append([J['names'][c],outcome_name(o),short,
    f"{int(r.shortage_schools)}/{int(r.no_shortage_schools)}",
    f"{int(r.fe_shortage_1)}/{int(r.fe_shortage_0)}",
    ci(pooled),probability(pooled['q']),ci(fe),probability(fe['q'])])
tab('moderation_full.tex','System-specific resource interactions and contributing schools','moderationfull','lllrrrrrr',
 ['System','Outcome','Resource','Pool schools','FE schools','Pooled','BH $q$','FE','BH $q$'],rows,
 r'Counts are shortage/other schools. FE counts exclude singletons. Estimates include nominal 95\% Fay intervals. Separate BH families apply to pooled and FE models.',True)
rows=[]
for c in ORDER:
 for o in OUTCOMES:
  for kind,term in [('instructional','T4INSTLE'),('relational','T4RELEAD')]:
   before=J['models'][c][o].get(kind+'_basic');after=J['models'][c][o].get(kind+'_full')
   if before:
    rows.append([J['names'][c],outcome_name(o),kind,before['n'],ci(before['terms'][term]),ci(after['terms'][term])])
tab('teacher_ratings.tex','Teacher-rated leadership before and after professional-resource adjustment','ratings',
 'lllr rr'.replace(' ',''),['System','Outcome','Rating','$n$','Basic','Full'],rows,
 r'The two principal-leadership ratings are fitted separately on the same overlapping form subset. Basic excludes digital PL and the professional-resource scales; Full includes them. This avoids jointly conditioning on highly correlated principal ratings.',True)
rows=[]
for c in J['focal']:
 for k in ['collaboration','efficacy','pd_ai']:
  before=J['ai'][c]['without_ai_pl'];after=J['ai'][c]['with_ai_pl']
  rows.append([J['names'][c],LABELS[k],after['n'],
   ci(before['logit_terms'].get(k)),ci(after['logit_terms'].get(k))])
tab('ai_ablation.tex','AI professional-learning adjustment in the secondary comparison','aiablation','lp{3cm}rrr',
 ['System','Predictor','$n$','Without AI PL','With AI PL'],rows,
 r'Log-odds coefficients with nominal Fay intervals on identical records. This secondary work-related AI outcome is kept outside the primary classroom-practice synthesis.',True)
rows=[]
for c in J['focal']:
 model=J['ai'][c]['with_ai_pl']
 for k,v in model['logit_terms'].items():
  rows.append([J['names'][c],LABELS.get(k,k).replace('_',' '),ci(v),probability(v['p']),
               ci(model['terms'].get(k),True)])
tab('ai_full.tex','Complete secondary AI logistic models','aifull','lp{3cm}rrr',
 ['System','Predictor','Log-odds [95\\% CI]','$p$','Focal AME (pp)'],rows,
 r'All coefficients include the full AI-PL specification, with school management/location where observed and categorical experience controls. Continuous focal effects are average probability derivatives per SD; binary support/shortage effects are average probability contrasts.',True)
rows=[]
for c in ['FRA','NLD','NOR','SGP']:
 for o in OUTCOMES:
  fit=J['models'][c][o]['full']
  for k in KEYS:
   rows.append([J['names'][c],outcome_name(o),fit['n'],LABELS[k],ci(fit['terms'].get(k))])
tab('suppressed_subject.tex','Secondary estimates where target-class subject is suppressed','suppressed','llrp{3cm}r',
 ['System','Outcome','$n$','Predictor','Estimate [95\\% CI]'],rows,
 r'These four systems are excluded from the primary synthesis. Their models omit subject, and entirely unavailable management/location controls. Singapore has no substantial-shortage observation in the retained sample, so its contrast is not estimable.',True)
rows=[]
for c in ORDER:
 for o in OUTCOMES:
  fit=J['models'][c][o]['school_fe']
  for k in KEYS[3:]:
   rows.append([J['names'][c],outcome_name(o),fit['n'],LABELS[k],ci(fit['terms'][k])])
tab('fe_results.tex','Within-school professional-resource coefficients','feresults','llrp{3cm}r',
 ['System','Outcome','Contributing $n$','Predictor','Estimate [95\\% CI]'],rows,
 r'Nominal Fay intervals, with full subject and experience categories and digital PL. Singleton schools do not contribute to these estimates.',True)
for c,by_outcome in J['models'].items():
 for o,by_model in by_outcome.items():
  for model,v in by_model.items():
   for term,estimate in v['terms'].items():
    flat.append(dict(system=c,outcome=o,model=model,term=term,n=v['n'],**estimate))
pd.DataFrame(flat).to_csv(RESULT/'model_coefficients.csv',index=False)
for group,filename in [('context','context_sensitivity_coefficients.csv'),('ipw','retention_weight_coefficients.csv')]:
 rows=[]
 for c,record in J[group].items():
  for o,by_model in (record['models'].items() if group=='ipw' else record.items()):
   fits={'retention_weighted':by_model} if group=='ipw' else {k:v for k,v in by_model.items() if isinstance(v,dict)}
   for name,fit in fits.items():
    for term,value in fit['terms'].items():rows.append(dict(system=c,outcome=o,model=name,n=fit['n'],term=term,**value))
 pd.DataFrame(rows).to_csv(RESULT/filename,index=False)
rows=[]
for c,by_model in J['ai'].items():
 for name,fit in by_model.items():
  for scale in ['logit_terms','terms']:
   for term,value in fit[scale].items():rows.append(dict(system=c,model=name,scale=scale,n=fit['n'],term=term,**value))
pd.DataFrame(rows).to_csv(RESULT/'ai_full_coefficients.csv',index=False)
rows=[]
for c in ORDER:
 for o in OUTCOMES:
  for k in KEYS[:3]:
   base=J['models'][c][o]['full']['terms'][k]
   adjusted=J['ipw'][c]['models'][o]['terms'][k]
   rows.append([J['names'][c],outcome_name(o),LABELS[k],ci(base),ci(adjusted),number(adjusted['estimate']-base['estimate'])])
tab('school_ipw.tex','School-report coefficients before and after retention weighting','schoolipw','llp{3cm}rrr',
 ['System','Outcome','Predictor','Full','Retention weighted','Change'],rows,
 r'Estimates and nominal Fay intervals use the same complete records. Change is retention weighted minus full.',True)
rows=[]
for o in OUTCOMES:
 for report in ['support','shortage']:
  term=report+'_3_vs_2'
  all_estimates=J['synthesis'][o]['fixed_contrast'][term]
  supported=[c for c in ORDER if min(flow_by_system.loc[c,[report+'_schools_2',report+'_schools_3']])>=10]
  restricted=random_synthesis([J['models'][c][o]['full']['terms'][term] for c in supported])
  sensitivity[f'{o}/fixed_contrast/{term}']=restricted
  rows.append([outcome_name(o),report.capitalize(),all_estimates['systems'],ci(all_estimates),restricted['systems'],ci(restricted)])
tab('fixed_contrast.tex','Adjacent-category school-report contrasts','fixedcontrast','llrrrr',
 ['Outcome','Report','$K$','Category 3 vs. 2',r'$K_{\geq 10}$','Restricted mean [95\\% CI]'],rows,
 r'REML means and modified Hartung--Knapp intervals compare the same response categories. The restriction requires ten schools in each category. Within-system estimates and category counts are in the aggregate export.')
(RESULT/'restricted_synthesis.json').write_text(json.dumps(sensitivity,indent=2),encoding='utf8')
rows=[]
meta_results=[]
shortage_rates=D[D.variable.eq('shortage')].set_index('system').loc[ORDER,'estimate']
for o in OUTCOMES:
 for term in KEYS[3:]:
  fit=shortage_meta_regression([J['models'][c][o]['full']['terms'][term] for c in ORDER],shortage_rates)
  null_variance=J['synthesis'][o]['full'][term]['tau2']
  variance_reduction=1-fit['tau2']/null_variance if null_variance>0 else None
  meta_results.append(dict(outcome=o,term=term,tau2_null=null_variance,
                           r2_meta=variance_reduction,**fit))
for fit,q in zip(meta_results,multipletests([r['p'] for r in meta_results],method='fdr_bh')[1]):
 fit['q']=float(q)
 rows.append([outcome_name(fit['outcome']),LABELS[fit['term']],ci(fit),
  number(fit['tau2_null'],5),number(fit['tau2'],5),number(100*fit['r2_meta'],1) if fit['r2_meta'] is not None else '--',probability(fit['q'])])
tab('meta_regression.tex','Exploratory meta-regression on reported shortage prevalence','metaregression','lp{3.2cm}rrrrr',
 ['Outcome','Resource','Slope [95\\% CI]','Null variance','Residual variance',r'$R^2_{\mathrm{meta}}$ \%','BH $q$'],rows,
 r'Each row uses 49 systems and represents a 10-percentage-point increase in the weighted principal shortage rate. Variances are REML estimates. Intervals use modified Hartung--Knapp inference with $K-2$ degrees of freedom. $R^2_{\mathrm{meta}}$ is the proportional reduction in estimated between-system variance. Six tests enter a separate BH family.')
pd.DataFrame(meta_results).to_csv(RESULT/'shortage_meta_regression.csv',index=False)
# Focal illustrations accompany, rather than determine, the full-coverage synthesis.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
fig,axes=plt.subplots(1,3,figsize=(10,4.7),sharey=True)
display=J['focal']
for ax,key,title in zip(axes,['support','shortage','assessment'],['Frequent principal support','Substantial tool shortage','Frequent digital assessment']):
 for i,c in enumerate(display):
  row=D[D.system.eq(c)&D.variable.eq(key)].iloc[0]
  ax.errorbar(row.estimate*100,i,xerr=row.se*196,fmt='D' if c=='VNM' else 'o',
              color='#176379' if c=='VNM' else '#596d76',capsize=2)
 bench=D[D.system.eq('OECD27')&D.variable.eq(key)].iloc[0]
 ax.axvline(bench.estimate*100,color='#a46d30',ls='--')
 ax.set(xlim=(0,100),title=title,xlabel='Weighted percentage',yticks=range(len(display)),
        yticklabels=[J['names'][c] for c in display])
 ax.grid(axis='x',alpha=.15)
axes[0].invert_yaxis();fig.tight_layout()
fig.savefig(DEST/'international_profiles.pdf',bbox_inches='tight');plt.close(fig)
for kind,file in [('school','international_coefficients.pdf'),('teacher','within_school_comparison.pdf')]:
 terms=KEYS[:3] if kind=='school' else KEYS[3:]
 fig,axes=plt.subplots(2,3,figsize=(10,7.5),sharex=True,sharey=True)
 endpoints=[]
 for row,o in enumerate(OUTCOMES):
  for ax,k in zip(axes[row],terms):
   for i,c in enumerate(FOCAL):
    for model,offset,color,marker in ([('basic',-.12,'#8b969c','s'),('full',.12,'#176379','o')] if kind=='school' else [('full',-.12,'#8b969c','s'),('school_fe',.12,'#176379','o')]):
     v=J['models'][c][o][model]['terms'].get(k)
     if v:
      ax.errorbar(v['estimate'],i+offset,xerr=1.96*v['se'],fmt='D' if c=='VNM' else marker,
                  color=color,capsize=2)
      endpoints.extend([v['estimate']-1.96*v['se'],v['estimate']+1.96*v['se']])
   ax.axvline(0,color='#999999',lw=.8)
   ax.set(title=outcome_name(o)+' — '+LABELS[k],yticks=range(len(FOCAL)),
          yticklabels=[J['names'][c] for c in FOCAL],xlabel='Outcome SD units')
   ax.grid(axis='x',alpha=.12)
 limits=(min(-.55,min(endpoints)-.03) if kind=='school' else min(endpoints)-.03,max(endpoints)+.03)
 for ax in axes.flat:ax.set_xlim(limits)
 axes[0,0].invert_yaxis()
 labels=['Basic adjustment','Full adjustment'] if kind=='school' else ['Full adjustment','School fixed effects']
 fig.legend([Line2D([],[],color='#8b969c',marker='s'),Line2D([],[],color='#176379',marker='o')],
            labels,loc='upper center',ncol=2,frameon=False)
 fig.tight_layout(rect=(0,0,1,.94));fig.savefig(DEST/file,bbox_inches='tight');plt.close(fig)

# Condensed supplement and conceptual exhibit use the existing estimates.
summary_rows=[]
for outcome in OUTCOMES:
 for term in KEYS[3:]:
  estimates=[J['models'][system][outcome]['school_fe']['terms'][term]['estimate'] for system in ORDER]
  vietnam=J['models']['VNM'][outcome]
  summary_rows.append([outcome_name(outcome),LABELS[term],f'{sum(b>0 for b in estimates)}/{len(estimates)}',
                       f'[{number(min(estimates))}, {number(max(estimates))}]',
                       ci(vietnam['full']['terms'][term]),ci(vietnam['school_fe']['terms'][term])])
tab('concise_fe.tex','Within-school associations and the Viet Nam comparison','compactfe','lp{3.3cm}rrrr',
    ['Outcome','Professional resource','Positive','FE range','Viet Nam full','Viet Nam FE'],summary_rows,
    r'Ranges and sign counts describe the 49 primary systems. Viet Nam intervals use 100 Fay replicates. Complete estimates appear in Detailed appendix Table S11.')
summary_rows=[]
for outcome in OUTCOMES:
 for term in KEYS:
  changes={c:J['ipw'][c]['models'][outcome]['terms'][term]['estimate']-
             J['models'][c][outcome]['full']['terms'][term]['estimate'] for c in ORDER}
  most_changed=max(changes,key=lambda c:abs(changes[c]))
  summary_rows.append([outcome_name(outcome),LABELS[term],number(np.median(np.abs(list(changes.values())))),
                       number(abs(changes[most_changed])),J['names'][most_changed],number(changes['VNM'])])
tab('concise_ipw.tex','Changes after retention reweighting','compactipw','lp{3cm}rrlr',
    ['Outcome','Predictor','Median absolute','Max absolute','System at max.','Viet Nam change'],summary_rows,
    r'Each change is the retention-weighted coefficient minus the full-model coefficient on the same complete records. Detailed appendix Tables S4 and S14 give system estimates.')

from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(9.1,5.2))
ax.set(xlim=(0,1),ylim=(0,1))
ax.axis('off')
def framework_box(x,y,w,h,title,description,edge,fill):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.009,rounding_size=.015',
                             facecolor=fill,edgecolor=edge,linewidth=1.15))
 ax.text(x+.014,y+h-.036,title,fontsize=10.0,fontweight='bold',color=edge,va='top')
 ax.text(x+.014,y+h-.101,description,fontsize=8.6,color='#24343d',va='top',linespacing=1.42)
ink='#526773'
ax.plot([.61,.715],[.44,.44],color=ink,lw=1.5,zorder=0)
ax.text(.6625,.401,'H1',ha='center',va='top',fontsize=9,color=ink)
ax.plot([.175,.175,.65],[.55,.606,.606],color='#8b581f',linestyle='--',lw=1.25)
ax.annotate('', xy=(.65,.44), xytext=(.65,.606),
            arrowprops=dict(arrowstyle='-|>',color='#8b581f',linestyle='--',lw=1.25,
                            shrinkA=0,shrinkB=0))
ax.text(.406,.627,'H3  School shortage status',ha='center',va='bottom',fontsize=8.6,color='#8b581f')
ax.annotate('', xy=(.683,.44), xytext=(.683,.75),
            arrowprops=dict(arrowstyle='-|>',color='#594726',linestyle='--',lw=1.25,
                            shrinkA=0,shrinkB=0))
ax.text(.697,.657,'Exploratory',ha='left',va='center',fontsize=8.4,color='#594726')
ax.plot([.175,.175,.837,.837],[.28,.23,.23,.28],color=ink,lw=1.25,zorder=0)
ax.text(.51,.237,'H2  School-report association',ha='center',va='bottom',fontsize=8.6,color=ink)
framework_box(.04,.75,.92,.18,'System context',
  'Prevalence of principal-reported shortages\nExploratory meta-regression of slopes across systems','#594726','#f8f3e7')
framework_box(.04,.28,.27,.27,'School conditions',
  'Principal reports\nTool shortages, digital support\nand instructional leadership','#1e5368','#edf5f8')
framework_box(.35,.28,.26,.27,'Professional resources',
  'Teacher reports\nCollaboration, digital efficacy,\nprofessional learning and\nteacher leadership','#226251','#eef7f2')
framework_box(.715,.28,.245,.27,'Digital teaching',
  'Teacher reports\nWhole-class instruction\nIndividualised instruction\nand assessment','#1e5368','#edf5f8')
ax.text(.04,.162,'H1  Professional resources and practice, including within the same school',fontsize=9.0,color='#24343d')
ax.text(.04,.109,'H2  School-report associations before and after adjustment for teacher resources',fontsize=9.0,color='#24343d')
ax.text(.04,.056,'H3  Differences in professional-resource slopes by school shortage status',fontsize=9.0,color='#24343d')
fig.savefig(DEST/'conceptual_framework.pdf',bbox_inches='tight',pad_inches=.12)
plt.close(fig)

print('Rendered the current comparison and supplementary analyses.')
