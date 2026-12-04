"""Verify key output identities and Viet Nam FE against explicit school indicators."""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from analyse_international import BASE,OUT,read_data,valid,standardized

def main(data_dir):
 j=json.loads((OUT/'international_results.json').read_text(encoding='utf8'))
 f=pd.read_csv(OUT/'sample_flow.csv');f=f[f.included]
 assert len(j['selected'])==49 and len(j['systems_available'])==53
 assert int(f.complete.sum())==99545 and int(f.schools.sum())==10142
 assert int(f.fe_teachers.sum())==99413 and int(f.fe_schools.sum())==10010
 assert j['fdr_families']=={'primary':588,'moderation':196,'moderation_fe':196}
 root=data_dir
 fields=['CNTRY','IDSCHOOL','TCHWGT','T4DRTWCI','T4DRTIIA','T4TLEAD','T4COLES','T4SEDRT','T4TYEXPTT','TT4G48A','TT4G21E']
 t=read_data(root,'teachers',fields);t=t[t.CNTRY.eq('VNM')].copy()
 p=read_data(root,'principals',['CNTRY','IDSCHOOL','TC4G28A','TC4G40E','T4PLEADS','TC4G13','T4SCHLOC'])
 d=t.merge(p[p.CNTRY.eq('VNM')],on=['CNTRY','IDSCHOOL'],validate='many_to_one',how='left')
 for field in ['T4DRTWCI','T4DRTIIA','T4TLEAD','T4COLES','T4SEDRT','T4PLEADS']:d[field]=d[field].where(d[field].between(0,100))
 for field,allowed in [('T4TYEXPTT',[1,2,3,4]),('TT4G48A',list(range(1,13))),('TT4G21E',[1,2]),('TC4G28A',[1,2,3,4]),('TC4G40E',[1,2,3,4]),('TC4G13',[1,2]),('T4SCHLOC',[1,2,3])]:d[field]=valid(d[field],allowed)
 d=d.dropna();assert len(d)==2842 and d.IDSCHOOL.nunique()==200
 w=d.TCHWGT.to_numpy()
 x=pd.concat([pd.get_dummies(d.IDSCHOOL,prefix='school',dtype=float),
  pd.get_dummies(d.T4TYEXPTT,prefix='experience',drop_first=True,dtype=float),
  pd.get_dummies(d.TT4G48A,prefix='subject',drop_first=True,dtype=float)],axis=1)
 x['pd']=d.TT4G21E.eq(1).astype(float)
 mapping={'teacher_leadership':'T4TLEAD','collaboration':'T4COLES','efficacy':'T4SEDRT'}
 for name,source in mapping.items():x[name]=standardized(d[source].to_numpy(),w)
 report={'systems':49,'teachers':99545,'schools':10142,'test_families':j['fdr_families'],'explicit_school_indicator_check':{}}
 for outcome in ['T4DRTWCI','T4DRTIIA']:
  y=standardized(d[outcome].to_numpy(),w)
  fit=sm.WLS(y,x,weights=w).fit()
  assert j['models']['VNM'][outcome]['school_fe']['r2'] is None
  assert fit.rsquared>=j['models']['VNM'][outcome]['full']['r2']
  interaction_design=x.assign(
      shortage_x_collaboration=d.TC4G40E.ge(3)*x.collaboration,
      shortage_x_efficacy=d.TC4G40E.ge(3)*x.efficacy)
  interaction_fit=sm.WLS(y,interaction_design,weights=w).fit()
  interaction_errors={}
  for term in ['shortage_x_collaboration','shortage_x_efficacy']:
   result=j['models']['VNM'][outcome]['moderation_fe']['terms'][term]['estimate']
   interaction_errors[term]=abs(float(interaction_fit.params[term])-result)
   assert interaction_errors[term]<1e-10
  errors={name:abs(float(fit.params[name])-j['models']['VNM'][outcome]['school_fe']['terms'][name]['estimate']) for name in mapping}
  assert max(errors.values())<1e-10,errors
  weights=pd.Series(w,index=d.index)
  school_mean=(pd.Series(w*y,index=d.index).groupby(d.IDSCHOOL).transform('sum')
               /weights.groupby(d.IDSCHOOL).transform('sum'))
  within=1-np.sum(w*np.square(fit.resid))/np.sum(w*np.square(y-school_mean))
  np.testing.assert_allclose(within,j['models']['VNM'][outcome]['school_fe']['r2_within'],atol=1e-10)
  report['explicit_school_indicator_check'][outcome]=dict(
      coefficient_differences=errors,interaction_differences=interaction_errors,
      school_indicator_total_r2=float(fit.rsquared),within_r2=float(within))
 for c in j['selected']:
  for o in ['T4DRTWCI','T4DRTIIA']:
   for k in ['collaboration','efficacy']:
    assert j['models'][c][o]['full']['terms'][k]['estimate']>0
    assert j['models'][c][o]['school_fe']['terms'][k]['estimate']>0
 for filename in ['country_descriptives.csv', 'sample_flow.csv', 'shortage_meta_regression.csv']:
  expected=pd.read_csv(BASE/'reference'/filename)
  actual=pd.read_csv(OUT/filename)
  pd.testing.assert_frame_equal(actual,expected,check_dtype=False,rtol=1e-4,atol=1e-7)
 report['matched_reference_outputs']=['country_descriptives.csv','sample_flow.csv','shortage_meta_regression.csv']
 (OUT/'validation_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
 print(json.dumps(report,indent=2))
if __name__ == '__main__':
 import argparse
 from pathlib import Path

 parser = argparse.ArgumentParser()
 parser.add_argument('--data', type=Path, default=BASE / 'data')
 main(parser.parse_args().data)
