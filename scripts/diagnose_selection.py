"""Observed complete-case selection profiles, separating questionnaire rotation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from analyse_international import BASE,OUT,read_data,valid,binary

def main(data_dir):
 root=data_dir
 tc=['CNTRY','IDSCHOOL','TCHWGT','TT4G48A','T4TYEXPTT','T4TAGEGR','TT4G21E',
     'T4DRTWCI','T4DRTIIA','T4TLEAD','T4COLES','T4SEDRT',*[f'TT4G52{c}' for c in 'ABCDEFGHIJK']]
 t=read_data(root,'teachers',tc)
 p=read_data(root,'principals',['CNTRY','IDSCHOOL','TC4G28A','TC4G40E','T4PLEADS','T4SCHLOC','TC4G13'])
 d=t.merge(p,on=['CNTRY','IDSCHOOL'],how='left',validate='many_to_one')
 j=json.loads((OUT/'international_results.json').read_text(encoding='utf8'))
 rows=[]
 definitions={'Subject':('TT4G48A',list(range(1,13))), 'Experience':('T4TYEXPTT',[1,2,3,4]),
  'Age':('T4TAGEGR',list(range(1,7))),'Digital PL':('TT4G21E',[1,2]),
  'Location':('T4SCHLOC',[1,2,3]),'Management':('TC4G13',[1,2])}
 for c in j['selected']:
  z=d[d.CNTRY.eq(c)].copy()
  z=z[~z[[f'TT4G52{x}' for x in 'ABCDEFGHIJK']].eq(8).all(axis=1)].copy()
  clean={}
  for name,(field,allowed) in definitions.items():clean[field]=valid(z[field],allowed)
  clean['TC4G28A']=valid(z.TC4G28A,[1,2,3,4]);clean['TC4G40E']=valid(z.TC4G40E,[1,2,3,4])
  for field in ['T4DRTWCI','T4DRTIIA','T4TLEAD','T4COLES','T4SEDRT','T4PLEADS']:
   clean[field]=z[field].where(z[field].between(0,100))
  common=[field for field in clean if field!='T4TAGEGR']
  for field in ['T4SCHLOC','TC4G13']:
   if clean[field].notna().sum()==0:common.remove(field)
  mask=pd.DataFrame(clean)[common].notna().all(axis=1)
  assert mask.sum()==j['models'][c]['T4DRTWCI']['full']['n'],(c,mask.sum())
  for name,(field,allowed) in definitions.items():
   values=clean[field].fillna(-1)
   if clean[field].notna().sum()==0:continue
   for category in sorted(values.unique()):
    indicator=values.eq(category)
    proportions=[]
    for group in [mask,~mask]:
     proportions.append(float(np.average(indicator[group],weights=z.loc[group,'TCHWGT'])))
    a,b=proportions;den=np.sqrt((a*(1-a)+b*(1-b))/2)
    smd=(a-b)/den if den>0 else 0.
    rows.append(dict(system=c,variable=name,category='Missing' if category==-1 else str(int(category)),
      retained_n=int(mask.sum()),excluded_n=int((~mask).sum()),retained=a,excluded=b,smd=smd))
 result=pd.DataFrame(rows);result.to_csv(OUT/'selection_profiles.csv',index=False)
 dest=BASE/'outputs/assets'
 dest.mkdir(parents=True, exist_ok=True)
 bs=chr(92)
 def table(name,caption,label,spec,headers,body,note):
  lines=[r'{@small@setlength{@tabcolsep}{3pt}',r'@begin{longtable}{'+spec+'}',r'@caption{'+caption+r'}@label{tab:'+label+r'}@@',r'@toprule',' & '.join(headers)+r'@@@midrule',r'@endfirsthead',r'@toprule',' & '.join(headers)+r'@@@midrule',r'@endhead']
  lines+=[' & '.join(row)+r'@@' for row in body]
  lines += [r'@bottomrule@end{longtable}',r'@par@footnotesize '+note,'}']
  (dest/name).write_text('\n'.join(lines).replace('@',bs),encoding='utf8')
 body=[]
 for c in j['selected']:
  group=result[result.system.eq(c)];first=group.iloc[0]
  body.append([j['names'][c],str(first.retained_n),str(first.excluded_n)]+[
   f'{group[group.variable.eq(v)].smd.abs().max():.3f}' if (group.variable.eq(v)).any() else '--'
   for v in definitions])
 table('selection_summary.tex','Observed retained/excluded background differences','selectionsummary','lrrrrrrrr',
  ['System','Retained','Excluded',*definitions],body,
  'Each variable cell is the largest absolute binary-category standardised difference, including an explicit missing category. Comparisons are restricted to teachers given the practice block and use final teacher weights. These descriptive differences do not establish ignorable selection. Entirely unavailable variables are marked --.')
 body=[]
 for r in result[result.system.eq('VNM')].itertuples():
  body.append([r.variable,r.category,f'{100*r.retained:.1f}',f'{100*r.excluded:.1f}',f'{r.smd:.3f}'])
 table('selection_vietnam.tex','Viet Nam: complete-case and excluded teachers given the practice block','selectionvietnam','llrrr',
  ['Variable','Code','Retained %','Excluded %','SMD'],body,
  'Unweighted group sizes are 2,842 retained and 58 excluded; displayed percentages use final teacher weights. Codes follow the public-use definitions: digital PL 1=yes/2=no; management 1=public/2=private; location 1=rural/2=town/3=city. Other codes retain the OECD category order. Missing includes invalid or unavailable values. SMD is signed retained minus excluded, divided by the square root of the mean binary variance.')
 # Escape percent signs in generated headers.
 for filename in ['selection_summary.tex','selection_vietnam.tex']:
  path=dest/filename
  if path.exists():path.write_text(path.read_text(encoding='utf8').replace('%',bs+'%'),encoding='utf8')
 print('Selection profiles:',len(result),'rows')
if __name__ == '__main__':
 import argparse
 from pathlib import Path

 parser = argparse.ArgumentParser()
 parser.add_argument('--data', type=Path, default=BASE / 'data')
 main(parser.parse_args().data)
