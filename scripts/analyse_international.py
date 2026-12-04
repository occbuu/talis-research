"""Cross-system TALIS 2024 analysis. Run from any directory with Python."""
from pathlib import Path
import argparse
import json
import zipfile
import warnings
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm, t as student_t
from scipy.optimize import minimize_scalar, minimize
from statsmodels.stats.multitest import multipletests

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'outputs'
OUT.mkdir(exist_ok=True)
SELECTED = ['VNM','SGP','KOR','JPN','CSH','KAZ','UZB','BRA','CHL','COL','ZAF','MAR']
NAMES = dict(zip(SELECTED, ['Viet Nam','Singapore','Korea','Japan','Shanghai (China)',
    'Kazakhstan','Uzbekistan','Brazil','Chile','Colombia','South Africa','Morocco']))
OECD27 = ['AUS','AUT','BEL','CHL','COL','CRI','CZE','DNK','ESP','EST','FIN','FRA',
          'HUN','ISL','ISR','ITA','JPN','KOR','LTU','LVA','POL','PRT','SVK','SVN','SWE','TUR','USA']
TR = [f'TRWGT{i}' for i in range(1,101)]
CR = [f'CRWGT{i}' for i in range(1,101)]
SCALES = ['T4DRTWCI','T4DRTIIA','T4SEDRT','T4TLEAD','T4COLES','T4INSTLE','T4RELEAD']
IMPORTANT = ['support','shortage','principal_instruction','teacher_leadership','collaboration','efficacy']

def read_data(root, kind, cols):
    filename = f'TALIS2024_{kind}_NoESE_CSV.zip'
    member = 'btgintt4.csv' if kind == 'teachers' else 'bcgintt4.csv'
    with zipfile.ZipFile(root / filename) as archive:
        with archive.open(member) as stream:
            frame = pd.read_csv(stream, sep=';', usecols=lambda c: c in cols, low_memory=False)
    missing = set(cols) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing columns in {member}: {missing}')
    return frame

def valid(s, allowed):
    return s.where(s.isin(allowed))

def binary(s, positives, allowed):
    return s.isin(positives).astype(float).where(s.isin(allowed))

def estimate(frame, variable, weight, reps):
    d = frame.dropna(subset=[variable, weight, *reps])
    if len(d) == 0:
        return dict(n=0, estimate=None, se=None)
    weights = d[[weight,*reps]].to_numpy(float)
    if np.any(weights.sum(axis=0) <= 0):
        raise ValueError('Empty weighted domain')
    draws = (d[variable].to_numpy()[:,None] * weights).sum(axis=0) / weights.sum(axis=0)
    return dict(n=len(d),estimate=float(draws[0]),se=float(2*np.sqrt(np.mean((draws[1:]-draws[0])**2))))

def standardized(values, w):
    mean = np.average(values, axis=0, weights=w)
    sd = np.sqrt(np.average((values-mean)**2, axis=0, weights=w))
    if np.any(sd < 1e-10):
        raise ValueError('Cannot standardize a constant variable')
    return (values-mean)/sd

def make_design(d, terms, w, continuous):
    columns = []
    for term in terms:
        if term in ['shortage_x_collaboration','shortage_x_efficacy']:
            variable = term.removeprefix('shortage_x_')
            value = standardized(d[variable].to_numpy(float),w) * d.shortage.to_numpy(float)
            columns.append(value)
            continue
        value = d[term].to_numpy(float)
        columns.append(standardized(value,w) if term in continuous else value)
    return np.column_stack(columns)

def solve_wls(x,y,w):
    root = np.sqrt(w)
    coefficient, _, rank, _ = np.linalg.lstsq(x*root[:,None], y*root, rcond=None)
    if rank != x.shape[1]:
        raise ValueError('Rank-deficient regression')
    return coefficient

def demean_school(x,y,w,group):
    sums = np.bincount(group, weights=w)
    means_x = np.array([np.bincount(group, weights=w*x[:,k])/sums for k in range(x.shape[1])]).T
    means_y = np.bincount(group, weights=w*y)/sums
    return x-means_x[group],y-means_y[group]


def leave_one_out_context(target, source, weight):
    """Compute peer means from all observed teachers, excluding the target record."""
    result = target.copy()
    for variable in ['teacher_leadership', 'collaboration']:
        observed = source.dropna(subset=[variable, weight])
        grouped = observed.assign(
            weighted_value=observed[variable] * observed[weight]
        ).groupby('IDSCHOOL', sort=False).agg(
            total_weight=(weight, 'sum'),
            total_value=('weighted_value', 'sum')
        )
        totals = grouped.reindex(target.IDSCHOOL)
        own_weight = target[weight].to_numpy(float)
        denominator = totals.total_weight.to_numpy() - own_weight
        numerator = totals.total_value.to_numpy() - own_weight * target[variable].to_numpy()
        result['peer_' + variable] = np.divide(
            numerator, denominator, out=np.full(len(target), np.nan),
            where=denominator > 1e-10
        )
    return result

def null_model_icc(data, outcome):
    """Unweighted intercept-only REML ICC; a model-based clustering diagnostic."""
    y = data[outcome].to_numpy(float)
    y = y - y.mean()
    group = pd.factorize(data.IDSCHOOL)[0]
    sizes = np.bincount(group).astype(float)
    sums = np.bincount(group, weights=y)
    squares = float(y @ y)
    n = len(y)
    def objective(ratio):
        denominator = 1 + ratio * sizes
        information = np.sum(sizes / denominator)
        residual = squares - np.sum(ratio * sums**2 / denominator)
        residual -= np.sum(sums / denominator)**2 / information
        return ((n-1) * np.log(residual/(n-1))
                + np.log(denominator).sum() + np.log(information))
    optimum = minimize_scalar(objective, bounds=(0, 1000), method='bounded',
                              options={'xatol': 1e-10})
    if not optimum.success:
        raise ValueError('Null REML optimisation failed')
    ratio = float(optimum.x) if optimum.fun < objective(0) else 0.0
    icc = ratio/(1+ratio)
    # One independent mixed-model check per outcome verifies the profile likelihood.
    if data.CNTRY.iloc[0] == 'VNM':
        import statsmodels.api as sm
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fit = sm.MixedLM(y, np.ones((n,1)), groups=group).fit(
                reml=True, method='powell', disp=False)
        reference = float(fit.cov_re[0,0] / (fit.cov_re[0,0] + fit.scale))
        np.testing.assert_allclose(icc, reference, atol=2e-5, rtol=1e-4)
    return dict(icc=float(icc), n=n, schools=len(sizes),
                method='Unweighted intercept-only REML')



def fit_linear(d, outcome, terms, continuous, fixed_effect=False, context_source=None,
               category_contrasts=None):
    terms = [term for term in terms if term.startswith('shortage_x_') or d[term].nunique()>1]
    group = pd.factorize(d.IDSCHOOL)[0]
    sizes = np.bincount(group)
    contributes = sizes[group]>1 if fixed_effect else np.ones(len(d),dtype=bool)
    draws=[];contrast_draws={}
    for weight in ['TCHWGT',*TR]:
        w=d[weight].to_numpy(float)
        design_data=leave_one_out_context(d,context_source,weight) if context_source is not None else d
        x=make_design(design_data,terms,w,continuous)
        y=standardized(d[outcome].to_numpy(float),w)
        if fixed_effect:
            x,y=demean_school(x,y,w,group)
        else:
            x=np.column_stack([np.ones(len(d)),x])
        coefficients=solve_wls(x[contributes],y[contributes],w[contributes])
        draws.append(coefficients)
        if category_contrasts:
            coefficient_names=['intercept',*terms]
            for name,field in category_contrasts.items():
                scores=d[field].to_numpy(int)
                if not ((scores<3).any() and (scores>=3).any()):
                    continue
                effects=np.zeros(len(d))
                for category in sorted(np.unique(scores)):
                    term=f'{name}_cat{category}'
                    if term in terms:
                        effects[scores==category]=coefficients[coefficient_names.index(term)]
                contrast=(np.average(effects[scores>=3],weights=w[scores>=3])
                          -np.average(effects[scores<3],weights=w[scores<3]))
                contrast_draws.setdefault(name,[]).append(contrast)
                if {2,3}.issubset(scores):
                    fixed = effects[scores==3][0] - effects[scores==2][0]
                    contrast_draws.setdefault(name+'_3_vs_2',[]).append(fixed)
    draws=np.asarray(draws)
    names=terms if fixed_effect else ['intercept',*terms]
    records={}
    for k,name in enumerate(names):
        b=float(draws[0,k]);se=float(2*np.sqrt(np.mean((draws[1:,k]-b)**2)))
        records[name]=dict(estimate=b,se=se,p=float(2*norm.sf(abs(b/se))))
    for name,values in contrast_draws.items():
        b=float(values[0]);se=float(2*np.sqrt(np.mean((np.asarray(values[1:])-b)**2)))
        records[name]=dict(estimate=b,se=se,p=float(2*norm.sf(abs(b/se))))
    w=d.TCHWGT.to_numpy(float)
    dd=leave_one_out_context(d,context_source,'TCHWGT') if context_source is not None else d
    x=make_design(dd,terms,w,continuous)
    y=standardized(d[outcome].to_numpy(float),w)
    if fixed_effect:x,y=demean_school(x,y,w,group)
    else:x=np.column_stack([np.ones(len(d)),x])
    fitted=x@draws[0]
    r2=float(1-np.sum(w[contributes]*(y[contributes]-fitted[contributes])**2)
             /np.sum(w[contributes]*(y[contributes]-np.average(y[contributes],weights=w[contributes]))**2))
    if not fixed_effect:
        import statsmodels.api as sm
        np.testing.assert_allclose(draws[0],sm.WLS(y,x,weights=w).fit().params,atol=1e-8,rtol=1e-6)
        wy,fy=demean_school(fitted[:,None],y,w,group)
        wy=wy[:,0]
        group_weights=np.bincount(group,weights=w)
        y_mean=np.bincount(group,weights=w*y)/group_weights
        f_mean=np.bincount(group,weights=w*fitted)/group_weights
        between=float(1-np.sum(group_weights*(y_mean-f_mean)**2)
                      /np.sum(group_weights*(y_mean-np.average(y,weights=w))**2))
        within=float(1-np.sum(w*(fy-wy)**2)/np.sum(w*fy**2))
    else:
        between=None;within=r2
    return dict(n=int(contributes.sum()),schools=int(np.unique(group[contributes]).size),
                reference_n=len(d),terms=records,r2=None if fixed_effect else r2,r2_between=between,r2_within=within)

def category_terms(d,field,prefix):
    levels=sorted(d[field].dropna().unique())
    names=[]
    for level in levels[1:]:
        name=f'{prefix}_cat{int(level)}'
        d[name]=d[field].eq(level).astype(float)
        names.append(name)
    return names

def random_synthesis(records):
    b=np.array([r['estimate'] for r in records]);v=np.array([r['se']**2 for r in records])
    k=len(b)
    if k<3:return None
    def objective(tau):
        weights=1/(v+tau)
        mean=np.average(b,weights=weights)
        return .5*(np.log(v+tau).sum()+np.log(weights.sum())+np.sum(weights*(b-mean)**2))
    fit=minimize_scalar(objective,bounds=(0,max(1,float(np.var(b)*10))),method='bounded')
    tau=float(fit.x) if fit.fun<objective(0) else 0.
    weights=1/(v+tau)
    mean=float(np.average(b,weights=weights))
    correction=max(1.,float(np.sum(weights*(b-mean)**2)/(k-1)))
    se=float(np.sqrt(correction/weights.sum()))
    critical=float(student_t.ppf(.975,k-1))
    prediction=float(student_t.ppf(.975,k-2)*np.sqrt(tau+se**2))
    fixed=float(np.average(b,weights=1/v))
    q=float(np.sum((b-fixed)**2/v))
    return dict(systems=k,mean=mean,se=se,lower=mean-critical*se,upper=mean+critical*se,
                prediction_lower=mean-prediction,prediction_upper=mean+prediction,
                tau2=tau,Q=q,I2=max(0.,(q-k+1)/q) if q>0 else 0.,
                minimum=float(b.min()),maximum=float(b.max()),
                positive=int((b>0).sum()),
                fdr_positive=sum(r['estimate']>0 and r.get('q',1)<.05 for r in records),
                fdr_negative=sum(r['estimate']<0 and r.get('q',1)<.05 for r in records))

def shortage_meta_regression(records, shortage_rates):
    """Exploratory single-moderator REML, per ten percentage points."""
    estimates=np.array([row['estimate'] for row in records])
    variances=np.array([row['se']**2 for row in records])
    rate=np.asarray(shortage_rates)
    design=np.column_stack([np.ones(len(rate)),(rate-rate.mean())*10])
    df=len(rate)-2
    def profile(tau2):
        weights=1/(variances+tau2)
        information=design.T@(design*weights[:,None])
        coefficient=np.linalg.solve(information,design.T@(weights*estimates))
        residual=estimates-design@coefficient
        weighted_sse=np.sum(weights*residual**2)
        restricted_nll=.5*(np.log(variances+tau2).sum()+np.linalg.slogdet(information)[1]+weighted_sse)
        return restricted_nll,coefficient,information,weighted_sse
    result=minimize_scalar(lambda variance:profile(variance)[0],bounds=(0,max(1.,10*np.var(estimates))),method='bounded')
    if not result.success:
        raise ArithmeticError('REML meta-regression failed')
    tau2=float(result.x) if result.fun<profile(0)[0] else 0.
    _,coef,info,sse=profile(tau2)
    se=float(np.sqrt(max(1.,sse/df)*np.linalg.inv(info)[1,1]))
    slope=float(coef[1])
    delta=float(student_t.ppf(.975,df))*se
    return dict(estimate=slope,se=se,lower=slope-delta,upper=slope+delta,
                p=float(2*student_t.sf(abs(slope/se),df)),tau2=tau2,systems=len(rate))


def retention_weights(eligible,retained):
    fields=['TT4G48A','T4TYEXPTT','T4TAGEGR','TT4G21E']
    pieces=[]
    for field in fields:
        categorical=eligible[field].fillna(-1).astype(int)
        pieces.append(pd.get_dummies(categorical,prefix=field,drop_first=True,dtype=float))
    x=np.column_stack([np.ones(len(eligible)),pd.concat(pieces,axis=1).to_numpy()])
    y=eligible.index.isin(retained.index).astype(float)
    result=retained.copy();start=np.zeros(x.shape[1]);clipped=0
    for weight in ['TCHWGT',*TR]:
        w=eligible[weight].to_numpy(float);w=w/w.mean()
        if y.min()==y.max():
            probability=np.ones(len(eligible))
        else:
            def objective(b):
                eta=x@b
                value=np.sum(w*(np.logaddexp(0,eta)-y*eta))+.005*np.sum(b[1:]**2)
                gradient=x.T@(w*(expit(eta)-y))
                gradient[1:]+=.01*b[1:]
                return value,gradient
            fitted=minimize(objective,start,jac=True,method='L-BFGS-B',
                            options={'maxiter':400,'ftol':1e-11})
            if not fitted.success:
                raise ValueError('Retention model failed: '+str(fitted.message))
            start=fitted.x
            probability=expit(x@start)
        if weight=='TCHWGT':clipped=float(np.mean(probability<.05))
        probability=np.maximum(probability,.05)
        lookup=pd.Series(probability,index=eligible.index).reindex(retained.index).to_numpy()
        stabilizer=np.average(y,weights=w)
        result[weight]=retained[weight].to_numpy()*stabilizer/lookup
    final=result.TCHWGT.to_numpy()
    return result,dict(eligible=len(eligible),retained=len(retained),
        probability_floor=.05,clipped_fraction=clipped,
        effective_n=float(final.sum()**2/np.sum(final**2)),
        max_multiplier=float(np.max(final/retained.TCHWGT.to_numpy())))

def fit_logit(d, terms, continuous):
    terms = [term for term in terms if d[term].nunique()>1]
    draws=[]
    logit_draws=[]
    for weight in ['TCHWGT',*TR]:
        w=d[weight].to_numpy(float)
        w=w/w.mean()
        x=np.column_stack([np.ones(len(d)),make_design(d,terms,w,continuous)])
        y=d.ai.to_numpy(float)
        coefficient=np.zeros(x.shape[1])
        for iteration in range(80):
            probability=expit(x@coefficient)
            gradient=x.T@(w*(y-probability))
            information=x.T@((w*probability*(1-probability))[:,None]*x)
            delta=np.linalg.solve(information,gradient)
            # Backtracking guards against an overshoot in sparse binary cells.
            old=np.sum(w*(y*(x@coefficient)-np.logaddexp(0,x@coefficient)))
            step=1.0
            while step>1e-7:
                candidate=coefficient+step*delta
                eta=x@candidate
                if np.sum(w*(y*eta-np.logaddexp(0,eta)))>=old-1e-8:
                    break
                step*=.5
            coefficient=candidate
            if np.max(np.abs(step*delta))<1e-8:
                break
        else:
            raise ValueError('Logistic model failed to converge')
        if weight == 'TCHWGT':
            import statsmodels.api as sm
            independent = sm.GLM(y, x, family=sm.families.Binomial(), freq_weights=w).fit()
            np.testing.assert_allclose(coefficient, independent.params, atol=1e-6, rtol=1e-6)
        logit_draws.append(coefficient.copy())
        probability=expit(x@coefficient)
        effects=[]
        for term in IMPORTANT:
            if term not in terms:
                continue
            k=terms.index(term)+1
            if term in ['support','shortage']:
                x0=x.copy();x1=x.copy()
                x0[:,k]=0;x1[:,k]=1
                effect=np.average(expit(x1@coefficient)-expit(x0@coefficient),weights=w)
            else:
                effect=np.average(probability*(1-probability)*coefficient[k],weights=w)
            effects.append(effect)
        draws.append(effects)
    draws=np.array(draws)
    keys=[term for term in IMPORTANT if term in terms]
    logit_draws = np.array(logit_draws)
    logit_terms = {}
    for k, term in enumerate(['intercept', *terms]):
        b = float(logit_draws[0,k])
        se = float(2*np.sqrt(np.mean((logit_draws[1:,k]-b)**2)))
        logit_terms[term] = dict(estimate=b,se=se,p=float(2*norm.sf(abs(b/se))))
    return dict(n=len(d),schools=int(d.IDSCHOOL.nunique()),terms={
        term:dict(estimate=float(draws[0,k]),se=float(2*np.sqrt(np.mean((draws[1:,k]-draws[0,k])**2))))
        for k,term in enumerate(keys)},logit_terms=logit_terms)


def controls(frame, include_subject=True):
    terms=['principal_instruction','private']
    for field,prefix in [('support_score','support'),('shortage_score','shortage'),
                         ('location','location'),('experience','experience')]:
        terms += category_terms(frame,field,prefix)
    if include_subject:
        terms += category_terms(frame,'subject','subject')
    return terms

def cluster_summary(frame):
    counts=frame.groupby('IDSCHOOL').size()
    return dict(teachers=len(frame),schools=len(counts),mean=float(counts.mean()),
                median=float(counts.median()),minimum=int(counts.min()),
                singleton_schools=int((counts==1).sum()),
                two_teacher_schools=int((counts==2).sum()),
                fe_teachers=int(counts[counts>1].sum()),fe_schools=int((counts>1).sum()),
                shortage_schools=int(frame.loc[frame.shortage.eq(1),'IDSCHOOL'].nunique()),
                no_shortage_schools=int(frame.loc[frame.shortage.eq(0),'IDSCHOOL'].nunique()))

def main(root):
    cols=['CNTRY','IDSCHOOL','IDTEACH','TCHWGT','T4TYEXPTT','T4TAGEGR','TT4G01',
          'TT4G21E','TT4G21G','TT4G24E','TT4G36','TT4G27M','TT4G48A',
          *SCALES,*[f'TT4G52{c}' for c in 'ABCDEFGHIJK'],*TR]
    t=read_data(root,'teachers',cols)
    p=read_data(root,'principals',['CNTRY','IDSCHOOL','SCHWGTC','TC4G28A','TC4G40E',
                                 'T4PLEADS','T4SCHLOC','TC4G13','TC4G21D',*CR])
    t=t[~t.CNTRY.isin(['BFL','BFR'])].copy()
    p=p[~p.CNTRY.isin(['BFL','BFR'])].copy()
    assert not p.duplicated(['CNTRY','IDSCHOOL']).any()
    assert not t.duplicated(['CNTRY','IDSCHOOL','IDTEACH']).any()
    for field in SCALES:t[field]=t[field].where(t[field].between(0,100))
    p['principal_instruction']=p.T4PLEADS.where(p.T4PLEADS.between(0,100))
    p['support_score']=valid(p.TC4G28A,[1,2,3,4])
    p['shortage_score']=valid(p.TC4G40E,[1,2,3,4])
    p['support']=binary(p.TC4G28A,[3,4],[1,2,3,4])
    p['shortage']=binary(p.TC4G40E,[3,4],[1,2,3,4])
    p['location']=valid(p.T4SCHLOC,[1,2,3])
    p['private']=binary(p.TC4G13,[2],[1,2])
    p['disadvantage']=valid(p.TC4G21D,list(range(1,8)))
    t['subject']=valid(t.TT4G48A,list(range(1,13)))
    t['experience']=valid(t.T4TYEXPTT,[1,2,3,4])
    t['novice']=binary(t.T4TYEXPTT,[1],[1,2,3,4])
    for name,column in [('ai','TT4G36'),('pd','TT4G21E'),('pd_ai','TT4G21G')]:
        t[name]=binary(t[column],[1],[1,2])
    t['need']=binary(t.TT4G24E,[3,4],[1,2,3,4])
    t['efficacy1']=valid(t.TT4G27M,[1,2,3,4])
    for name,column in [('teacher_leadership','T4TLEAD'),('collaboration','T4COLES'),('efficacy','T4SEDRT')]:
        t[name]=t[column]
    for name,column in [('presentation','TT4G52A'),('assessment','TT4G52I'),('self_monitoring','TT4G52J')]:
        t[name]=binary(t[column],[3,4],[1,2,3,4])
    descriptions=[]
    available=sorted(t.CNTRY.unique())
    for country in available:
        dt=t[t.CNTRY.eq(country)]
        dp=p[p.CNTRY.eq(country)].copy()
        joint=dp.dropna(subset=['support','shortage']).copy()
        joint['coexistence']=joint.support*joint.shortage
        for variable in ['support','shortage']:
            descriptions.append(dict(system=country,variable=variable,**estimate(dp,variable,'SCHWGTC',CR)))
        descriptions.append(dict(system=country,variable='coexistence',**estimate(joint,'coexistence','SCHWGTC',CR)))
        for variable in ['ai','pd','need','presentation','assessment','self_monitoring']:
            descriptions.append(dict(system=country,variable=variable,**estimate(dt,variable,'TCHWGT',TR)))
    descriptive=pd.DataFrame(descriptions)
    for variable in descriptive.variable.unique():
        group=descriptive[descriptive.system.isin(OECD27)&descriptive.variable.eq(variable)].dropna()
        assert len(group)==27
        descriptive=pd.concat([descriptive,pd.DataFrame([dict(system='OECD27',variable=variable,n=27,
            estimate=group.estimate.mean(),se=np.sqrt((group.se**2).sum())/27)])],ignore_index=True)
    descriptive.to_csv(OUT/'country_descriptives.csv',index=False)
    data=t.merge(p[['CNTRY','IDSCHOOL','support','shortage','support_score','shortage_score',
                    'principal_instruction','location','private','disadvantage']],
                 on=['CNTRY','IDSCHOOL'],how='left',validate='many_to_one',indicator=True)
    names={**NAMES,**{
        'ALB':'Albania','ARE':'United Arab Emirates','AUS':'Australia','AUT':'Austria',
        'AZE':'Azerbaijan','BEL':'Belgium','BGR':'Bulgaria','BHR':'Bahrain',
        'CAB':'Alberta (Canada)','CRI':'Costa Rica','CYP':'Cyprus','CZE':'Czechia',
        'DNK':'Denmark','ESP':'Spain','EST':'Estonia','FIN':'Finland','FRA':'France',
        'HRV':'Croatia','HUN':'Hungary','ISL':'Iceland','ISR':'Israel','ITA':'Italy',
        'LTU':'Lithuania','LVA':'Latvia','MKD':'North Macedonia','MLT':'Malta',
        'MNE':'Montenegro','NLD':'Netherlands','NOR':'Norway','NZL':'New Zealand',
        'POL':'Poland','PRT':'Portugal','ROU':'Romania','SAU':'Saudi Arabia',
        'SRB':'Serbia','SVK':'Slovak Republic','SVN':'Slovenia','SWE':'Sweden',
        'TUR':'Türkiye','USA':'United States','XKX':'Kosovo'}}
    models={};flow=[];clustering={};context={};ipw={};gender={};eligible_systems=[]
    comparison={'support':'support_score','shortage':'shortage_score'}
    continuous=['principal_instruction','teacher_leadership','collaboration','efficacy']
    teacher_terms=['teacher_leadership','collaboration','efficacy']
    for country in available:
        print('Analysing',country,flush=True)
        dc=data[data.CNTRY.eq(country)].copy()
        no_block=dc[[f'TT4G52{c}' for c in 'ABCDEFGHIJK']].eq(8).all(axis=1)
        gender[country]=dict(total=len(dc),valid=int(dc.TT4G01.isin([1,2,3]).sum()))
        omitted=[]
        for field in ['location','private']:
            if dc[field].notna().sum()==0:
                dc[field]=0.
                omitted.append(field)
        common_fields=['T4DRTWCI','T4DRTIIA','support_score','shortage_score','principal_instruction',
                       'location','private','experience','pd',*teacher_terms,'TCHWGT',*TR]
        has_subject=dc.subject.notna().any()
        if has_subject:common_fields+=['subject']
        complete=dc.dropna(subset=common_fields).copy()
        record=dict(system=country,linked=len(dc),unmatched=int(dc._merge.eq('left_only').sum()),
            not_administered=int(no_block.sum()),practice_administered=int((~no_block).sum()),
            two_scales=int(dc[['T4DRTWCI','T4DRTIIA']].notna().all(axis=1).sum()),
            complete=len(complete),schools=int(complete.IDSCHOOL.nunique()),
            subject_available=bool(has_subject),omitted_controls=','.join(omitted),
            included=False,reason='')
        flow.append(record)
        if len(complete)<200 or complete.IDSCHOOL.nunique()<30:
            record['reason']='Fewer than 200 complete teachers or 30 schools'
            continue
        base=controls(complete,has_subject)
        full=base+['pd',*teacher_terms]
        models[country]={}
        for outcome in ['T4DRTWCI','T4DRTIIA']:
            fits={}
            fits['basic']=fit_linear(complete,outcome,base,continuous,category_contrasts=comparison)
            fits['pd_adjusted']=fit_linear(complete,outcome,base+['pd'],continuous,category_contrasts=comparison)
            fits['full']=fit_linear(complete,outcome,full,continuous,category_contrasts=comparison)
            fe_terms=category_terms(complete,'experience','experience')
            if has_subject:fe_terms+=category_terms(complete,'subject','subject')
            fits['school_fe']=fit_linear(complete,outcome,fe_terms+['pd',*teacher_terms],continuous,True)
            interaction_terms=['shortage_x_collaboration','shortage_x_efficacy']
            contributing=complete[complete.IDSCHOOL.duplicated(keep=False)]
            if has_subject and contributing.shortage.nunique()>1:
                fits['moderation_fe']=fit_linear(complete,outcome,
                    fe_terms+['pd',*teacher_terms,*interaction_terms],continuous,True)
            if complete.shortage.nunique()>1:
                fits['moderation']=fit_linear(complete,outcome,
                    full+['shortage_x_collaboration','shortage_x_efficacy'],continuous,
                    category_contrasts=comparison)
            models[country][outcome]=fits
        record.update(cluster_summary(complete))
        for report in ['support','shortage']:
            counts=complete.drop_duplicates('IDSCHOOL')[report+'_score'].value_counts()
            for level in range(1,5):
                record[f'{report}_schools_{level}']=int(counts.get(level,0))
        contributing=complete[complete.IDSCHOOL.duplicated(keep=False)]
        for status in [0,1]:
            record[f'fe_shortage_{status}']=int(contributing.loc[contributing.shortage.eq(status),'IDSCHOOL'].nunique())
        record['retained_pct']=100*len(complete)/int((~no_block).sum())
        clustering[country]={outcome:null_model_icc(complete,outcome) for outcome in ['T4DRTWCI','T4DRTIIA']}
        if not has_subject:
            record['reason']='Target-class subject suppressed in public-use file'
            continue
        record['included']=True
        eligible_systems.append(country)
        # Selection weights are a background-based sensitivity, not a guarantee of MAR.
        calibrated,diagnostic=retention_weights(dc.loc[~no_block],complete)
        ipw[country]=dict(diagnostic=diagnostic,models={})
        for outcome in ['T4DRTWCI','T4DRTIIA']:
            ipw[country]['models'][outcome]=fit_linear(calibrated,outcome,full,continuous,
                                                       category_contrasts=comparison)
        augmented=leave_one_out_context(complete.dropna(subset=['disadvantage']),dc,'TCHWGT')
        augmented=augmented.dropna(subset=['peer_teacher_leadership','peer_collaboration']).copy()
        for variable in teacher_terms[:2]:
            pool=dc.dropna(subset=[variable]).groupby('IDSCHOOL').size()
            augmented['peer_n_'+variable]=augmented.IDSCHOOL.map(pool).to_numpy()-1
        context[country]={}
        if len(augmented)>=200 and augmented.IDSCHOOL.nunique()>=30:
            augmented_base=controls(augmented,True)
            ses=category_terms(augmented,'disadvantage','ses')
            context_terms=['peer_teacher_leadership','peer_collaboration']
            for outcome in ['T4DRTWCI','T4DRTIIA']:
                context[country][outcome]=dict(
                    same_sample_full=fit_linear(augmented,outcome,augmented_base+['pd',*teacher_terms],
                                                continuous,category_contrasts=comparison),
                    augmented=fit_linear(augmented,outcome,augmented_base+['pd',*teacher_terms,*ses,*context_terms],
                                         continuous+context_terms,context_source=dc,category_contrasts=comparison),
                    peer_one_count=int(((augmented.peer_n_teacher_leadership==1)|
                                        (augmented.peer_n_collaboration==1)).sum()))
            many=augmented[(augmented.peer_n_teacher_leadership>=5)&(augmented.peer_n_collaboration>=5)].copy()
            if len(many)>=200 and many.IDSCHOOL.nunique()>=30:
                many_terms=controls(many,True)+['pd',*teacher_terms]+category_terms(many,'disadvantage','ses')+context_terms
                for outcome in ['T4DRTWCI','T4DRTIIA']:
                    context[country][outcome]['five_peers']=fit_linear(
                        many,outcome,many_terms,continuous+context_terms,
                        context_source=dc,category_contrasts=comparison)
        # Same-reporter leadership models before and after professional-resource adjustment.
        subset=complete.dropna(subset=['T4INSTLE','T4RELEAD']).copy()
        if len(subset)>=200 and subset.IDSCHOOL.nunique()>=30:
            subset_base=controls(subset,True)
            for outcome in ['T4DRTWCI','T4DRTIIA']:
                for label,ratings in [('instructional',['T4INSTLE']),('relational',['T4RELEAD'])]:
                    models[country][outcome][label+'_basic']=fit_linear(
                        subset,outcome,subset_base+ratings,continuous+ratings,category_contrasts=comparison)
                    models[country][outcome][label+'_full']=fit_linear(
                        subset,outcome,subset_base+['pd',*teacher_terms,*ratings],continuous+ratings,
                        category_contrasts=comparison)
    # AI is a secondary comparison on the original 12 contexts, placed wholly in the supplement.
    ai={}
    for country in SELECTED:
        dc=data[data.CNTRY.eq(country)].copy()
        for field in ['location','private']:
            if dc[field].notna().sum()==0:dc[field]=0.
        needed=['ai','support','shortage','principal_instruction','location','private',
                'experience','pd','pd_ai','teacher_leadership','collaboration','efficacy1','TCHWGT',*TR]
        d=dc.dropna(subset=needed).copy()
        d['efficacy']=d.efficacy1
        terms=['support','shortage','principal_instruction','private']
        terms+=category_terms(d,'location','location')+category_terms(d,'experience','experience')
        terms+=['pd','teacher_leadership','collaboration','efficacy']
        ai[country]={'without_ai_pl':fit_logit(d,terms,continuous),
                     'with_ai_pl':fit_logit(d,terms+['pd_ai'],continuous)}
    families={}
    for family in ['primary','moderation','moderation_fe']:
        values=[];addresses=[]
        for country in eligible_systems:
            for outcome in ['T4DRTWCI','T4DRTIIA']:
                model='full' if family=='primary' else family
                terms=IMPORTANT if family=='primary' else ['shortage_x_collaboration','shortage_x_efficacy']
                if model not in models[country][outcome]:continue
                for term in terms:
                    if term in models[country][outcome][model]['terms']:
                        r=models[country][outcome][model]['terms'][term]
                        values.append(r['p']);addresses.append(r)
        qvalues=multipletests(values,method='fdr_bh')[1]
        for r,q in zip(addresses,qvalues):r['q']=float(q)
        families[family]=len(values)
    synthesis={}
    for outcome in ['T4DRTWCI','T4DRTIIA']:
        synthesis[outcome]={}
        for model in ['basic','pd_adjusted','full','moderation','moderation_fe','fixed_contrast']:
            synthesis[outcome][model]={}
            if model.startswith('moderation'):
                terms=['shortage_x_collaboration','shortage_x_efficacy']
            elif model=='fixed_contrast':
                terms=['support_3_vs_2','shortage_3_vs_2']
            else:
                terms=IMPORTANT
            source_model='full' if model=='fixed_contrast' else model
            for term in terms:
                records=[models[c][outcome][source_model]['terms'][term] for c in eligible_systems
                         if source_model in models[c][outcome] and term in models[c][outcome][source_model]['terms']]
                pooled=random_synthesis(records)
                if pooled:synthesis[outcome][model][term]=pooled
    pd.DataFrame(flow).to_csv(OUT/'sample_flow.csv',index=False)
    result=dict(selected=eligible_systems,focal=SELECTED,names=names,oecd27=OECD27,
                systems_available=available,models=models,synthesis=synthesis,
                clustering=clustering,context=context,ipw=ipw,gender_availability=gender,
                ai=ai,fdr_families=families,source_root="OECD TALIS 2024 public-use archives")
    (OUT/'international_results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print('Eligible primary systems',len(eligible_systems),eligible_systems,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=BASE/'data')
    main(parser.parse_args().data)
