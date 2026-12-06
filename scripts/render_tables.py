"""Render numeric tables from the bundled archived summaries; no fitting or resampling."""
import csv,json,sys,hashlib,shutil
from pathlib import Path
import numpy as np
CODE=Path(__file__).resolve().parent
DOC=CODE.parent
HERE=DOC/"results/tables"
HERE.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(DOC/'scripts'))
from sync_figure_data import canonicalize
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,t):Path(p).write_text(t,encoding='utf8')
def dump(p,x):write(p,json.dumps(x,ensure_ascii=False,indent=2))
def fmt(x,sign=False):
    s=f'{float(x):+.1f}' if sign else f'{float(x):.1f}'
    if s in ('-0.0','+0.0'):s='0.0'
    return s.replace('-','$-$')
def ci(d):return fmt(d['v'],True)+' ['+fmt(d['ci'][0])+', '+fmt(d['ci'][1])+']'
def line(*args):return ' & '.join(str(x) for x in args)+r' \\'
def table(name,rows):write(HERE/f'{name}.tex','% Generated from checked source data.\n'+'\n'.join(rows)+'\n')
def main():
    source=DOC/'assets/published'
    assert (source/'revised_summary.json').exists(), 'Archived summary is missing.'
    summary=read(DOC/'assets/published/revised_summary.json');assert summary['max_SP_error']<1e-9 and summary['max_oldG_error']<1e-9
    pp=summary['user_seed_mean'];ss=summary['seed_specific'];changes=summary['changes']
    def row(ds,b,n,phase='all',seed=None):
        rr=pp if seed is None else ss
        return next(r for r in rr if (r['ds'],r['base'],r['condition'],r['phase'])==(ds,b,n,phase) and (seed is None or r['seed']==seed))
    def values(ds,b,n,phase='all',field='P-S'):
        return [row(ds,b,n,phase,s)['pairs'][field]['v'] for s in range(3)]
    macros={}
    def macro(k,x,sign=True):macros[k]=fmt(x,sign)
    for b,k in [('fl','paPart'),('ffl','paNew')]:
        for cond,key in [('RightWrist_0','Before'),('RightWrist_1','After')]:macro(k+key,row('PA',b,cond)['pairs']['P-S']['v'])
        d=next(x for x in changes if (x['ds'],x['base'],x['seed'])==('PA',b,'mean'));macro(k+'Drop',d['benefit_decrease']['v'],False)
    for b,k in [('v3','capPart'),('ffy','capNew')]:
        macro(k+'Before',row('C24',b,'identity')['pairs']['P-S']['v']);macro(k+'Rot',row('C24',b,'rot60')['pairs']['P-S']['v'])
    tc=row('C24','ffy','identity','cut');tb=row('C24','ffy','identity_late')
    for k,f in [('timeHab','G-S'),('timeApp','P-G')]:macro(k+'Before',tb['pairs'][f]['v']);macro(k+'After',tc['pairs'][f]['v'])
    hd=tb['pairs']['G-S']['v']-tc['pairs']['G-S']['v'];dd=tb['pairs']['P-S']['v']-tc['pairs']['P-S']['v'];macros['timeHabPct']=str(round(100*hd/dd))
    app=[-x['appearance_change']['v'] for x in changes if x['ds']=='PA' and x['seed']!='mean']
    macro('paAppDropMin',min(app),False);macro('paAppDropMax',max(app),False)
    for field,key in [('G-P','wristVsP'),('G-S','wristVsS')]:
        vals=[x for b in ('fl','ffl') for x in values('PA',b,'RightWrist_1',field=field)]
        macro(key+'Min',min(vals));macro(key+'Max',max(vals))
    vals=values('C24','ffy','identity','cut','Sh-P');macro('timeShVsPMin',min(vals));macro('timeShVsPMax',max(vals))
    macros['timeShSigVsS']=str(sum(row('C24','ffy','identity','cut',s)['pairs']['Sh-S']['ci'][0]>0 for s in range(3)))
    for b,k in [('fl','wristHarmPart'),('ffl','wristHarmNew')]:macro(k,100*row('PA',b,'RightWrist_1')['harm'],False)
    macro('timeHarm',100*tc['harm'],False)
    write(HERE/'values.tex','% Generated numeric values.\n'+''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in macros.items()))
    deployment=[('C24','ffy','identity','all','CAPTURE-24, new','Matched condition'),('C24','ffy','rot60','all','','Three-axis rotation'),('C24','ffy','identity_late','all','','Later windows, all-period reference'),('C24','ffy','identity','cut','','Later windows, early adaptation'),('C24','v3','identity','all','CAPTURE-24, participating','Matched condition'),('C24','v3','rot60','all','','Three-axis rotation'),('PA','fl','RightWrist_0','all','PAAWS, participating','Paired left wrist'),('PA','fl','RightWrist_1','all','','Real right wrist'),('PA','ffl','RightWrist_0','all','PAAWS, new','Paired left wrist'),('PA','ffl','RightWrist_1','all','','Real right wrist')]
    table('deployment',[line(label,cond,r['n'],fmt(r['mean']['S'][0]),fmt(r['mean']['P'][0]),ci(r['pairs']['P-S']),fmt(100*r['below_S'])) for d,b,n,p,label,cond in deployment for r in [row(d,b,n,p)]])
    decision=[('C24','v3','identity','all','CAPTURE-24, participating','Matched'),('C24','v3','my','all','','Simulated wrist reflection'),('C24','ffy','identity','all','CAPTURE-24, new','Matched'),('C24','ffy','my','all','','Simulated wrist reflection'),('C24','ffy','identity','cut','','Known time mismatch'),('PA','fl','identity','all','PAAWS, participating','Matched'),('PA','fl','RightWrist_1','all','','Simultaneous right wrist'),('PA','ffl','identity','all','PAAWS, new','Matched'),('PA','ffl','RightWrist_1','all','','Simultaneous right wrist')]
    table('decision',[line(label,cond,r['n'],*[fmt(r['mean'][c][0]) for c in ('S','G','Sh','P')],ci(r['pairs']['selected-P']),fmt(100*r['harm'])) for d,b,n,p,label,cond in decision for r in [row(d,b,n,p)]])
    cfg=read(source/'selected_settings.json');crows=[]
    for key,v in cfg.items():
        d,b,s,p=key.split('__');crows.append(line(d+'/'+b,s+'/'+p,v['n'],*[str(tuple(v[c])) for c in ('P','Sh','Sah')]))
    table('configs',crows)
    priors=read(source/'reference_priors.json')
    table('priors',[line(r['dataset'],r['base']+'/'+str(r['group']),r['ccvr_users'],sum(r['virtual_counts']),', '.join(f'{q:.6f}' for q in r['effective_sampling_prior'])) for r in priors])
    archived_rows=read(source/'archived_table_rows.json')
    table('methods',[' & '.join(x.split(' & ')[:4])+r' \\' for x in archived_rows['methods']])
    table('globals',[' & '.join(x.split(' & ')[:4])+r' \\' for x in archived_rows['globals']])
    seedrows=[]
    focal=[('C24','v3','identity','all'),('C24','v3','rot60','all'),('C24','ffy','identity_late','all'),('C24','ffy','identity','cut'),('PA','fl','RightWrist_1','all'),('PA','ffl','RightWrist_1','all'),('ES','Ssp','identity','all'),('ES','Ssp','watch','all'),('ES','S','identity','all')]
    for d,b,n,p in focal:
        for s in range(3):
            r=row(d,b,n,p,s);seedrows.append(line(d+'/'+b,('Early adaptation' if p=='cut' else n.replace('_',r'\_'))+'/'+str(s),r['n'],ci(r['pairs']['P-S']),fmt(r['pairs']['G-S']['v'],True),fmt(r['pairs']['P-G']['v'],True),ci(r['pairs']['Sh-P'])))
    table('seeds',seedrows)
    brows=[]
    for d,b in [('C24','v3'),('C24','ffy'),('PA','fl'),('PA','ffl')]:
        for n,p in [('identity','all'),(('my' if d=='C24' else 'RightWrist_1'),'all')]+([('identity','cut')] if b=='ffy' else [])+([('RightWaist_1','all'),('RightAnkle_1','all'),('RightThigh_1','all')] if d=='PA' else []):
            r=row(d,b,n,p);brows.append(line(d+'/'+b,n.replace('_',r'\_')+('/cut' if p=='cut' else ''),r['n'],*[fmt(r['mean'][c][1]) for c in ('S','G','Sh','P')],fmt(100*r['harm']) if r['rule'] else '--',fmt(100*r['harm2']) if r['rule'] else '--'))
    table('boundaries',brows)
    controls=read(source/'rq2_controls.json')
    table('controls',[line(r['kind']+'/'+r['field'].replace('_',r'\_'),r['ds'],r['seed'],r['n'],ci(r['stat'])) for r in controls])
    cfs=read(source/'figure_data.json')['standardization']
    cfstats=read(source/'counterfactual_sensitivity.json')
    table('standardization',[line(r['seed'],fmt(r['observed'],True),fmt(r['seen'],True),fmt(r['standardized'],True),ci(next(x for x in cfstats if x.get('ds')=='CAPTURE-24' and x.get('threshold')=='5' and x['seed']==r['seed'])['stats']['selection']),ci(next(x for x in cfstats if x.get('ds')=='CAPTURE-24' and x.get('threshold')=='5' and x['seed']==r['seed'])['stats']['reweight'])) for r in cfs])
    # Figures and tables reuse the same archived statistics without resampling.
    source=DOC/'assets/published'
    figure_data,interval_sources=canonicalize(read(source/'figure_data.json'),summary)
    figure_data['standardization']=cfs
    dump(HERE/'figure_data.json',figure_data)
    dump(HERE/'interval_sources.json',interval_sources)
    dump(HERE/'numeric_checks.json',dict(max_SP_error=summary['max_SP_error'],max_oldG_error=summary['max_oldG_error'],macros=macros,archived_summary_sha256=hashlib.sha256((source/'revised_summary.json').read_bytes()).hexdigest()))
    print('Rendered archived numeric tables; archived S/P and old G checks:',summary['max_SP_error'],summary['max_oldG_error'])
if __name__=='__main__':main()
