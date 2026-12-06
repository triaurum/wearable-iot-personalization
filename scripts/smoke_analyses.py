"""Exercise remaining analysis functions on one real user and short saved models.

Run in a disposable checkout. Inputs come from a completed smoke_c24 run;
outputs are diagnostics and cannot be used as manuscript estimates.
"""
from pathlib import Path
import argparse, importlib.util, json, os, shutil, sys, time, traceback

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior-run',type=Path,required=True)
    parser.add_argument('--disposable-clone',action='store_true')
    args=parser.parse_args()
    if not args.disposable_clone:parser.error('A disposable checkout is required')
    root=Path(__file__).resolve().parents[1]
    prior=args.prior_run.resolve()
    reserved=['decomposition','paired_evaluation','controlled_comparisons','standardization','sensing','candidates/results/a1','calibration']
    for name in reserved:
        path=root/'results'/name
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            parser.error(f'Fresh checkout required: existing analysis outputs at {path}')
    prior_report=json.loads((prior/'report.json').read_text(encoding='utf-8'))
    if not prior_report.get('complete') or prior_report.get('kind')!='raw-data functional smoke, not paper reproduction':
        parser.error('--prior-run must point to a completed smoke_c24 run')
    out=root/'results/gap-smoke/analyses'/f'run-{time.strftime("%Y%m%d-%H%M%S")}-{os.getpid()}'
    out.mkdir(parents=True)
    data=out/'data'
    for name in ['processed','clients']:
        shutil.copytree(prior/'data'/name,data/name)
    os.environ.update(IOTJ_DATA_ROOT=str(data),V2_STORE=str(data/'processed'),V2_UNIFIED=str(data/'processed/unified'),CUDA_VISIBLE_DEVICES='-1',
                      OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    sys.path[:0]=[str(root),str(root/'src')]
    for folder in ['preprocessing','personalization','model_selection','knn','calibration','calibration/ccvr','candidates','sensing']:
        sys.path.append(str(root/'src/iotj'/folder))
    import numpy as np
    import torch
    torch.set_num_threads(3)
    if torch.cuda.is_available() or torch.cuda.device_count():raise RuntimeError('CPU isolation failed')
    import infer_v2 as IV
    import f_cache as FC
    import sens_feat as SF
    import sens_main as SM
    import fin_core as C
    import a1_main as A
    IV.EM.DEV='cpu'
    def module(name,relative):
        spec=importlib.util.spec_from_file_location(name,root/relative)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
    D=module('smoke_decomp','src/iotj/decomposition/run.py')
    PE=module('smoke_paired','src/iotj/paired_evaluation/run.py')
    CC=module('smoke_control','src/iotj/controlled_comparisons/run.py')
    ST=module('smoke_standardize','src/iotj/standardization/run.py')
    BP=module('smoke_priors','scripts/build_priors.py')
    report=dict(purpose='one-seed functional analysis smoke on real raw-derived windows',seed=0,user='P001',
                limits=dict(train=768,enrollment=128,visible=256,scoring=512,epochs=1,candidate_learning_rates=[.001],control_learning_rate=.005,bootstrap=20),steps=[])
    def save():
        text=json.dumps(report,indent=2,allow_nan=False)
        (out/'report.json').write_text(text,encoding='utf-8')
        (out.parent/'report.json').write_text(text,encoding='utf-8')
    def step(name,fn):
        start=time.monotonic();print('RUN',name,flush=True)
        try:result=fn()
        except Exception as exc:
            report['steps'].append(dict(name=name,state='failed',error=repr(exc)));save();raise
        report['steps'].append(dict(name=name,state='done',seconds=round(time.monotonic()-start,3)));save();return result
    full_load=IV.load_user
    def small_load(ds,u):
        X,y,t,day,P=full_load(ds,u)
        P={k:IV.even(v,t,768 if k=='tr' else 128 if k=='enr' else 256 if k=='vis_src' else 512) for k,v in P.items()}
        return X,y,t,day,P
    IV.load_user=small_load
    user='P001';users=C.c24_users()
    i=users.index(user)
    nets={b:IV.EM._net(torch.load(p,map_location='cpu',weights_only=False),6) for b,p in {
        'v3':prior/'models/v3/seed0/CAPTURE-24/G_sbn.pt',
        'ffy':prior/'heldout_fedavg/G_sbn.pt'}.items()}
    FC.net=lambda b,s:nets[b]
    SF.model_for=lambda b,s,u:nets[b]
    C.LRS=(.001,);C.SNAPS=(1,);C.NBOOT=20
    A.LRS=C.LRS;A.SNAPS=C.SNAPS
    D.GRID=PE.GRID=PE.R.GRID=[(1,.001)]
    clocks={};counts={}
    for u in users:
        X,y,t,_,P=small_load('CAPTURE-24',u)
        counts[u]=np.bincount(y[P['tr']],minlength=6)
        clocks[u]=C.counts('CAPTURE-24',y[P['tr']],t[P['tr']],6)
    populations={}
    priors=[]
    # Counts follow the actual short global fitting and larger local feature pools.
    for base,folder,excluded in [('v3','TB_C24smoke',set()),('ffy','TB_C24v2_mvf0',{'P001'})]:
        record=BP.build_record('CAPTURE-24',base,0,data/'clients'/folder)
        fit=np.asarray(record['fitting_counts'],float)
        virtual=np.floor(256*fit/fit.sum()).astype(int)
        if (virtual<=0).any():raise ValueError('Trial calibration needs all classes represented')
        ref=sum(counts[u] for u in users if u not in excluded)
        pop=(ref+1)/(ref.sum()+6)
        record.update(virtual_counts=virtual.tolist(),effective_sampling_prior=(virtual/virtual.sum()).tolist(),
                      reference_counts=ref.tolist(),used_prior=pop.tolist(),purpose='trial counts, not published counts')
        priors.append(record);populations[base]=pop
    D.PRIOR.parent.mkdir(parents=True,exist_ok=True)
    D.PRIOR.write_text(json.dumps(priors,indent=2),encoding='utf-8')
    PE.R.PRIOR=D.PRIOR
    def features():
        for base in ['v3','ffy']:
            arrays=FC.run_one(base,0,user)
            dest=C.folder('CAPTURE-24',base,0);dest.mkdir(parents=True,exist_ok=True)
            np.savez(dest/f'{user}.npz',**arrays)
            q=SF.run_one(base,0,user)
            dest=data/f'derived/sensor/fc/{base}/fed0';dest.mkdir(parents=True,exist_ok=True)
            np.savez(dest/f'{user}.npz',**q)
            assert all(np.isfinite(v).all() for v in q.values() if np.issubdtype(v.dtype,np.floating))
            report.setdefault('feature_rows',{})[base]={k:len(arrays[k]) for k in ['y_tr','y_enr','y_vis','y_sc']}
        report['sensor_transforms']=len(SF.TRANS)
    step('production feature extraction for all 38 sensing transforms',features)
    cfg={k:(1,.001) for k in ['P','Sh','Sah','Pf']}
    def sensing():
        for base in ['v3','ffy']:
            (root/'results/candidates/results/a1').mkdir(parents=True,exist_ok=True)
            (root/f'results/candidates/results/a1/CAPTURE-24__{base}__0.cfg.json').write_text(json.dumps(dict(cfg=cfg,cfg_cut=cfg)),encoding='utf-8')
            T,step_seconds=A.t_matrix('CAPTURE-24',base,0,[user],6)
            result=SM.person((f'CAPTURE-24__{base}__0','CAPTURE-24',base,0,user,i,populations[base],cfg,T,str(data/'derived/sensor/fc')))
            assert np.isfinite(result['m']).all() and np.isfinite(result['cf']).all()
            dest=root/'results/sensing/results/units';dest.mkdir(parents=True,exist_ok=True)
            np.savez(dest/f'CAPTURE-24__{base}__0.npz',users=np.array([user]),names=np.array(SF.SC.NAMES),m=result['m'][None],cf=result['cf'][None])
    step('production sensing fitting and scoring for participating and held-out models',sensing)
    def same_late():
        EA=module('smoke_same_late','src/iotj/extrasensory/essp_a1.py')
        T,_=A.t_matrix('CAPTURE-24','ffy',0,[user],6)
        total=sum(clocks[u] for u in users if u!=user)
        result=EA.eval_sp(('CAPTURE-24','ffy',0,user,i,populations['ffy'],total,np.zeros_like(total),cfg,cfg,1,1,T))
        if 'same_late' not in result['ev']:raise RuntimeError('Unchanged late-window gates were not reached')
        dest=root/'results/extrasensory/results/a1_c24_unseen_replay'
        dest.mkdir(parents=True,exist_ok=True)
        np.savez(dest/'CAPTURE-24__ffy__0.npz',users=np.array([user]),**{f'{key}__m':value[0][None] for key,value in result['ev'].items()})
    step('production matched-late-window reference on the same actual trial pools',same_late)
    bounded_fit=D.fit
    def fit_one(*a,**kw):return bounded_fit(*a,**{**kw,'maxepochs':1})
    D.fit=fit_one;PE.R.fit=fit_one
    tasks=[('C24',b,0,'all',user,0) for b in ['v3','ffy']]
    D.allunits=lambda:[('C24',b,0) for b in ['v3','ffy']]
    D.tasklist=lambda:tasks
    # The normal held-out analysis also has a cut phase. Restrict selection to
    # the actual all-phase tasks here, then test the gap branch independently.
    def decomposition():
        for t in tasks:D.gridtask(t)
        cfgout={}
        for t in tasks:
            g=np.load(root/f'results/decomposition/grid/{D.ident(t)}.npz')
            assert not bool(g['skip'])
            cfgout[D.ident(t[:4])]=dict(P=[1,.001],Sh=[1,.001],Sah=[1,.001],Sh_index=0,Sah_index=0,n=1,users=[user],grid_means=g['val'].tolist())
        D.save(root/'results/decomposition/selected.json',cfgout)
        for t in tasks:D.evaltask(t)
        report['decomposition_units']=[D.ident(t) for t in tasks]
    step('production decomposition grids, selected heads and consistency-checked scoring',decomposition)
    original_control_fit=CC.fit
    CC.fit=lambda *a,**kw:original_control_fit(*a,**{**kw,'epochs':1})
    CC.REPS=1
    def controls():
        for kind in ['E1','E2']:
            key=CC.task((kind,'C24',0,user))
            r=json.loads((root/f'results/controlled_comparisons/results/{key}.json').read_text())
            if 'skip' in r:raise RuntimeError(f'{kind} did not exercise fitting: {r["skip"]}')
        report['control_repeats']=1
    step('production equal-budget and label-reweighting controls',controls)
    def gap():
        PE.gap_grid((0,user))
        g=np.load(PE.OUT/f'gap_grid/0_{user}.npz')
        if bool(g['skip']):raise RuntimeError('Trial user failed the unchanged time-gap eligibility gates')
        PE.save(PE.OUT/'gap_selected.json',{'0':dict(users=[user],indices={k:0 for k in ['P','Sh','Sah']},grid_means=g['val'].tolist())})
        PE.gap_eval((0,user))
        r=np.load(PE.OUT/f'gap_results/0_{user}.npz')
        assert np.isfinite(r['m']).all()
        report['gap_pool_counts']=json.loads(str(g['info']))
    step('production one-hour-gap fitting and independent late scoring',gap)
    def standardization():
        (root/'results/standardization/checkpoints').mkdir(parents=True,exist_ok=True)
        key=ST.task(['CF','CAPTURE-24','ffy',0,user,i])
        result=json.loads((root/f'results/standardization/results/{key}.json').read_text())
        if 'skip' in result:raise RuntimeError(result['skip'])
        report['shared_class_thresholds']=list(result['thresholds'])
        import cf_unified
        main_result=cf_unified.person(('CAPTURE-24','ffy',0,user,i,(1,.001)))
        if main_result is None or not np.isfinite(list(main_result.values())).all():
            raise RuntimeError('Main counterfactual standardization did not produce finite metrics')
        if abs(main_result['obs']-result['obs'])>1e-9:
            raise ValueError('Main and supplemental standardization disagree on paired observed gain')
        report['main_standardization']=main_result
    step('production common-activity standardization and class coverage thresholds',standardization)
    report['complete']=True
    report['not_executed']=['full-cohort schedulers and statistical claims','all seeds/folds/480-round training']
    save();print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
