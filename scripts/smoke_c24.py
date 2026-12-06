"""Bounded CAPTURE-24 integration trial using preprocessed real raw recordings.

This exercises production functions on deliberately reduced inputs. Its outputs
are diagnostic artifacts, never paper results. Run only in a disposable clone.
"""
from pathlib import Path
import argparse, copy, csv, json, os, shutil, subprocess, sys, time

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--disposable-clone',action='store_true',help='confirm this checkout is reserved for trial outputs; production paths inside it will contain trial models')
    a=p.parse_args()
    if not a.disposable_clone:
        p.error('Use a dedicated disposable checkout and pass --disposable-clone')
    root=Path(__file__).resolve().parents[1]; source_data=a.data_root.resolve()
    source_meta=json.loads((source_data/'clients/TB_C24v2/clients.json').read_text())
    if not 2 <= len(source_meta['clients']) <= 6:
        p.error('Prepare a raw-recording subset of 2 to 6 users for this bounded trial')
    out=root/'results/smoke/c24'/f'run-{time.strftime("%Y%m%d-%H%M%S")}-{os.getpid()}'
    out.mkdir(parents=True)
    data=out/'data'
    for relative in ['processed/unified/CAPTURE-24','processed/split/CAPTURE-24','clients/TB_C24v2']:
        shutil.copytree(source_data/relative,data/relative)
    os.environ.update(IOTJ_DATA_ROOT=str(data),V2_STORE=str(data/'processed'),V2_UNIFIED=str(data/'processed/unified'),
                      CUDA_VISIBLE_DEVICES='-1',
                      V2_INFER=str(data/'derived/infer'),V2_MODELS=str(out/'models/v3'),V2_TRAIN=str(out/'unused_train'),
                      SEL_STORE=str(data/'derived/sel'),SEL_SELDIR=str(out/'selection/neural'),
                      KNN_STORE=str(data/'derived/knn'),KNN_SELDIR=str(out/'selection/knn'))
    sys.path[:0]=[str(root),str(root/'src')]
    for folder in ['preprocessing','calibration','calibration/ccvr','model_selection','knn','personalization','candidates','baselines']:
        sys.path.append(str(root/'src/iotj'/folder))
    import numpy as np
    import torch
    torch.set_num_threads(3)
    runtime=dict(python=sys.executable,python_version=sys.version,torch=torch.__version__,
                 torch_build_cuda=torch.version.cuda,CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
                 cuda_available=torch.cuda.is_available(),cuda_device_count=torch.cuda.device_count(),
                 cuda_initialized=torch.cuda.is_initialized(),torch_threads=torch.get_num_threads())
    if runtime['cuda_available'] or runtime['cuda_device_count'] or runtime['cuda_initialized']:
        raise RuntimeError(f'CPU smoke requires CUDA to be unavailable before any model work: {runtime}')
    import infer_v2 as IV
    import diag_common as D
    import sel_worker as SW
    import select_cfg as SC
    import knn_worker as KW
    import select_knn as SK
    import f_cache as FC
    import train_central as TC
    import importlib.util
    spec=importlib.util.spec_from_file_location('smoke_ccvr',root/'src/iotj/calibration/ccvr/ccvr.py')
    CV=importlib.util.module_from_spec(spec);spec.loader.exec_module(CV)
    import fed_unit2 as FU
    import a1_main as A
    import fin_core as F
    def model_path(base,seed):return out/'models'/base/f'seed{seed}/CAPTURE-24/G_sbn.pt'
    SW.model_path=KW.model_path=FC.model_file=model_path
    A.OUT=out/'candidates'
    report=dict(kind='raw-data functional smoke, not paper reproduction',device='cpu',seed=0,
                limits=dict(rounds=2,central_epochs=2,train_windows_per_user=128,other_role_windows=64,
                            selection_epochs=[1,2],selection_lrs=[.001,.005],bootstrap_resamples=20),steps=[])
    report['runtime']=runtime
    report['model_devices']={}
    def assert_cpu_model(name,model):
        devices=sorted({str(value.device) for value in list(model.parameters())+list(model.buffers())})
        if not devices or any(device!='cpu' for device in devices):
            raise RuntimeError(f'{name} is not wholly on CPU: {devices}')
        report['model_devices'][name]=devices
        return model
    report['checkpoint_convention']='PFLlib gr=2 executes updates 0,1,2; checkpoint r2 is taken before update 2 and contains two completed updates'
    def save():
        encoded=json.dumps(report,indent=2,allow_nan=False)
        (out/'report.json').write_text(encoded,encoding='utf-8')
        (out.parent/'report.json').write_text(encoded,encoding='utf-8')
        (out.parent/'latest.txt').write_text(out.name,encoding='utf-8')
    def step(name,fn):
        started=time.time(); print('SMOKE',name,flush=True)
        try: result=fn()
        except Exception as exc:
            report['steps'].append(dict(name=name,state='failed',error=repr(exc)));save();raise
        report['steps'].append(dict(name=name,state='done',seconds=round(time.time()-started,3)));save();return result
    meta=json.loads((data/'clients/TB_C24v2/clients.json').read_text())
    users=sorted(c['user'] for c in meta['clients'] if c['eval'])
    report['users']=users
    if len(users)<2: raise ValueError('Use at least two eligible real participants for this trial')
    full_load=IV.load_user
    def small_load(name,u):
        X,y,t,day,P=full_load(name,u)
        P={k:IV.even(ids,t,128 if k=='tr' else 64) for k,ids in P.items()}
        return X,y,t,day,P
    IV.load_user=small_load; IV.EM.DEV='cpu'
    # A separately named PFLlib dataset leaves the real preprocessing untouched.
    trial=data/'clients/TB_C24smoke';trial.mkdir(parents=True,exist_ok=True)
    for role in ['train','test']:
        (trial/role).mkdir(exist_ok=True)
        for c in meta['clients']:
            d=np.load(data/f'clients/TB_C24v2/{role}/{c["cid"]}.npz',allow_pickle=True)['data'].tolist()
            cap=128 if role=='train' else 64
            ids=np.linspace(0,len(d['y'])-1,min(cap,len(d['y']))).round().astype(int)
            np.savez(trial/role/f'{c["cid"]}.npz',data={k:v[ids] for k,v in d.items()})
            c[f'n_{role}']=len(ids)
    meta.update(trial=True,source_dataset='TB_C24v2',max_train_samples=128,max_test_samples=64)
    (trial/'clients.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    trainout=out/'fedavg';trainout.mkdir(exist_ok=True)
    env=dict(os.environ,TB_OUT=str(trainout),TB_CKPT='2',TB_CKPT_CLIENTS='2',TB_SEED='0',TB_FASTLOADER='1',TB_INIT_CKPT='',PYTHONPATH=os.pathsep.join([str(root),str(root/'src')]))
    def fed():
        with (out/'fedavg.log').open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-X','utf8',str(root/'src/iotj/calibration/tb_resume.py'),'-data','TB_C24smoke','-m','TBResNet1D','-algo','FedAvg','-ncl','6','-nc',str(len(meta['clients'])),'-gr','2','-eg','1','-lbs','64','-lr','.05','-ls','1','-dev','cpu','-go','raw_smoke'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
        ck=torch.load(trainout/'ckpt_r2.pt',map_location='cpu',weights_only=False)
        assert ck['round']==2
        return IV.EM._net(ck['global_model'],6)
    net=assert_cpu_model('fedavg',step('production FedAvg with server BN aggregation, 2 rounds',fed))
    Xs=[];ys=[]
    for u in users:
        X,y,_,_,P=small_load('CAPTURE-24',u);Xs.append(IV.to_in(X[P['tr']]));ys.append(y[P['tr']])
    def calibrate():
        FU.set_stats(net,np.concatenate(Xs))
        stats=[CV.client_stats(net.base,X,y,6,dev='cpu',bs=64) for X,y in zip(Xs,ys)]
        CV.N_VIRT=256
        net.head.load_state_dict(CV.refit_last(net.head,stats,seed=0,dev='cpu').state_dict())
    step('production BN recalibration and CCVR with 256 virtual features',calibrate)
    def write_model(base,model):
        dst=SW.model_path(base,0);dst.parent.mkdir(parents=True,exist_ok=True)
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},dst)
    write_model('v3',net)
    def central():
        TC.CFG={**TC.CFG,'epochs':2}
        TC.fit(0,np.concatenate(Xs),np.concatenate(ys),out/'central.pt',SW.model_path('central',0),out/'central_status',device='cpu')
    step('production centralized fit and resumable checkpoint, 2 epochs',central)
    step('production centralized completed-run resume check',central)
    def heldout():
        import ff_unit as FF
        import ff_post as FP
        import mv_common as M
        old=D.PFL_DS
        D.PFL_DS=trial
        try:
            dataset,nc=FF.prep(0)
            info=json.loads((data/'clients'/dataset/'clients.json').read_text())
            excluded=set(M.folds()[0]);included={c['user'] for c in info['clients']}
            assert excluded and not excluded & included and nc==len(users)-len(excluded)
            folder=out/'heldout_fedavg';folder.mkdir(exist_ok=True)
            command=[sys.executable,'-X','utf8',str(root/'src/iotj/personalization/tb_wrap.py'),'-data',dataset,'-m','TBResNet1D','-algo','FedAvg','-ncl','6','-nc',str(nc),'-gr','2','-eg','1','-lbs','64','-lr','.05','-ls','1','-dev','cpu','-go','heldout_smoke']
            with (folder/'log.txt').open('w',encoding='utf-8') as log:
                subprocess.run(command,env={**env,'TB_OUT':str(folder)},stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
            sys.modules['ccvr']=CV
            export=out/'heldout_fedavg/G_sbn.pt'
            original_load_global=FU.load_global
            def cpu_load_global(path):
                saved,model=original_load_global(path)
                return saved,assert_cpu_model('heldout_fedavg_post',model)
            FU.load_global=cpu_load_global
            try:
                FP.main(str(folder/'ckpt_r2.pt'),0,str(folder/'post.json'),str(export),0)
            finally:
                FU.load_global=original_load_global
            selected=[i for i,u in enumerate(users) if u not in excluded]
            TC.fit(0,np.concatenate([Xs[i] for i in selected]),np.concatenate([ys[i] for i in selected]),out/'heldout_central/ckpt.pt',out/'heldout_central/G_sbn.pt',out/'heldout_central/status',device='cpu')
            for method,path in [('federated',export),('central',out/'heldout_central/G_sbn.pt')]:
                model=assert_cpu_model(f'heldout_{method}_scoring',IV.EM._net(torch.load(path,map_location='cpu',weights_only=False),6))
                for u in excluded:
                    X,y,_,_,P=small_load('CAPTURE-24',u)
                    z=IV.scores(model,X[P['sc_src']],None)
                    assert z.shape==(len(P['sc_src']),6) and np.isfinite(z).all()
                    np.savez(out/f'heldout_{method}_{u}.npz',scores=z,indices=P['sc_src'],y=y[P['sc_src']])
            report['heldout_fold']=dict(fold=0,excluded=sorted(excluded),included=sorted(included),rounds=2)
        finally:D.PFL_DS=old
    step('one production held-out fold: exclusion, short federated/central fit, calibration and scoring',heldout)
    SW.SNAPS=SC.SNAPS=(1,2);SW.LRS=SC.LRS=[.001,.005]
    original_train_snap=SW.train_snap
    def short_snap(*args,snaps=None,**kwargs):
        return original_train_snap(*args,snaps=SW.SNAPS if snaps is None else snaps,**kwargs)
    SW.train_snap=short_snap
    rows=[]
    def selection():
        for base in ['v3','central']:
            # v3 reference-only enrollment keys are produced from the same trial model.
            # This is a consistency check, never agreement with published scores.
            if base=='v3':
                IV.C.MODELS=out/'models/v3'
                IV.C.INFER=data/'derived/infer'
                IV.C.VARIANTS=[(key,(1,.001),part) for key,part in [('full','full'),('head','head'),('full_light','full'),('head_light','head')]]
                for u in users: IV.run_one('fedavg',0,'CAPTURE-24',u)
                SW.REPRO={'full|1|0.001':'full_light','head|1|0.001':'head_light'}
            assert_cpu_model(f'selection_{base}',SW.base_model(base,0))
            for u in users:
                r=SW.phase_a(base,0,u,users);IV.C.atomic_json(SW.folder('A',base,0)/f'{u}.done.json',r)
                r=KW.phase_a(base,0,u);IV.C.atomic_json(KW.folder('A',base,0)/f'{u}.done.json',r)
            chosen=SC.select_group(base,0,len(users)); assert not SC.base_is_blocked(chosen)
            knn=SK.select_group(base,0,len(users))
            for u in users:
                arrays,_,_=SW.phase_b(base,0,u,users,chosen)
                kd,roles=KW.phase_b(base,0,u,knn)
                for label,z in [('neural',arrays),('knn',kd)]:
                    dest=out/'predictions'/base/label;dest.mkdir(parents=True,exist_ok=True);np.savez(dest/f'{u}.npz',**z)
                for method in ['S','head','full','head_pp','full_pp']:
                    for transform,_ in IV.TRANSFORMS:
                        key=f'{method}__sc_src__{transform}'
                        pred=arrays[key].argmax(1);y=arrays['y__sc_src']
                        rows.append(dict(base=base,user=u,method=method,condition=transform,n=len(y),accuracy=float((pred==y).mean())))
                for method in ['knn','knn_pp']:
                    y=kd['y__sc_src'];pred=kd[f'{method}__sc_src__identity'].argmax(1)
                    rows.append(dict(base=base,user=u,method=method,condition='identity',n=len(y),accuracy=float((pred==y).mean())))
    step('production head/full enrollment grids, kNN 48-setting grids, selection and scoring',selection)
    def candidates():
        F.LRS=A.LRS=(.001,.005); F.SNAPS=A.SNAPS=(1,2);F.NBOOT=20
        for u in users:
            z=FC.run_one('v3',0,u);dest=FC.OUT/'v3/fed0';dest.mkdir(parents=True,exist_ok=True);np.savez(dest/f'{u}.npz',**z)
        class SerialPool:
            def map(self,fn,items,**kw):return list(map(fn,items))
        A.OUT.mkdir(parents=True,exist_ok=True)
        result=A.run_one(SerialPool(),'CAPTURE-24','v3',0)
        report['candidate_cells']=result['cells']
    step('production candidate priors, enrollment tuning, temporal smoothing and bootstrap summary',candidates)
    def export():
        with (out/'smoke_metrics.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        labels=['S','head','full','knn']; vals=[np.mean([r['accuracy'] for r in rows if r['method']==m and r['condition']=='identity']) for m in labels]
        fig,ax=plt.subplots(figsize=(6,3));ax.bar(labels,vals);ax.set(ylabel='Trial accuracy',ylim=(0,1),title=f'Raw-data smoke only: {len(users)} users, r2 checkpoint')
        fig.tight_layout();fig.savefig(out/'smoke_figure.svg');plt.close(fig)
        assert np.isfinite(vals).all()
        report['runtime_end']=dict(CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
                                   cuda_available=torch.cuda.is_available(),cuda_device_count=torch.cuda.device_count(),
                                   cuda_initialized=torch.cuda.is_initialized())
        if report['runtime_end']['cuda_available'] or report['runtime_end']['cuda_device_count'] or report['runtime_end']['cuda_initialized']:
            raise RuntimeError(f'CUDA became available or initialized during the CPU smoke: {report["runtime_end"]}')
        report['metric_rows']=len(rows);report['complete']=True
        report['not_executed']=['full 480 rounds','3 seeds / 5 held-out folds','all personalized baseline training','fixed 150-user revision analyses','all 11 computed manuscript tables and 6 computed figures']
    step('trial-only CSV and SVG export from new predictions',export)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
