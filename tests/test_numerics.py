"""Data-independent numerical and command-interface checks."""
from pathlib import Path
import importlib.util
import os
import subprocess
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def run_py(*args,env=None,cwd=None):
    child_env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    if env:
        child_env.update(env)
    return subprocess.run(
        [sys.executable,'-X','utf8',*map(str,args)],
        capture_output=True,
        text=True,
        encoding='utf-8',
        env=child_env,
        cwd=str(cwd or ROOT),
    )

class Numerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=load('candidate_metrics','src/iotj/candidates/fin_core.py')
        cls.p=load('paawsfl_common','src/iotj/paaws/paawsfl_common.py')
        sys.modules['paawsfl_common']=cls.p
        cls.w=load('paaws_windows','src/iotj/paaws/paawsfl_win.py')

    def test_confusion_metrics(self):
        confusion=self.m.conf([0,1,2],[0,1,2],3)
        np.testing.assert_array_equal(confusion,np.eye(3,dtype=int))
        self.assertEqual(self.m.met(confusion),(100.,100.,100.))
        self.assertEqual(self.m.kappa(confusion),1.)

    def test_prior_identity(self):
        counts=np.array([12.,18.,30.]);prior=counts/counts.sum()
        np.testing.assert_allclose(self.m.prior_alpha(counts,prior,1000)-np.log(prior),0,atol=1e-14)

    def test_unique_label_rules(self):
        self.assertEqual(len(self.w.RULES),15)
        self.assertEqual(len(set(self.w.RULES)),15)
        self.assertEqual([r.split()[0] for r in self.w.RULES],['R0','R1','R2','R3','R4','R5','R6','R7','R7b','R8','R8b','R9','R10','R11','R12'])

    def test_sleep_rule(self):
        label,kind,rule=self.p.map_row('Lying','None','Sleeping','Free_Living','')
        self.assertEqual((label,kind),(self.p.SLEEP,'sleep_video'))
        self.assertTrue(rule.startswith('R1 '))

    def test_no_data_cli(self):
        r=run_py(ROOT/'run.py','--dry-run','train','--dataset','capture24','--seeds','0')
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertIn('calibration/fed_unit.py F1',r.stdout)
        self.assertIn('global_training/train_v3.py 0',r.stdout)

    def test_cli_and_subprocess_targets_exist(self):
        commands=[
            ['--dry-run','preprocess','--dataset','all'],
            ['--dry-run','train','--dataset','all','--seeds','0','1','2'],
            ['--dry-run','train','--dataset','all','--cohort','unseen','--seeds','0','1','2'],
            ['--dry-run','features','--dataset','all','--seeds','0','1','2'],
            ['--dry-run','features','--dataset','all','--cohort','unseen','--seeds','0','1','2'],
            ['--dry-run','export'],
            ['--dry-run','tables'],
            ['--dry-run','figures'],
        ]
        for analysis in ('candidates','deployment','mirror','time-gap','controls','standardization'):
            commands.append(['--dry-run','evaluate','--analysis',analysis])
        for cmd in commands:
            r=run_py(ROOT/'run.py',*cmd)
            self.assertEqual(r.returncode,0,f'{cmd}: {r.stderr}')
            lines=[l for l in r.stdout.splitlines() if l.startswith('Running: ')]
            self.assertTrue(lines,f'No dry-run commands emitted for {cmd}')
            for line in lines:
                rel_script=line[len('Running: '):].split()[0]
                script_path=ROOT/rel_script
                self.assertTrue(script_path.is_file(),f'Missing CLI target script: {script_path}')
        subprocess_scripts=[
            'src/iotj/calibration/tb_resume.py',
            'src/iotj/calibration/ccvr/tb_resume2.py',
            'src/iotj/personalization/tb_wrap.py',
            'src/iotj/personalization/ff_post.py',
            'src/iotj/personalization/ra_wrap.py',
            'src/iotj/personalization/lg_wrap.py',
            'src/iotj/personalization/bn_wrap.py',
            'src/iotj/baselines/pfl_resume.py',
            'src/iotj/candidates/bl_wrap.py',
            'vendor/pfllib/system/tb_main.py',
            'vendor/pfllib/system/tb_main_sbn.py',
        ]
        for rel in subprocess_scripts:
            p=ROOT/rel
            self.assertTrue(p.is_file(),f'Missing subprocess script: {rel}')
            compile(p.read_text(encoding='utf-8'),str(p),'exec')

    def test_cross_stage_path_and_schema_contracts(self):
        from iotj_paths import DATA_ROOT
        sys.path.insert(0,str(ROOT/'src/iotj/preprocessing'))
        diag=load('diag_common','src/iotj/calibration/diag_common.py')
        sys.modules['diag_common']=diag
        self.assertEqual(diag.INF,DATA_ROOT/'derived/infer/fedavg')

        mv=load('mv_common','src/iotj/personalization/mv_common.py')
        sys.modules['mv_common']=mv
        f_cache=load('f_cache','src/iotj/personalization/f_cache.py')
        self.assertEqual(
            f_cache.model_file('v3',1),
            ROOT/'results/model_selection/models/v3/seed1/CAPTURE-24/G_sbn.pt'
        )

        train_unit=load('train_unit','src/iotj/baselines/train_unit.py')
        self.assertEqual(
            train_unit.gsbn_path('ExtraSensory',0),
            ROOT/'results/baselines/models/seed0/ExtraSensory/G_sbn.pt'
        )
        fin_gpu_txt=(ROOT/'src/iotj/candidates/fin_gpu.py').read_text(encoding='utf-8')
        self.assertIn("results/baselines",fin_gpu_txt)

        decomp=load('decomp_run','src/iotj/decomposition/run.py')
        self.assertEqual(
            decomp.unitpath('ES','Ssp',0),
            ROOT/'results/extrasensory/results/a1/ExtraSensory__Ssp__0.npz'
        )
        self.assertEqual(
            decomp.unitpath('ES','S',0),
            ROOT/'results/candidates/results/a1/ExtraSensory__S__0.npz'
        )

        pe_run=load('pe_run','src/iotj/paired_evaluation/run.py')
        sys.modules['run']=pe_run
        pe_sum=load('pe_sum','src/iotj/paired_evaluation/summarize.py')
        self.assertEqual(pe_run.OUT,ROOT/'results/paired_evaluation')
        self.assertEqual(pe_sum.HERE,ROOT/'results/paired_evaluation')

        a1_judge=load('a1_judge','src/iotj/candidates/a1_judge.py')
        self.assertEqual(a1_judge.BASE_NAME['central'],'S_c (central)')
        a1_main_txt=(ROOT/'src/iotj/candidates/a1_main.py').read_text(encoding='utf-8')
        self.assertIn("'Gh_unsmoothed-S_fwd'",a1_main_txt)
        self.assertIn("'Pf_unsmoothed-S_fwd'",a1_main_txt)

    def test_synthetic_feature_cache_and_downstream_pipeline(self):
        import tempfile
        import torch
        sys.path.insert(0,str(ROOT/'src/iotj/testbed/evaluation'))
        sys.path.insert(0,str(ROOT/'src/iotj/candidates'))
        import eval_models as EM
        import a1_main
        import cf_unified

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path=Path(tmp)
            rng=np.random.default_rng(20261123)
            K,D_dim=6,64
            W0=rng.standard_normal((K,D_dim)).astype(np.float32)*0.1
            b0=np.zeros(K,dtype=np.float32)

            # Create synthetic feature cache matching f_cache.run_one output schema (including t_enr)
            n_tr,n_enr,n_vis,n_sc=240,60,60,120
            t0=1460000000.0
            cache_file=tmp_path/'P001.npz'
            np.savez(
                cache_file,
                W=W0,b=b0,
                F_tr=rng.standard_normal((n_tr,D_dim)).astype(np.float32),
                y_tr=rng.integers(0,K,size=n_tr,dtype=np.int16),
                t_tr=(t0+np.arange(n_tr)*10.0).astype(np.float64),
                F_enr=rng.standard_normal((n_enr,D_dim)).astype(np.float32),
                y_enr=rng.integers(0,K,size=n_enr,dtype=np.int16),
                t_enr=(t0+3600.0+np.arange(n_enr)*10.0).astype(np.float64),
                F_vis_identity=rng.standard_normal((n_vis,D_dim)).astype(np.float32),
                y_vis=rng.integers(0,K,size=n_vis,dtype=np.int16),
                t_vis=(t0+7200.0+np.arange(n_vis)*10.0).astype(np.float64),
                F_sc_identity=rng.standard_normal((n_sc,D_dim)).astype(np.float32),
                F_sc_x60=rng.standard_normal((n_sc,D_dim)).astype(np.float32),
                y_sc=rng.integers(0,K,size=n_sc,dtype=np.int16),
                t_sc=(t0+3*14400.0+np.arange(n_sc)*10.0).astype(np.float64),
            )
            spl_dir=tmp_path/'split'/'CAPTURE-24'
            spl_dir.mkdir(parents=True,exist_ok=True)
            np.savez(spl_dir/'P001.npz',stream=np.repeat(np.arange(4,dtype=np.int32),n_tr//4))
            uni_dir=tmp_path/'unified'/'CAPTURE-24'
            uni_dir.mkdir(parents=True,exist_ok=True)
            np.savez(uni_dir/'P001.npz',t=(t0+np.arange(n_tr)*10.0).astype(np.float64))

            old_spl,old_uni=a1_main.C.SPL,a1_main.C.UNI
            a1_main.C.SPL=tmp_path/'split'
            a1_main.C.UNI=tmp_path/'unified'
            try:
                with np.load(cache_file) as Zu:
                    required_keys={'W','b','F_tr','y_tr','t_tr','F_enr','y_enr','t_enr','F_vis_identity','y_vis','t_vis','F_sc_identity','y_sc','t_sc'}
                    self.assertTrue(required_keys.issubset(set(Zu.files)))

                    # Verify cut_masks uses t_enr without KeyError and produces valid boolean masks
                    masks=a1_main.cut_masks('CAPTURE-24',Zu,'P001')
                    self.assertIsNotNone(masks)
                    mtr,menr,mlate=masks
                    self.assertEqual(len(mtr),n_tr)
                    self.assertEqual(len(menr),n_enr)
                    self.assertEqual(len(mlate),n_sc)

                    # Verify linear head training and two-step standardization gain calculation
                    trained=self.m.train_linear(Zu['F_tr'],Zu['y_tr'].astype(int),W0,b0,None,27,0.02,(3,))
                    W_p,b_p=trained[3]
                    pS=self.m.lin(Zu['F_sc_identity'],W0,b0).argmax(1)
                    pP=self.m.lin(Zu['F_sc_identity'],W_p,b_p).argmax(1)
                    y_eval=np.repeat(np.arange(K),20)
                    tc=np.full(K,10,dtype=int)
                    g=cf_unified.gain(pS,pP,y_eval,tc,K)
                    self.assertTrue(all(k in g for k in ('obs','seen','std','tv')))
                    self.assertTrue(all(np.isfinite(g[k]) for k in ('obs','seen','std','tv')))

                    # Verify a1_main fit_cells, score, and summarize (including distinct Gh/Pf vs S_fwd pairs)
                    pop=np.full(K,1.0/K)
                    tot=np.ones((24,K),dtype=float)
                    own=np.zeros((24,K),dtype=float)
                    A_tbl=self.m.table(tot,own,pop)
                    cfg={k:(1,0.02) for k in ('Sh','Sah','P','Pf')}
                    M_fit=a1_main.fit_cells(Zu['F_tr'],Zu['y_tr'].astype(int),Zu['t_tr'],W0,b0,pop,A_tbl,27,'CAPTURE-24',K,cfg)
                    T_mat=self.m.trans_matrix([(Zu['t_enr'],Zu['y_enr'])],K,10.0)
                    m_sc,cf_sc=a1_main.score(
                        Zu['F_sc_identity'],Zu['t_sc'],Zu['y_sc'].astype(int),
                        Zu['F_vis_identity'],Zu['t_vis'],None,
                        W0,b0,M_fit,A_tbl,pop,10,T_mat,'CAPTURE-24',K,True,self.m.CELLS_CLOCK
                    )
                    rows=[dict(u=f'P00{idx}',ev=dict(orig=(m_sc,cf_sc))) for idx in (1,2,3)]
                    summary=a1_main.summarize(rows,self.m.CELLS_CLOCK,K,0)
                    self.assertIn('Gh_unsmoothed-S_fwd',summary['orig']['pairs'])
                    self.assertIn('Pf_unsmoothed-S_fwd',summary['orig']['pairs'])
            finally:
                a1_main.C.SPL,a1_main.C.UNI=old_spl,old_uni

            # Verify TBResNet1DBN -> _net round-trip used by tb_wrap.py and ff_post.py
            net=EM.TBResNet1DBN(K).cpu().eval()
            sd={k:v.cpu() for k,v in net.state_dict().items()}
            rebuilt=EM._net(sd,K).cpu().eval()
            x=torch.randn(4,3,1,300)
            with torch.no_grad():
                np.testing.assert_allclose(net(x).numpy(),rebuilt(x).numpy(),atol=1e-6)

    def test_cache_failure_and_missing_model_exit_codes(self):
        import contextlib
        import io
        import json
        import tempfile
        import torch
        sys.path.insert(0,str(ROOT/'src/iotj/preprocessing'))
        sys.path.insert(0,str(ROOT/'src/iotj/calibration'))
        sys.path.insert(0,str(ROOT/'src/iotj/personalization'))
        sys.path.insert(0,str(ROOT/'src/iotj/candidates'))
        sys.path.insert(0,str(ROOT/'src/iotj/testbed/evaluation'))
        import eval_models as EM
        import f_cache as FC
        import fy_cache as FY
        import b0_cache as B0
        import a1_main

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path=Path(tmp)
            rng=np.random.default_rng(20261123)
            K=6
            n_tr,n_enr,n_vis,n_sc=240,60,60,120
            N=n_tr+n_enr+n_vis+n_sc
            t0=1460000000.0
            X=rng.standard_normal((N,300,3)).astype(np.float32)
            t=np.r_[
                t0+np.arange(n_tr)*10.0,
                t0+3600.0+np.arange(n_enr)*10.0,
                t0+7200.0+np.arange(n_vis)*10.0,
                t0+3*14400.0+np.arange(n_sc)*10.0,
            ].astype(np.float64)
            yk=rng.integers(0,K,size=N,dtype=np.int16)
            part=np.r_[
                np.zeros(n_tr,dtype=np.int8),
                np.ones(n_enr,dtype=np.int8),
                np.full(n_vis,2,dtype=np.int8),
                np.full(n_sc,3,dtype=np.int8),
            ]
            stream=np.zeros(N,dtype=np.int32)
            day=np.zeros(N,dtype=np.int16)

            uni_dir=tmp_path/'processed'/'unified'/'CAPTURE-24'
            spl_dir=tmp_path/'processed'/'split'/'CAPTURE-24'
            pfl_dir=tmp_path/'clients'/'TB_C24v2'
            out_dir=tmp_path/'derived'/'main'/'fcache'
            mod_dir=tmp_path/'models'
            for d in (uni_dir,spl_dir,pfl_dir,out_dir,mod_dir):
                d.mkdir(parents=True,exist_ok=True)
            np.savez(uni_dir/'P001.npz',X=X,t=t)
            np.savez(spl_dir/'P001.npz',yk=yk,part=part,stream=stream,day=day)
            (spl_dir/'split_meta.json').write_text(json.dumps(dict(classes=list(range(K)),eval_users=['P001'])),encoding='utf-8')
            (pfl_dir/'clients.json').write_text(json.dumps(dict(num_classes=K,num_clients=1,clients=[dict(cid=0,user='P001',eval=True)])),encoding='utf-8')

            old_uni,old_spl=FC.C.UNI,FC.C.SPL
            old_pfl=FC.M.D.PFL_DS
            old_out=FC.OUT
            old_mf=FC.model_file
            old_b0_users=B0.Gp.users_of
            old_b0_fc=B0.FC
            old_b0_final=B0.Gp.FINAL
            buf=io.StringIO()
            try:
                FC.C.UNI=tmp_path/'processed'/'unified'
                FC.C.SPL=tmp_path/'processed'/'split'
                FC.M.D.PFL_DS=pfl_dir
                FC.OUT=out_dir
                FC.model_file=lambda base,seed: mod_dir/base/f'seed{seed}'/'G_sbn.pt'

                with contextlib.redirect_stdout(buf),contextlib.redirect_stderr(buf):
                    # 1. Missing model must return non-zero (rc == 1) and record failure
                    rc_missing=FC.main(['--bases','v3','--seeds','0'])
                    self.assertEqual(rc_missing,1)
                    self.assertTrue((out_dir/'failures'/'v3_0_model.json').exists())

                    # fy_cache and b0_cache must also return non-zero when required models are missing
                    FY.Y.FOLDS.clear()
                    FY.Y.FOLD_OF.clear()
                    rc_fy_missing=FY.main(['ffy','--seeds','0'])
                    self.assertEqual(rc_fy_missing,1)

                    B0.Gp.users_of=lambda ds: ['P001']
                    B0.FC=tmp_path/'b0_fc'
                    B0.Gp.FINAL=tmp_path/'b0_final'
                    rc_b0_missing=B0.main(['main','--datasets','ExtraSensory','--bases','S','--seeds','0'])
                    self.assertEqual(rc_b0_missing,1)

                    # Verify unified CLI (run.py) receives non-zero exit code when cache generation fails
                    r_cli=run_py(ROOT/'run.py','--data-root',tmp_path,'features','--dataset','capture24','--cohort','unseen','--seeds','0')
                    self.assertNotEqual(r_cli.returncode,0)

                    # 2. Save a valid synthetic G_sbn.pt model and test fault injection in run_one
                    mf_v3=FC.model_file('v3',0)
                    mf_v3.parent.mkdir(parents=True,exist_ok=True)
                    net=EM.TBResNet1DBN(K).cpu().eval()
                    torch.save({k:v.cpu() for k,v in net.state_dict().items()},mf_v3)

                    orig_run_one=FC.run_one
                    def failing_run_one(base,seed,user):
                        raise ValueError('injected synthetic failure')
                    FC.run_one=failing_run_one
                    try:
                        rc_fail=FC.main(['--bases','v3','--seeds','0'])
                        self.assertEqual(rc_fail,1)
                        self.assertTrue((out_dir/'failures'/'v3_0_P001.json').exists())
                    finally:
                        FC.run_one=orig_run_one

                    # 3. Full f_cache.main -> run_one production execution + idempotent re-run
                    rc_ok=FC.main(['--bases','v3','--seeds','0'])
                    self.assertEqual(rc_ok,0)
                    npz_out=out_dir/'v3'/'fed0'/'P001.npz'
                    self.assertTrue(npz_out.exists())
                    with np.load(npz_out) as Zu:
                        self.assertIn('t_enr',Zu.files)
                        old_a1_spl,old_a1_uni=a1_main.C.SPL,a1_main.C.UNI
                        a1_main.C.SPL,a1_main.C.UNI=FC.C.SPL,FC.C.UNI
                        try:
                            masks=a1_main.cut_masks('CAPTURE-24',Zu,'P001')
                            self.assertIsNotNone(masks)
                        finally:
                            a1_main.C.SPL,a1_main.C.UNI=old_a1_spl,old_a1_uni

                    # Re-running when all expected caches are already completed must return 0
                    rc_idempotent=FC.main(['--bases','v3','--seeds','0'])
                    self.assertEqual(rc_idempotent,0)
            finally:
                FC.C.UNI,FC.C.SPL=old_uni,old_spl
                FC.M.D.PFL_DS=old_pfl
                FC.OUT=old_out
                FC.model_file=old_mf
                B0.Gp.users_of=old_b0_users
                B0.FC=old_b0_fc
                B0.Gp.FINAL=old_b0_final
                FC._cache.clear()

    def test_no_placeholder_or_cjk_contamination(self):
        import re
        pat=re.compile(r'[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]')
        banned='Experiment' + ' status'
        for p in ROOT.rglob('*'):
            if p.is_file() and p.suffix in {'.py','.json','.md','.txt','.csv'} and 'results' not in p.parts:
                txt=p.read_text(encoding='utf-8')
                self.assertNotIn(banned,txt,f'Placeholder in {p.relative_to(ROOT)}')
                self.assertNotIn('\x0b',txt,f'Control char in {p.relative_to(ROOT)}')
                self.assertIsNone(pat.search(txt),f'CJK/fullwidth char in {p.relative_to(ROOT)}')

if __name__=='__main__':unittest.main()
