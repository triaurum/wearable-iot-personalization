"""Command-line entry points for preprocessing, training and evaluation."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'src/iotj'
DATASETS = {'capture24': 'CAPTURE-24', 'extrasensory': 'ExtraSensory', 'paaws': 'PAAWSFL'}


def execute(script, arguments=(), env=None, dry=False):
    path = (ROOT / script).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise FileNotFoundError(script)
    command = [sys.executable, '-X', 'utf8', str(path), *map(str, arguments)]
    print('Running:', path.relative_to(ROOT).as_posix(), *arguments, flush=True)
    if dry: return
    child = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    child['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(ROOT/'src'), child.get('PYTHONPATH', '')])
    child.update(env or {})
    subprocess.run(command, cwd=path.parent, env=child, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, help='dataset/cache directory (default: data/)')
    parser.add_argument('--paaws-zip', type=Path, help='original PAAWS FreeLiving archive (default: PAAWSFL_ZIP or data/raw/paaws/FreeLiving.zip)')
    parser.add_argument('--dry-run', action='store_true', help='display commands without reading data or running experiments')
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('preprocess', 'train', 'features'):
        p = commands.add_parser(command)
        p.add_argument('--dataset', choices=[*DATASETS, 'all'], default='all')
        p.add_argument('--workers', type=int, default=6)
        if command != 'preprocess':
            p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
            p.add_argument('--cohort', choices=['participating', 'unseen'], default='participating')
            p.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p = commands.add_parser('evaluate')
    p.add_argument('--analysis', choices=['candidates', 'deployment', 'mirror', 'time-gap', 'controls', 'standardization'], required=True)
    p.add_argument('--workers', type=int, default=8)
    p = commands.add_parser('tables', help='render the bundled published summary tables')
    p.add_argument('--source', choices=['published', 'computed'], default='published')
    p = commands.add_parser('export', help='export metrics from completed experiments')
    p = commands.add_parser('figures', help='render quantitative figures from published summaries')
    p.add_argument('--figures', type=int, nargs='+', choices=range(1, 7), default=list(range(1, 7)))
    p.add_argument('--source', choices=['published', 'computed'], default='published')
    p = commands.add_parser('reproduce', help='run the complete raw-data reproduction workflow')
    p.add_argument('--plan', action='store_true')
    p.add_argument('--from-stage', default='preprocess')
    p.add_argument('--to-stage', default='export')
    p.add_argument('--workers', type=int, default=8)
    p = commands.add_parser('revision', help='run additional experiments in the revised paper')
    p.add_argument('study', choices=['prepare', 'wrist', 'fedala', 'forward', 'mirror-axes', 'wrist-switching'])
    p.add_argument('--check-inputs', action='store_true', help='validate inputs for wrist, fedala or forward')
    p.add_argument('--strict-reference', action='store_true', help='require agreement with the original published values')
    p = commands.add_parser('script', help='run an individual experiment module')
    p.add_argument('path')
    p.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    data = (args.data_root or Path(os.environ.get('IOTJ_DATA_ROOT', str(ROOT/'data')))).expanduser().resolve()
    os.environ['IOTJ_DATA_ROOT'] = str(data)
    # Dedicated variables prevent inherited paths from another experiment from
    # changing the chosen repository layout.
    os.environ['V2_STORE'] = str(data/'processed')
    os.environ['V2_UNIFIED'] = str(data/'processed/unified')
    paaws_zip = (args.paaws_zip or Path(os.environ.get('PAAWSFL_ZIP', str(data/'raw/paaws/FreeLiving.zip')))).expanduser().resolve()
    os.environ['PAAWSFL_ZIP'] = str(paaws_zip)
    os.environ['PAAWSFL_RAW30'] = str(data/'intermediates/paaws_30hz')
    def run(stage, file, *values, env=None):
        execute('src/iotj/'+stage+'/'+file, values, env, args.dry_run)
    selected = list(DATASETS) if getattr(args, 'dataset', None) == 'all' else [getattr(args, 'dataset', None)]
    if args.command == 'preprocess':
        shared = [DATASETS[x] for x in selected if x in ('capture24', 'extrasensory')]
        if shared:
            run('preprocessing', 'prep_v2.py', *shared, '--workers', args.workers)
            run('preprocessing', 'split_v2.py', *shared)
            run('preprocessing', 'to_pfllib_v2.py', *shared)
        if 'extrasensory' in selected:
            run('extrasensory', 'split_essp.py')
            run('extrasensory', 'to_pfl_essp.py')
        if 'paaws' in selected:
            run('paaws','paawsfl_raw.py', paaws_zip, data/'intermediates/paaws_30hz','--workers',args.workers)
            run('paaws','paawsfl_sync.py','--workers',args.workers)
            run('paaws','paawsfl_win.py','--workers',args.workers)
            run('paaws','paawsfl_split.py')
            run('paaws','paawsfl_pfllib.py')
    elif args.command == 'train':
        for dataset in selected:
            if dataset=='extrasensory' and args.cohort=='unseen': continue
            for seed in args.seeds:
                if dataset=='capture24':
                    if args.cohort=='participating':
                        if seed==0: run('calibration','fed_unit.py','F1')
                        run('global_training','train_v3.py',seed)
                    else:
                        for fold in args.folds: run('personalization','ff_unit.py',fold,seed)
                elif dataset=='extrasensory':
                    run('baselines','train_unit.py',f'fed:ExtraSensory:{seed}')
                    run('extrasensory','essp_unit.py',seed)
                elif args.cohort=='participating': run('paaws','paawsfl_train.py','fl',seed)
                else:
                    for fold in args.folds: run('paaws','paawsfl_train.py','ffl',seed,fold)
    elif args.command == 'features':
        for dataset in selected:
            if dataset=='capture24':
                if args.cohort=='participating':
                    for seed in args.seeds:
                        source=ROOT/f'results/global_training/models/seed{seed}/CAPTURE-24/G_sbn.pt'
                        target=ROOT/f'results/model_selection/models/v3/seed{seed}/CAPTURE-24/G_sbn.pt'
                        if not args.dry_run:
                            target.parent.mkdir(parents=True,exist_ok=True)
                            if target.exists() and source.read_bytes()!=target.read_bytes():raise FileExistsError(target)
                            if not target.exists():shutil.copyfile(source,target)
                    run('preprocessing','infer_v2.py',env={'V2_MODELS':str(ROOT/'results/global_training/models'),'V2_INFER':str(data/'derived/infer'),'V2_TRAIN':str(ROOT/'results/global_training/train_algos_empty')})
                    run('personalization','f_cache.py',env={'F_BASES':'v3','F_SEEDS':','.join(map(str,args.seeds))})
                else:run('personalization','fy_cache.py','ffy','--seeds',','.join(map(str,args.seeds)))
            elif dataset=='extrasensory':
                run('preprocessing','infer_v2.py',env={'V2_MODELS':str(ROOT/'results/baselines/models'),'V2_INFER':str(data/'derived/infer'),'V2_TRAIN':str(ROOT/'results/global_training/train_algos_empty')})
                run('candidates','b0_cache.py','main','--datasets','ExtraSensory','--bases','S','--seeds',','.join(map(str,args.seeds)))
                for seed in args.seeds:run('extrasensory','essp_cache.py','--seed',seed)
            else:run('paaws','paawsfl_feat.py','--variants','fl' if args.cohort=='participating' else 'ffl','--seeds',','.join(map(str,args.seeds)))
    elif args.command=='evaluate':
        if args.analysis=='candidates':
            for base in ('v3','ffy'):
                for seed in range(3):run('candidates','a1_main.py','only','CAPTURE-24',base,seed,args.workers)
            for seed in range(3):run('candidates','a1_main.py','only','ExtraSensory','S',seed,args.workers)
            run('extrasensory','essp_a1.py','--base','Ssp','--seeds','0,1,2',args.workers)
            run('extrasensory','c24_same_late_ffy.py',args.workers)
            run('sensing','sens_feat.py','--bases','v3,ffy','--seeds','0,1,2')
            run('sensing','sens_main.py',args.workers,'--bases','v3,ffy')
            run('paaws','paawsfl_main.py',args.workers)
        elif args.analysis=='deployment':run('decomposition','run.py','--workers',args.workers)
        elif args.analysis in ('mirror','time-gap'):
            run('paired_evaluation','run.py','--freeze')
            run('paired_evaluation','run.py','--phase','gap' if args.analysis=='time-gap' else 'mirror','--workers',min(args.workers,4) if args.analysis=='mirror' else args.workers)
            run('paired_evaluation','summarize.py')
        elif args.analysis=='controls':run('controlled_comparisons','run.py','--workers',args.workers)
        else:run('candidates','cf_unified_ffy.py')
    elif args.command=='export':execute('scripts/export_results.py',dry=args.dry_run)
    elif args.command == 'tables':
        if args.source == 'published':
            execute('scripts/render_tables.py', dry=args.dry_run)
            execute('scripts/revision_tables.py', dry=args.dry_run)
        else:
            execute('scripts/export_reproduction.py', ['--prepare'], dry=args.dry_run)
            execute('scripts/revision_tables.py', env={'IOTJ_REVISION_DATA': str(ROOT / 'results/reproduction/data/revision')}, dry=args.dry_run)
            execute('scripts/export_reproduction.py', dry=args.dry_run)
    elif args.command == 'reproduce':
        options = ['--from-stage', args.from_stage, '--to-stage', args.to_stage, '--workers', args.workers]
        if args.plan or args.dry_run:
            options.append('--plan')
        execute('scripts/reproduce.py', options)
    elif args.command == 'figures':
        for number in (1, 2):
            if number in args.figures:
                execute(f'scripts/draw_fig{number}.py', dry=args.dry_run)
        quantitative = [number for number in args.figures if number >= 3]
        if quantitative:
            source = ROOT / ('results/reproduction/data' if args.source == 'computed' else 'assets/published')
            environment = {'IOTJ_FIGURE_DATA': str(source), 'IOTJ_FIGURE_SOURCE': args.source}
            execute('scripts/plot_figures.py', ['--figures', *quantitative], env=environment, dry=args.dry_run)
    elif args.command == 'revision':
        analyses = {'wrist': 'wrist/run.py', 'fedala': 'fedala/run_fedala.py',
                    'forward': 'forward/run_strict_forward.py', 'mirror-axes': 'mirror_axes.py',
                    'wrist-switching': 'wrist_switching.py'}
        if args.check_inputs and args.study not in ('wrist', 'fedala', 'forward'):
            parser.error('--check-inputs applies to wrist, fedala or forward')
        if args.study == 'prepare':
            for method in ('FedROD', 'Ditto', 'FedALA'):
                for seed in range(3):
                    run('baselines', 'train_unit.py', f'pfl:{method}:{seed}')
            run('preprocessing', 'infer_v2.py', env={
                'V2_MODELS': str(ROOT / 'results/global_training/models'),
                'V2_INFER': str(data / 'derived/infer'),
                'V2_TRAIN': str(data / 'derived/train_algos')})
            run('candidates', 'b0_cache.py', 'main', '--datasets', 'CAPTURE-24', '--bases', 'Sa')
            for seed in range(3):
                run('candidates', 'a1_main.py', 'only', 'CAPTURE-24', 'Sa', seed, 8)
            run('standardization', 'run.py', '--capture-replay')
        else:
            options = ['--dry-check'] if args.check_inputs else []
            if args.strict_reference:
                options.append('--strict-reference')
            run('revision', analyses[args.study], *options)
    else:execute(args.path,args.arguments,dry=args.dry_run)

if __name__=='__main__':main()
