"""Export metrics from a completed deployment experiment."""
from pathlib import Path
import csv
import json

ROOT=Path(__file__).resolve().parent.parent

def main():
    source=ROOT/'results/decomposition/summary.json'
    if not source.is_file():raise FileNotFoundError('Run evaluate --analysis deployment first.')
    summary=json.loads(source.read_text(encoding='utf8'))
    output=ROOT/'results/metrics';output.mkdir(parents=True,exist_ok=True)
    with (output/'candidate_metrics.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(['dataset','cohort','phase','condition','participants','candidate','accuracy','balanced_accuracy','macro_f1'])
        for r in summary['user_seed_mean']:
            for candidate,m in r['mean'].items():writer.writerow([r['ds'],r['base'],r['phase'],r['condition'],r['n'],candidate,*m])
    with (output/'paired_comparisons.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(['dataset','cohort','phase','condition','participants','comparison','difference','ci_lower','ci_upper'])
        for r in summary['user_seed_mean']:
            for name,s in r['pairs'].items():writer.writerow([r['ds'],r['base'],r['phase'],r['condition'],r['n'],name,s['v'],*s['ci']])
    print('Exported results/metrics/candidate_metrics.csv and paired_comparisons.csv')

if __name__=='__main__':main()
