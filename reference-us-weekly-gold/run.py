from pathlib import Path
import os,sys,subprocess
ROOT=Path(__file__).resolve().parent
out=ROOT/'results'
out.mkdir(exist_ok=True)
if not (ROOT/'data'/'weekly_input.csv').exists():
    raise SystemExit('Missing data/weekly_input.csv. Run python src/fetch_data.py first.')
if not (ROOT/'data'/'oil_weekly_input.csv').exists():
    raise SystemExit('Missing data/oil_weekly_input.csv. Run python src/build_oil_input.py first.')
if not (ROOT/'data'/'macro_weekly_input.csv').exists():
    raise SystemExit('Missing data/macro_weekly_input.csv. Run python src/build_macro_input.py first.')
env=os.environ.copy()
env.setdefault('MPLCONFIGDIR',str(out/'.mpl-cache'))
env['OPENBLAS_NUM_THREADS']='1'
env.setdefault('PYTHONWARNINGS','ignore')
for name in ['diagnostics','orders','oil_tsa','relationships','robustness','recurrent','spectrum','wavelet','wavelet_all','macro_btc_tsa','rollout','rollout_subperiod','neural_rollout','wpd_residual','expanded_panel_checks','release_scorecard']:
    with (out/f'{name}.txt').open('w',encoding='utf-8') as log:
        subprocess.run([sys.executable,str(ROOT/'src'/f'{name}.py')],cwd=ROOT,env=env,stdout=log,check=True)
    print(f'Finished {name}: results/{name}.txt')
subprocess.run([sys.executable,str(ROOT/'tests'/'check_outputs.py')],cwd=ROOT,env=env,check=True)
