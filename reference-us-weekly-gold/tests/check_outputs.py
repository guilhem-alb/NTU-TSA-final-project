from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1]/'results'
weekly=pd.read_csv(P/'weekly_transforms.csv',index_col=0,parse_dates=True)
assert (weekly.loc[:'2018'].shape[0],weekly.loc['2019':].shape[0])==(365,365)
assert len(weekly)==730 and not weekly.isna().any().any()
assert (weekly.index.to_series().diff().dropna().dt.days==7).all()
grid=pd.read_csv(P/'VARMA_grid.csv')
assert len(grid)==72 and grid.query("block=='all' and q==0").status.eq('ok').all()
fore=pd.read_csv(P/'VARMA_all_forecasts.csv',parse_dates=['week'])
for _,d in fore.groupby(['block','p','q']):
    assert len(d)==365
    assert np.array_equal(d.week.to_numpy(),weekly.loc['2019':].index.to_numpy())
    assert np.allclose(d.actual,weekly.loc['2019':,'GLD'])
assert len(pd.read_csv(P/'correlation_stability.csv'))==10
print('Verified split, time grid, all forecast date/target matches, order grid, and relationship outputs.')
adv=pd.read_csv(P/'recurrent_forecasts.csv',parse_dates=['week'])
assert len(adv)==2*2*4*365
for _,d in adv.groupby(['target','features','model']):
    assert np.array_equal(d.week.to_numpy(),weekly.loc['2019':].index.to_numpy())
    y=weekly.loc['2019':,'GLD'].to_numpy()
    assert np.allclose(d.actual,abs(y) if d.target.iloc[0]=='magnitude' else y)
assert pd.read_csv(P/'fft_periodogram.csv').shape[0]==2
assert pd.read_csv(P/'spectral_equity_sensitivity.csv').shape[0]==24
print('Verified neural forecast dates, denominators, targets, and spectral outputs.')
wave=pd.read_csv(P/'wavelet_band_sensitivity.csv')
assert len(wave)==108 and wave.cells.gt(0).all() and wave['median'].between(-1,1).all()
main=wave.query("lo_weeks == 8")
assert (main.query("model == 'raw' and period == '2019–25'")['median']>0).all()
assert (main.query("model == 'partial'")['median']<0).all()
print('Verified wavelet summaries, nine smoothing settings, and the main band sign check.')
allw=pd.read_csv(P/'wavelet_all_pairs.csv')
assert len(allw)==28*9*6 and allw.cells.gt(0).all()
assert allw['median'].between(-1,1).all()
assert len(allw[['a','b']].drop_duplicates())==28
adjw=pd.read_csv(P/'wavelet_GLD_adjusted.csv')
assert len(adjw)==7*9*6 and adjw['median'].between(-1,1).all()
assert (allw.query("a=='GLD' and b in ['WTI','Brent'] and lo==26 and era=='2019–25'")['median']>0).all()
print('Verified all 28 raw pairs, seven GLD conditional comparisons, and the oil sensitivity summary.')
uu=pd.read_csv(P/'all_series_univariate_orders.csv')
assert len(uu)==16 and set(uu['series'])==set(weekly.columns)
r0=pd.read_csv(P/'oil_VAR_residual_grid.csv')
assert len(r0)==28 and set(r0.p)==set(range(7))
of=pd.read_csv(P/'oil_VAR_forecasts.csv',parse_dates=['week'])
assert len(of)==1460
for _,dd in of.groupby('block'):
    assert np.array_equal(dd.week.to_numpy(),weekly.loc['2019':].index.to_numpy())
    assert np.allclose(dd.actual,weekly.loc['2019':,'GLD'])
print('Verified all eight univariate series and the oil model / residual grid.')
root=P.parent
macro=pd.read_csv(root/'data'/'macro_weekly_input.csv')
assert (pd.to_datetime(macro.release_date)<=pd.to_datetime(macro.Origin)).all()
assert (pd.to_datetime(macro.BTC_observation)<pd.to_datetime(macro.Origin)).all()
hist=pd.read_csv(P/'macro_forecasts.csv',parse_dates=['week'])
assert len(hist)==7*5*365
for _,dd in hist.groupby(['block','p']):
    assert np.array_equal(dd.week.to_numpy(),weekly.loc['2019':].index.to_numpy())
    assert np.allclose(dd.actual,weekly.loc['2019':,'GLD'])
print('Verified macro release dates, Bitcoin cutoffs, and common out-of-sample targets.')
roll=pd.read_csv(P/'rollout_predictions.csv',parse_dates=['origin','target_end','fit_end'])
assert len(roll)==3*8*3*353 and (roll.fit_end<=roll.origin).all()
assert ((roll.target_end-roll.origin).dt.days.eq(7*roll.horizon)).all()
for _,d in roll.groupby('horizon'):
    h=int(d.horizon.iloc[0])
    expected=weekly.GLD.rolling(h).sum().reindex(d.target_end)
    assert np.allclose(expected,d.actual_cumulative)
assert roll.groupby(['scheme','model','horizon']).origin.nunique().eq(353).all()
print('Verified rollout origin dates, fit cutoffs, and cumulative targets at every horizon.')
nr=pd.read_csv(P/'neural_rollout_predictions.csv',parse_dates=['origin','target_end'])
assert len(nr)==4*2*2*3*353
for (h,_,_,_),a in nr.groupby(['horizon','block','method','model']):
    b=roll.query("horizon==@h and model=='Zero return' and scheme=='fixed'")
    assert np.array_equal(a.origin.to_numpy(),b.origin.to_numpy())
    assert np.array_equal(a.target_end.to_numpy(),b.target_end.to_numpy())
    assert np.allclose(a.actual,b.actual_cumulative)
assert len(pd.read_csv(P/'neural_rollout_added_macro.csv'))==2
print('Verified neural rollout and classical rollout share exactly the same origins and targets.')
wp=pd.read_csv(P/'wpd_forecasts.csv',parse_dates=['origin','target_end','latest_residual_end'])
assert len(wp)==2*8*3*353
known=wp.dropna(subset=['latest_residual_end'])
assert (known.latest_residual_end<=known.origin).all()
assert (known.latest_residual_end==known.origin).all()
for h,d in wp.groupby('h'):
    expected=weekly.GLD.rolling(int(h)).sum().reindex(d.target_end)
    assert np.allclose(expected,d.actual)
    assert (d.target_end-d.origin).dt.days.eq(7*int(h)).all()
print('Verified WPD targets and all residual availability cutoffs.')
ex=pd.read_csv(P/'expanded_VARIMA_forecasts.csv',parse_dates=['date'])
gg=pd.read_csv(P/'expanded_VARIMA_grid.csv')
assert len(gg)==5*4*3 and set(gg.n.dropna())=={197}
for _,a in ex.groupby(['block','p','q']):
    b=weekly.loc['2019':,'GLD']
    assert np.array_equal(a.date.to_numpy(),b.index.to_numpy()) and np.allclose(a.actual,b.to_numpy())
ew=pd.read_csv(P/'expanded_wavelet_pairs.csv')
assert len(ew)==66*2*3 and ew.cells.gt(0).all()
assert ew[['a','b']].drop_duplicates().shape[0]==66
sc=pd.read_csv(P/'release_scorecard.csv')
assert sc.loc[sc.panel.str.startswith('C:'),'evaluation_n'].eq(353).all()
assert sc.loc[~sc.panel.str.startswith('C:'),'evaluation_n'].eq(365).all()
print('Verified the expanded VARIMA dates, 66 wavelet pairs, and the grouped release scorecard.')
