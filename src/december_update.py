"""Score Las Vegas' preserved edition; describe Qatar as retrospective only."""
from pathlib import Path
import hashlib,json
import pandas as pd
from recent_races import score
ROOT=Path(__file__).resolve().parents[1]
def evaluate_latest(data,predictions):
    target=ROOT/'forecasts/2026-11-10_preweekend_podium_forecast.csv'
    hashes=json.loads((ROOT/'forecasts/integrity_manifest.json').read_text())['sha256']
    assert hashlib.sha256(target.read_bytes()).hexdigest()==hashes[target.name]
    saved=pd.read_csv(target)
    actual=data[(data.season==2026)&data.raceDate.eq(pd.Timestamp(saved.race_date.iloc[0]))]
    if actual.empty or actual.position.le(3).sum()!=3:raise ValueError('Complete Las Vegas results unavailable')
    result=pd.DataFrame([score(saved,actual,'las_vegas_2026')])
    result.to_csv(ROOT/'reports/las_vegas_2026_evaluation.csv',index=False)
    previous=pd.read_csv(ROOT/'reports/recent_race_evaluation.csv')
    pd.concat([previous[previous.edition.ne('las_vegas_2026')],result],ignore_index=True).to_csv(ROOT/'reports/recent_race_evaluation.csv',index=False)
    qatar=data[(data.season==2026)&data.raceDate.eq('2026-11-29')]
    if qatar.empty:raise ValueError('Qatar results unavailable')
    q=predictions[(predictions.season==2026)&pd.to_datetime(predictions.raceDate).eq('2026-11-29')].copy()
    q['evaluation_status']='Retrospective rolling backtest; no saved pre-race Qatar edition'
    q.to_csv(ROOT/'reports/qatar_2026_retrospective_driver_evaluation.csv',index=False)
    summary=[]
    for method,g in q.groupby('model'):
        ordered=g.sort_values(['p_podium','driver'],ascending=[False,True])
        summary.append({'model':method,'race':'Qatar Grand Prix','race_date':'2026-11-29','evaluation_status':'Retrospective rolling backtest; not an issued forecast','podium_hits_of_3':int(ordered.head(3).actual_podium.sum()),'brier':float(((g.p_podium-g.actual_podium)**2).mean()),'predicted_shortlist':'; '.join(ordered.head(3).driver)})
    qs=pd.DataFrame(summary);qs.to_csv(ROOT/'reports/qatar_2026_retrospective_evaluation.csv',index=False)
    (ROOT/'reports/forecast_audit_2026-12-01.json').write_text(json.dumps({'evaluated_on':'2026-12-01','las_vegas_forecast_file':str(target.relative_to(ROOT)),'sha256':hashes[target.name],'qatar_status':'No pre-race forecast artifact existed; rolling backtest uses only earlier-race training data','model_settings':'Unchanged random forest selected on 2024','next_forecast_training_latest_race':'2026-11-29','source':'FastF1 Ergast interface / Jolpica'},indent=2))
    return result,qs,qatar.sort_values('position')[['givenName','familyName','position']].head(3)
