"""Evaluate the unchanged Brazil edition and audit its integrity."""
from pathlib import Path
import hashlib,json
import pandas as pd
from recent_races import score
ROOT=Path(__file__).resolve().parents[1]
def evaluate_brazil(data):
    target=ROOT/'forecasts/2026-11-02_preweekend_podium_forecast.csv'
    expected=json.loads((ROOT/'backups/2026-11-10-before-refresh/forecast_sha256.json').read_text())[target.name]
    assert hashlib.sha256(target.read_bytes()).hexdigest()==expected
    saved=pd.read_csv(target)
    actual=data[(data.season==2026)&data.raceDate.eq('2026-11-08')].copy()
    if actual.empty or actual.position.le(3).sum()!=3:raise ValueError('Complete Brazil results unavailable')
    result=score(saved,actual,'brazil_2026')
    comparison=pd.DataFrame([result]);comparison.to_csv(ROOT/'reports/brazil_2026_evaluation.csv',index=False)
    previous=pd.read_csv(ROOT/'reports/recent_race_evaluation.csv')
    previous=previous[previous.edition.ne('brazil_2026')]
    pd.concat([previous,comparison],ignore_index=True).to_csv(ROOT/'reports/recent_race_evaluation.csv',index=False)
    audit={'evaluated_on':'2026-11-10','forecast_file':str(target.relative_to(ROOT)),'saved_forecast_sha256':expected,'forecast_unchanged':True,'actual_race_date':'2026-11-08','status':'Preserved pre-race forecast; no retrospective refit for scoring','method':'Unchanged random forest selected using 2024; next forecast refits through Brazil','source':'FastF1 Ergast interface / Jolpica-F1'}
    (ROOT/'reports/forecast_audit_2026-11-10.json').write_text(json.dumps(audit,indent=2))
    return comparison
