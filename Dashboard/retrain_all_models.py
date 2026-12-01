from __future__ import annotations
from pathlib import Path
import zipfile, shutil, json, sys, platform, time, re
import numpy as np
import pandas as pd
import sklearn, joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score

OUT = Path(__file__).resolve().parent
DATA = OUT/'model_data'; DATA.mkdir(exist_ok=True,parents=True)
SRC = OUT / 'source_data' / 'parking_1hour_training_examples.csv'
if not SRC.exists():
    raise FileNotFoundError('Place Practical 1 parking_1hour_training_examples.csv in source_data/')
pairs = pd.read_csv(SRC)
features = ['SystemCodeNumber','Capacity','hour','day_of_week','month','Occupancy']
for tcol in ['LastUpdated','observed_target_time']:
    pairs[tcol]=pd.to_datetime(pairs[tcol],errors='coerce')
for n in ['Capacity','Occupancy','target_occupancy_1h']:
    pairs[n]=pd.to_numeric(pairs[n],errors='coerce')
required=['SystemCodeNumber','Capacity','Occupancy','LastUpdated','observed_target_time','target_occupancy_1h']
initial=len(pairs)
pairs=pairs.dropna(subset=required).copy()
pairs['SystemCodeNumber']=pairs['SystemCodeNumber'].astype(str)
pairs['hour']=pairs['LastUpdated'].dt.hour+pairs['LastUpdated'].dt.minute/60
pairs['day_of_week']=pairs['LastUpdated'].dt.dayofweek
pairs['month']=pairs['LastUpdated'].dt.month
pairs['horizon_minutes']=(pairs['observed_target_time']-pairs['LastUpdated']).dt.total_seconds()/60
valid=((pairs.Capacity>0)&(pairs.Occupancy>=0)&(pairs.Occupancy<=pairs.Capacity)&(pairs.target_occupancy_1h>=0)&(pairs.target_occupancy_1h<=pairs.Capacity)&pairs['horizon_minutes'].between(50,70)&(pairs['observed_target_time'].dt.date==pairs['LastUpdated'].dt.date))
pairs=pairs.loc[valid].drop_duplicates(['SystemCodeNumber','LastUpdated']).copy()
pairs=pairs.sort_values(['LastUpdated','SystemCodeNumber']).reset_index(drop=True)
print('pairs:',initial,len(pairs),flush=True)
times=pd.Series(pairs['LastUpdated'].drop_duplicates().sort_values().to_numpy())
val_start=pd.Timestamp(times.iloc[int(len(times)*.70)])
test_start=pd.Timestamp(times.iloc[int(len(times)*.85)])
train=pairs[(pairs.LastUpdated<val_start)&(pairs.observed_target_time<val_start)].copy()
validation=pairs[(pairs.LastUpdated>=val_start)&(pairs.LastUpdated<test_start)&(pairs.observed_target_time<test_start)].copy()
test=pairs[pairs.LastUpdated>=test_start].copy()
print('split',len(train),len(validation),len(test),flush=True)
assert (len(train),len(validation),len(test))==(22004,3900,4564)
assert train.observed_target_time.max()<validation.LastUpdated.min()
assert validation.observed_target_time.max()<test.LastUpdated.min()

def preprocess():
    return ColumnTransformer(
        [('parking_id',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['SystemCodeNumber']),
         ('numbers',StandardScaler(),[x for x in features if x!='SystemCodeNumber'])],
         remainder='drop',sparse_threshold=0.0)
regressors = {
    'Linear Regression':LinearRegression(),
    'Random Forest':RandomForestRegressor(n_estimators=130,min_samples_leaf=2,n_jobs=2,random_state=42),
    'Gradient Boosting':HistGradientBoostingRegressor(max_iter=130,max_depth=6,learning_rate=0.08,random_state=42)
}
models={}
for name,estimator in regressors.items():
    start=time.monotonic()
    p=Pipeline([('prep',preprocess()),('model',estimator)])
    p.fit(train[features],train['target_occupancy_1h'].to_numpy())
    models[name]=p
    print('TRAINED',name,'seconds',round(time.monotonic()-start,1),flush=True)
    slug=name.lower().replace(' ','_')
    saved=DATA/f'model_{slug}.joblib'
    joblib.dump(p,saved,compress=3)
    print('saved',saved.name,saved.stat().st_size,flush=True)

def pred(name,data):
    raw=data['Occupancy'].to_numpy() if name=='Historical baseline' else models[name].predict(data[features])
    return np.clip(np.asarray(raw,dtype=float),0,data['Capacity'].to_numpy())

def metrics(act,y):
    return {'MAE (spaces)':float(mean_absolute_error(act,y)),
            'RMSE (spaces)':float(np.sqrt(mean_squared_error(act,y))),
            'R²':float(r2_score(act,y))}

names=['Historical baseline']+list(models)
val_y=validation['target_occupancy_1h'].to_numpy()
val_metrics=pd.DataFrame([{'Model':name,**metrics(val_y,pred(name,validation))} for name in names]).sort_values('MAE (spaces)')
val_metrics.to_csv(DATA/'validation_model_comparison.csv',index=False)
print('VALIDATION:',val_metrics.to_string(index=False),flush=True)
chosen=val_metrics.loc[val_metrics.Model!='Historical baseline'].iloc[0]['Model']
print('CHOSEN',chosen,flush=True)

act=test['target_occupancy_1h'].to_numpy()
cap=test['Capacity'].to_numpy()
forecast={name:pred(name,test) for name in names}
regression=pd.DataFrame([{'Model':name,**metrics(act,forecast[name])} for name in names]).sort_values('MAE (spaces)')
regression.to_csv(DATA/'test_regression_metrics.csv',index=False)
print('TEST:',regression.to_string(index=False),flush=True)

status_actual=(act/cap>=.9).astype(int)
statuses={name:(forecast[name]/cap>=.9).astype(int) for name in names}
classification=pd.DataFrame([{'Model':name,
     'Accuracy':float(accuracy_score(status_actual,statuses[name])),
     'Precision':float(precision_score(status_actual,statuses[name],zero_division=0)),
     'Recall':float(recall_score(status_actual,statuses[name],zero_division=0)),
     'F1':float(f1_score(status_actual,statuses[name],zero_division=0)),
     'Predicted nearly-full count':int(statuses[name].sum())} for name in names])
classification.to_csv(DATA/'test_nearly_full_metrics.csv',index=False)
print('STATUS:',classification.to_string(index=False),flush=True)

held=test[['SystemCodeNumber','LastUpdated','Capacity','Occupancy','observed_target_time','target_occupancy_1h']].copy()
held['actual_nearly_full']=status_actual
for name,y in forecast.items():
    slug=name.lower().replace(' ','_')
    held['prediction_'+slug]=y
    held['predicted_nearly_full_'+slug]=statuses[name]
    held['absolute_error_'+slug]=abs(act-y)
held.to_csv(DATA/'heldout_test_predictions_multimodel.csv',index=False)
loc_meta=(train.groupby('SystemCodeNumber',as_index=False)
          .agg(Capacity=('Capacity','median'),example_current_occupancy=('Occupancy','median')))
loc_meta.to_csv(DATA/'training_location_metadata.csv',index=False)

# Grouped SHAP, two verified held-out cases PER model.
import shap
CAT=['SystemCodeNumber']; NUM=[x for x in features if x not in CAT]
case_rows=[]
for name,model in models.items():
    errors=np.abs(forecast[name]-act)
    case_ids=[int(np.argmax(errors)),int(np.argmin(errors))]
    assert case_ids[0]!=case_ids[1]
    prep=model.named_steps['prep']; estimator=model.named_steps['model']
    xraw=test.iloc[case_ids][features]
    xt=np.asarray(prep.transform(xraw),dtype=float)
    encoder=prep.named_transformers_['parking_id']
    ncat=len(encoder.get_feature_names_out(CAT))
    if isinstance(estimator,LinearRegression):
        background=np.asarray(prep.transform(train[features].sample(n=300,random_state=42)),dtype=float)
        explainer=shap.LinearExplainer(estimator,background)
    else:
        explainer=shap.TreeExplainer(estimator)
    explanation=explainer(xt)
    values=np.asarray(explanation.values,dtype=float)
    baselines=np.broadcast_to(np.asarray(explanation.base_values,dtype=float),(2,))
    raw_pred=np.asarray(estimator.predict(xt),dtype=float)
    np.testing.assert_allclose(baselines+values.sum(axis=1),raw_pred,rtol=1e-3,atol=.05)
    grouped=np.column_stack([values[:,:ncat].sum(axis=1),values[:,ncat:]])
    names_group=['Parking location','Capacity (spaces)','Hour of day','Day of week','Month','Current occupancy (spaces)']
    for ix,position in enumerate(case_ids):
        row=test.iloc[position]
        r=dict(Model=name,case=ix+1,heldout_position=position,
               location=str(row['SystemCodeNumber']),input_timestamp=str(row['LastUpdated']),
               actual_future_occupancy=float(act[position]),
               raw_model_prediction=float(raw_pred[ix]),
               capacity_clipped_prediction=float(forecast[name][position]),
               absolute_error_clipped=float(errors[position]),
               shap_base_value=float(baselines[ix]),
               shap_sum_plus_base=float(baselines[ix]+values[ix].sum()))
        r.update({'SHAP: '+name_g:float(v) for name_g,v in zip(names_group,grouped[ix])})
        case_rows.append(r)
    print('SHAP verified',name,flush=True)
pd.DataFrame(case_rows).to_csv(DATA/'shap_case_explanations_all_models.csv',index=False)

card={'data_source':'UCI Parking Birmingham dataset (2016), Practical 1 labelled examples',
      'forecast_target':'Approx. 1-hour-ahead occupied spaces (same location)',
      'required_input':'Observed current occupancy, capacity, site ID, and timestamp-derived inputs',
      'features':features,'target':'target_occupancy_1h','status_threshold':0.9,
      'train_rows':int(len(train)),'validation_rows':int(len(validation)),'test_rows':int(len(test)),
      'selection_metric':'Chronological validation MAE',
      'selected_model':chosen,
      'model_names':list(models),
      'sklearn_version':sklearn.__version__,'python_version':platform.python_version(),
      'splits':{'validation_start':str(val_start),'test_start':str(test_start)},
      'cautions':['Historic UK data; no live occupancy service','SHAP model contributions are not causal',
                  'Model forecasts require actual current occupancy at input time',
                  'A test-set location may be unseen in model training']}
(DATA/'model_card_multimodel.json').write_text(json.dumps(card,indent=2),encoding='utf-8')
print('DONE',DATA,flush=True)
