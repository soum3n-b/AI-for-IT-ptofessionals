from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score,accuracy_score,precision_score,recall_score,f1_score
D=Path(__file__).resolve().parent/'model_data'
pred=pd.read_csv(D/'heldout_test_predictions_multimodel.csv',parse_dates=['LastUpdated','observed_target_time'])
reg=pd.read_csv(D/'test_regression_metrics.csv').set_index('Model')
cl=pd.read_csv(D/'test_nearly_full_metrics.csv').set_index('Model')
card=json.loads((D/'model_card_multimodel.json').read_text())
assert len(pred)==4564
assert card['selected_model']=='Random Forest'
x=pred.iloc[[0, 15, 783, 4563]].copy()
x['hour']=x['LastUpdated'].dt.hour+x['LastUpdated'].dt.minute/60
x['day_of_week']=x['LastUpdated'].dt.dayofweek
x['month']=x['LastUpdated'].dt.month
true=pred['target_occupancy_1h'].to_numpy()
actual_status=pred['actual_nearly_full'].to_numpy()
for name in card['model_names']:
 slug=name.lower().replace(' ','_')
 model=joblib.load(D/f'model_{slug}.joblib')
 test_pred=np.clip(model.predict(x[card['features']]),0,x.Capacity.to_numpy())
 np.testing.assert_allclose(test_pred,x[f'prediction_{slug}'].to_numpy(),rtol=0,atol=1e-5)
 y=pred[f'prediction_{slug}'].to_numpy()
 assert abs(mean_absolute_error(true,y)-reg.loc[name,'MAE (spaces)'])<1e-8
 assert abs(np.sqrt(mean_squared_error(true,y))-reg.loc[name,'RMSE (spaces)'])<1e-8
 assert abs(r2_score(true,y)-reg.loc[name,'R²'])<1e-10
 pred_status=pred[f'predicted_nearly_full_{slug}'].to_numpy()
 for metric,func in [('Accuracy',accuracy_score),('Precision',precision_score),('Recall',recall_score),('F1',f1_score)]:
  value=func(actual_status,pred_status)
  assert abs(value-cl.loc[name,metric])<1e-9
 print('PASSED',name)
shap=pd.read_csv(D/'shap_case_explanations_all_models.csv')
for _,r in shap.iterrows():
 nums=[float(r[c]) for c in shap.columns if c.startswith('SHAP: ')]
 assert abs(float(r['shap_base_value'])+sum(nums)-float(r['raw_model_prediction']))<.01
 assert abs(float(r['shap_sum_plus_base'])-float(r['raw_model_prediction']))<.01
assert len(shap)==6
print('PASS all metrics and 6 SHAP reconstructions')
