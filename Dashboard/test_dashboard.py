import sys, types, importlib.util, json
from pathlib import Path
import numpy as np
APP=Path(__file__).parent/'app.py'
class Context:
    def __enter__(self):return self
    def __exit__(self,*exc):return False
class St(types.ModuleType):
    def __init__(self,mode,model):
        super().__init__('streamlit')
        self.mode=mode;self.model=model
        self.sidebar=Context();self.figure_count=0;self.errors=[];self.image_count=0;self.empty_history=False
    def cache_data(self,**kw):return lambda fn:fn
    def cache_resource(self,**kw):return lambda fn:fn
    def set_page_config(self,**kw):pass
    def markdown(self,body,*a,**kw):pass
    def caption(self,*a,**kw):pass
    def title(self,*a,**kw):pass
    def info(self,*a,**kw):pass
    def warning(self,*a,**kw):pass
    def divider(self,*a,**kw):pass
    def progress(self,*a,**kw):pass
    def dataframe(self,*a,**kw):pass
    def download_button(self,*a,**kw):pass
    def image(self,*a,**kw):self.image_count+=1
    def error(self,*a,**kw):self.errors.extend(a)
    def stop(self):raise RuntimeError('st.stop')
    def radio(self,label,options,**kw):return self.mode if label=='Dashboard mode' else options[0]
    def selectbox(self,label,options,**kw):
        if label=='Machine learning model':return self.model
        if label=='Car park':
            if self.mode=='What-if prediction':
                # a location with training records but missing from test is a critical edge case
                return 'NIA North' if 'NIA North' in options else options[0]
            return options[0]
        return options[0]
    def slider(self,label,*a,**kw):return a[2] if len(a)>2 else a[0]
    def select_slider(self,*a,**kw):return kw.get('value',0)
    def number_input(self,*a,**kw):return kw.get('value',0.)
    def date_input(self,*a,**kw):return kw.get('value')
    def tabs(self,titles):return [Context() for _ in titles]
    def columns(self,count,**kw):return [Context() for _ in range(count if isinstance(count,int) else len(count))]
    def expander(self,*a,**kw):return Context()
    def code(self,*a,**kw):pass
    def plotly_chart(self,fig,**kw):
        fig.to_json();self.figure_count+=1
for mode in ['Historical replay','What-if prediction']:
 for model in ['Random Forest','Gradient Boosting','Linear Regression']:
    stub=St(mode,model);sys.modules['streamlit']=stub
    name='test_'+mode.replace(' ','_')+'_'+model.replace(' ','_')
    spec=importlib.util.spec_from_file_location(name,APP)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    print(f'{mode} | {model} | charts={stub.figure_count} imgs={stub.image_count} errors={stub.errors}')
    assert stub.figure_count>=4 and not stub.errors
    assert mod.selected_model==model
    if mode=='What-if prediction':
        actual_model=mod.load_trained_model(model)
        import pandas as pd
        datum=pd.DataFrame([{'SystemCodeNumber':'NIA North','Capacity':float(mod.sites.loc[mod.sites.SystemCodeNumber=='NIA North'].Capacity.iloc[0]),'hour':11.,'day_of_week':4,'month':12,'Occupancy':200.}])
        x=actual_model.predict(datum[mod.card['features']]);assert np.isfinite(x).all()
print('SIX DASHBOARD PATHS PASS')
