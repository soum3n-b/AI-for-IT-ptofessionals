from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent/'model_data'
shap=pd.read_csv(D/'shap_case_explanations_all_models.csv')
for _,r in shap.iterrows():
    s=pd.Series({c[6:]:float(r[c]) for c in shap.columns if c.startswith('SHAP: ')})
    s=s.loc[s.abs().sort_values().index]
    fig,ax=plt.subplots(figsize=(9.0,4.1),facecolor='white')
    colors=['#0D9488' if v>=0 else '#D97757' for v in s]
    bars=ax.barh(s.index,s.values,color=colors,height=.65)
    for b,v in zip(bars,s.values):
        ax.annotate(f'{v:+.1f}', (v, b.get_y()+b.get_height()/2),
                    xytext=(4 if v>=0 else -4,0),textcoords='offset points',
                    ha='left' if v>=0 else 'right',va='center',fontsize=9)
    ax.set_title(f"{r['Model']} · SHAP case {int(r['case'])}",fontsize=12,loc='left',pad=18)
    ax.set_xlabel('Contribution to raw predicted occupied spaces (SHAP)')
    ax.axvline(0,color='#475569',linewidth=.9)
    ax.grid(axis='x',color='#e6e6e6',alpha=.7)
    ax.set_axisbelow(True)
    fig.text(.02,.01,f"Base {r['shap_base_value']:.1f} + ΣSHAP = raw prediction {r['raw_model_prediction']:.1f} occupied spaces | Actual {r['actual_future_occupancy']:.1f}",fontsize=9,color='#334155')
    fig.subplots_adjust(left=.28,right=.92,top=.84,bottom=.23)
    file=D/f"fig_shap_{r['Model'].lower().replace(' ','_')}_case_{int(r['case'])}.png"
    fig.savefig(file,dpi=155,facecolor='white')
    plt.close(fig)
    print(file.name,file.stat().st_size)
