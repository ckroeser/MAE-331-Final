"""Generate clean moment-trimmed drag polars from the course aircraft models.

These are model-derived data, not independent wind-tunnel/flight-test polars.
Each curve holds Mach, altitude, configuration, loading/CG fixed. Pitch,
aileron and rudder balance all moments while alpha is swept, beta/rates=0.
Lift is not forced equal to weight: a polar is an aerodynamic relationship.
"""
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flightv2 import load_aircraft,load_model,atmos,aero_model
ROOT=Path(__file__).resolve().parents[1]
PAIRS=[('F16','F4N'),('DHC6','C130'),('MD11','B747'),('T38','MB339'),('P51','PC7')]


def get_model(name):
    return load_model('MB339') if name=='MB339' else load_aircraft(ROOT/'aircraft'/(name.lower()+'_jsbsim.json'))


def trimmed_point(md,alpha,M,h):
    V=M*atmos(h).soundSpeed;x=np.zeros(12);x[[0,2,5]]=[V*np.cos(alpha),V*np.sin(alpha),-h]
    u=np.zeros(7)
    def evaluate():return np.array(aero_model(x,u,alpha,0.,V,md))
    def pitch(de):
        u[6]=de
        return evaluate()[4]
    if pitch(-.35)*pitch(.35)>0:return None
    u[6]=brentq(pitch,-.35,.35,xtol=1e-11)
    baseline=evaluate();gain=np.zeros((2,2));delta=1e-4
    for k,ch in enumerate([1,2]):
        u[ch]=delta;gain[:,k]=(evaluate()[[3,5]]-baseline[[3,5]])/delta;u[ch]=0.
    if np.linalg.cond(gain)>1e10:return None
    u[[1,2]]=np.linalg.solve(gain,-baseline[[3,5]])
    if max(abs(u[[1,2]]))>.35:return None
    a=evaluate()
    if not np.isfinite(a).all() or max(abs(a[[3,4,5]]))>1e-7:return None
    return [M,h,V,alpha,u[6],u[1],u[2],a[1],a[0],*a[[3,4,5]]]


def performance_mask(points):
    # Retain the initial rising-lift branch; a folded post-peak polar must not
    # contaminate a pre-stall performance fit. This detects a model sample peak,
    # not a measured stall limit.
    decreasing=np.flatnonzero(np.diff(points[:,7]) < -1e-6)
    last=int(decreasing[0]) if len(decreasing) else len(points)-1
    return (np.arange(len(points))<=last)&(points[:,7]>=.1)&(points[:,7]<=1.)&(points[:,8]>0),last


def fit_curve(points):
    cl,cd=points[:,7],points[:,8]
    # Explicit positive-CL fit interval; no assertion of stall or optimum outside it.
    mask,last=performance_mask(points)
    cl,cd=cl[mask],cd[mask]
    if len(cl)<6:raise ValueError('Insufficient supported positive-lift polar data')
    fits={}
    for name,design in [('symmetric',np.column_stack([np.ones_like(cl),cl**2])),
                         ('general_quadratic',np.column_stack([np.ones_like(cl),cl,cl**2]))]:
        coef=np.linalg.lstsq(design,cd,rcond=None)[0];residual=design@coef-cd
        fits[name]={'coefficients':coef.tolist(),'rmse_CD':float(np.sqrt(np.mean(residual**2))),
                    'max_abs_CD_error':float(max(abs(residual))),
                    'max_relative_CD_error':float(max(abs(residual)/cd))}
    best=int(np.argmax(cl/cd))
    return {'pre_peak_last_index':last,'post_peak_samples_excluded':len(points)-last-1,
        'fit_CL_interval':[float(min(cl)),float(max(cl))],'fit_points':len(cl),
        'fits':fits,'best_sampled_L_over_D':float((cl/cd)[best]),'CL_at_best_sample':float(cl[best]),
        'best_sample_at_interval_edge':best in [0,len(cl)-1]}


def main():
    out=ROOT/'benchmarks/results/drag_polars';out.mkdir(parents=True,exist_ok=True)
    result={'provenance':'Derived from the imported JSBSim educational models and built-in MB339. Not independent measured validation data.',
        'configuration':'Clean, beta/p/q/r/alphadot=0; moments about loaded CG balanced using physical pitch/aileron/rudder; throttle=0; no propwash/BLC.',
        'fit_definitions':{'symmetric':'CD=a+k*CL^2','general_quadratic':'CD=a+b*CL+c*CL^2'},
        'fit_scope':'Only the initial rising-lift branch, with supported positive-lift samples at 0.1<=CL<=1.0. Actual interval and moment-trim constraints vary by model. No stall/max-performance assertion.',
        'aircraft':{}}
    import matplotlib.pyplot as plt
    for left,right in PAIRS:
        prop=left in ('DHC6','P51');h=1500. if prop else 3050.;machs=[.18,.25] if prop else [.4,.6]
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for name in [left,right]:
            md=get_model(name);curves=[]
            for M in machs:
                points=[]
                for a in np.linspace(-.08,.22,91):
                    p=trimmed_point(md,a,M,h)
                    if p is not None:points.append(p)
                points=np.array(points)
                summary=fit_curve(points);summary.update(mach=M,altitude_m=h)
                file=f'{name}_M{M:.2f}.csv'
                np.savetxt(out/file,points,delimiter=',',
                    header='Mach,altitude_m,TAS_m_s,alpha_rad,pitch_rad,aileron_rad,rudder_rad,CL,CD,Cl,Cm,Cn',comments='')
                summary['data_file']=file;curves.append(summary)
                keep,_=performance_mask(points)
                cl=points[keep,7];cd=points[keep,8]
                label=f'{name}, M={M:g}'
                axes[0].plot(cl,cd,label=label);axes[1].plot(cl,cl/cd,label=label)
            source=md.geometry.get('source','Built-in MB339 geometry/handbook model; drag calibration includes user CFD intercept.')
            result['aircraft'][name]={'source':source,'mass_kg':md.mSim,'wing_area_m2':md.S,'curves':curves}
        axes[0].set(xlabel='CL',ylabel='CD');axes[1].set(xlabel='CL',ylabel='L/D (sampled curve)')
        for ax in axes:
            ax.axvline(.50,color='.35',linestyle='--',linewidth=1.2,label='CL = 0.50')
            ax.grid(alpha=.3);ax.legend(fontsize=8)
        fig.suptitle(f'{left} / {right}: model-derived clean, moment-trimmed polars')
        fig.savefig(out/f'{left}_{right}_polars.png',dpi=150);plt.close(fig)
    (out/'polars.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,data in result['aircraft'].items():
        print(name,[(r['mach'],round(r['best_sampled_L_over_D'],2),round(r['fits']['symmetric']['max_relative_CD_error']*100,2)) for r in data['curves']])

if __name__=='__main__':main()
