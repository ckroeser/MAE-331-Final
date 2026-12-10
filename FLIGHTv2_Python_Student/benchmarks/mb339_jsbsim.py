"""Export our MB339 data to native JSBSim XML and compare both simulators.

Run from the repository root: python benchmarks/mb339_jsbsim.py
No callback to Python supplies JSBSim's aerodynamic loads or state derivatives.
The export is a comparison model, not an independently validated MB339 database.
"""
from __future__ import annotations
import argparse
from dataclasses import fields
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, linear_sum_assignment

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flightv2.mb339 import mb339_model
from flightv2.aero import mach_model
from flightv2.atmosphere import atmos
from flightv2.equations_of_motion import SimState,eom
from jsbsim_comparison import body_state,LONG,LAT,pole_records

FT=.3048
LB=.45359237
SLUG=14.59390293720636
LBF=4.4482216152605
NAME='MB339_python'
CONTROL_NAMES=['elevator-rad','aileron-rad','rudder-rad','throttle',
               'spoiler-rad','flap-rad','pitch-trim-rad']
ROOT=Path(__file__).resolve().parents[1]


def val(x):return f'<value>{float(x):.17g}</value>'
def prop(x):return f'<property>{x}</property>'
def op(tag,*terms):return f'<{tag}>'+''.join(terms)+f'</{tag}>'
def mul(*terms):return op('product',*terms)
def add(*terms):return op('sum',*terms)
def loc(name=None):
    return '<location'+(f' name="{name}"' if name else '')+' unit="M"><x>0</x><y>0</y><z>0</z></location>'


def export_model(directory):
    """Translate Mach tables and equations once; JSBSim evaluates its own XML.

    Controls are physical radians (throttle dimensionless), with instantaneous
    ideal actuators matching flightv2. Pitch trim is an equivalent elevator
    offset, NOT movement of the entire fixed horizontal tailplane.
    Body force axes reproduce flightv2's alpha-only force rotation exactly,
    including at nonzero sideslip. All moments are already about the CG.
    """
    md=mb339_model()
    tables=[]
    for f in fields(md):
        if f.name.endswith('Table'):
            rows='\n'.join(f'{m:.17g} {v:.17g}' for m,v in zip(md.indep,getattr(md,f.name)))
            tables.append(f'<function name="aero/mb339/{f.name}"><table>'
                '<independentVar lookup="row">velocities/mach</independentVar>'
                f'<tableData>\n{rows}\n</tableData></table></function>')
    def coef(n):return prop('aero/mb339/'+n+'Table')
    controls=[prop('mb339/'+n) for n in CONTROL_NAMES]
    ph=op('quotient',mul(prop('velocities/p-rad_sec'),val(md.b/FT)),mul(val(2),prop('velocities/vt-fps')))
    qh=op('quotient',mul(prop('velocities/q-rad_sec'),val(md.cBar/FT)),mul(val(2),prop('velocities/vt-fps')))
    rh=op('quotient',mul(prop('velocities/r-rad_sec'),val(md.b/FT)),mul(val(2),prop('velocities/vt-fps')))
    alpha=prop('aero/alpha-rad'); beta=prop('aero/beta-rad')
    CL=add(coef('CL'),mul(coef('CLAlpha'),alpha),mul(coef('CLqHat'),qh),
           *[mul(coef(n),controls[i]) for n,i in [('CLdE',0),('CLdF',5),('CLdS',6)]])
    CD=add(coef('CD'),mul(val(md.epsilon),op('pow',prop('aero/mb339/CL'),val(2))),
           mul(coef('CDqHat'),qh),*[mul(coef(n),controls[i]) for n,i in [('CDdE',0),('CDdF',5),('CDdS',6)]])
    Cm=add(coef('Cm'),mul(coef('CmAlpha'),alpha),mul(coef('CmqHat'),qh),
           *[mul(coef(n),controls[i]) for n,i in [('CmdE',0),('CmdF',5),('CmdS',6)]])
    coeffs={'CL':CL,'CD':CD,'Cm':Cm}
    for base in ['CY','Cl','Cn']:
        coeffs[base]=add(mul(coef(base+'Beta'),beta),mul(coef(base+'pHat'),ph),mul(coef(base+'rHat'),rh),
            *[mul(coef(base+n),controls[i]) for n,i in [('dA',1),('dR',2),('dAS',4)]])
    functions=''.join(f'<function name="aero/mb339/{n}">{expression}</function>' for n,expression in coeffs.items())
    ca=op('cos',alpha);sa=op('sin',alpha)
    body={'X':add(mul(val(-1),prop('aero/mb339/CD'),ca),mul(prop('aero/mb339/CL'),sa)),
          'Y':prop('aero/mb339/CY'),
          'Z':add(mul(val(-1),prop('aero/mb339/CD'),sa),mul(val(-1),prop('aero/mb339/CL'),ca)),
          'ROLL':mul(prop('aero/mb339/Cl'),val(md.b/FT)),
          'PITCH':mul(prop('aero/mb339/Cm'),val(md.cBar/FT)),
          'YAW':mul(prop('aero/mb339/Cn'),val(md.b/FT))}
    axes=''.join(f'<axis name="{n}"><function name="aero/mb339/load_{n}">'
        +mul(prop('aero/qbar-psf'),val(md.S/FT**2),expression)+'</function></axis>'
        for n,expression in body.items())
    density=mul(prop('atmosphere/rho-slugs_ft3'),val(SLUG/FT**3/1.225))
    thrust=mul(controls[3],val(md.StaticThrust/LBF),op('pow',density,val(.7)),
        op('difference',val(1),op('exp',op('quotient',op('difference',
            mul(prop('position/h-sl-ft'),val(FT)),val(17000)),val(2000)))))
    # Explicit convention: body inertia off-diagonal is -Ixz, as in flightv2.
    inertia=''.join(f'<{k.lower()} unit="SLUG*FT2">{getattr(md,k)/(SLUG*FT**2):.17g}</{k.lower()}>'
                    for k in ['Ixx','Iyy','Izz','Ixz'])
    xml=f'''<fdm_config name="{NAME}" version="2.0" release="BETA">
<fileheader><author>flightv2 teaching benchmark</author>
<description>Export of estimated MB339 Mach tables. Matched data for simulator comparison; not a validated aircraft model.</description></fileheader>
<metrics><wingarea unit="M2">{md.S}</wingarea><wingspan unit="M">{md.b}</wingspan>
<chord unit="M">{md.cBar}</chord>{loc('AERORP')}{loc('EYEPOINT')}{loc('VRP')}</metrics>
<mass_balance negated_crossproduct_inertia="false">{inertia}<ixy>0</ixy><iyz>0</iyz>
<emptywt unit="LBS">{md.mSim/LB:.17g}</emptywt>{loc('CG')}</mass_balance>
<ground_reactions/>
<external_reactions>
{''.join('<property value="0">mb339/'+n+'</property>' for n in CONTROL_NAMES)}
<force name="matched_thrust" frame="BODY"><function>{thrust}</function>
{loc()}<direction><x>1</x><y>0</y><z>0</z></direction></force>
</external_reactions>
<propulsion/><flight_control name="Physical surface angles; ideal actuators"/>
<aerodynamics>{''.join(tables)}{functions}{axes}</aerodynamics>
</fdm_config>'''
    doc=ET.fromstring(xml);ET.indent(doc)
    folder=directory/NAME;folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{NAME}.xml';ET.ElementTree(doc).write(path,encoding='utf-8',xml_declaration=True)
    return path


def new_fdm(directory,dt=1/240,model_name=NAME):
    import jsbsim
    f=jsbsim.FGFDMExec(None);f.set_debug_level(0)
    f.set_aircraft_path(str(directory.resolve()))
    if not f.load_model(model_name):raise RuntimeError('Cannot load exported MB339')
    f.set_dt(dt)
    return f


def set_conditions(f,h,V,alpha,theta,u,beta=0.,phi=0.,rates=(0.,0.,0.),control_prefix="mb339"):
    f['ic/h-sl-ft']=h/FT
    f['ic/vt-fps']=V/FT
    f['ic/alpha-rad']=alpha;f['ic/beta-rad']=beta
    f['ic/theta-rad']=theta;f['ic/phi-rad']=phi
    for axis,v in zip('pqr',rates):f[f'ic/{axis}-rad_sec']=v
    for name,v in zip(CONTROL_NAMES,u):f[control_prefix+'/'+name]=v
    f.run_ic()


def state(md,h,V,alpha,theta,u,beta=0.,phi=0.,rates=(0.,0.,0.)):
    x=np.zeros(12);x[:3]=V*np.array([np.cos(alpha)*np.cos(beta),np.sin(beta),np.sin(alpha)*np.cos(beta)])
    x[5]=-h;x[6:9]=rates;x[9]=phi;x[10]=theta
    return SimState(md,np.array(u),x,V,np.array([0.,1.]),np.zeros((2,7)),CONHIS=0)


def accelerations(f):
    return np.array([f[f'accelerations/{a}dot-ft_sec2']*FT for a in 'uvw']+
                    [f[f'accelerations/{a}dot-rad_sec2'] for a in 'pqr'])


def trim_python(md,h,V):
    def evaluate(z):
        a,de,throttle=z;u=np.zeros(7);u[0]=de;u[3]=throttle
        st=state(md,h,V,a,a,u)
        return eom(0,st.x,st)[[0,2,7]]
    sol=least_squares(evaluate,[.04,-.05,.4],bounds=([-.1,-.5,0.],[.35,.5,1.]),
                      xtol=1e-13,ftol=1e-13,gtol=1e-13)
    if not sol.success or max(abs(evaluate(sol.x)))>1e-7:raise RuntimeError('Python trim failed')
    return sol.x


def trim_jsbsim(f,h,V,guess,condition_setter=set_conditions):
    def evaluate(z):
        a,de,throttle=z;u=np.zeros(7);u[0]=de;u[3]=throttle
        condition_setter(f,h,V,a,a,u)
        return accelerations(f)[[0,2,4]]
    sol=least_squares(evaluate,guess,bounds=([-.1,-.5,0.],[.35,.5,1.]),
                      diff_step=1e-4,xtol=1e-11,ftol=1e-11,gtol=1e-11)
    if not sol.success or max(abs(evaluate(sol.x)))>1e-5:raise RuntimeError('JSBSim trim failed')
    return sol.x


def snapshot_checks(directory,md):
    rng=np.random.default_rng(339)
    f=new_fdm(directory)
    errors=[];coeff_errors=[];thrust_errors=[]
    for _ in range(30):
        h=rng.uniform(500,10000);M=rng.uniform(.2,.8);V=M*atmos(h).soundSpeed
        a=rng.uniform(-.03,.13);be=rng.uniform(-.04,.04);th=a+rng.uniform(-.03,.03)
        ph=rng.uniform(-.1,.1);rates=rng.uniform(-.025,.025,3)
        u=rng.uniform(-.03,.03,7);u[3]=rng.uniform(.1,.9)
        set_conditions(f,h,V,a,th,u,be,ph,rates)
        st=state(md,h,V,a,th,u,be,ph,rates)
        py=np.array(mach_model(st.x,u,a,be,V,md))
        js=np.array([f['aero/mb339/'+n] for n in ['CD','CL','CY','Cl','Cm','Cn']])
        coeff_errors.append(js-py[:6])
        thrust_errors.append(f['forces/fbx-external-lbs']*LBF-py[6])
        errors.append(accelerations(f)-eom(0,st.x,st)[[0,1,2,6,7,8]])
    return {'n':30,'max_abs_coefficient_difference':np.max(abs(np.array(coeff_errors)),axis=0).tolist(),
            'coefficient_order':['CD','CL','CY','Cl','Cm','Cn'],
            'max_abs_thrust_difference_N':float(np.max(np.abs(thrust_errors))),
            'max_abs_acceleration_difference':np.max(abs(np.array(errors)),axis=0).tolist(),
            'acceleration_order':['udot_m_s2','vdot_m_s2','wdot_m_s2','pdot_rad_s2','qdot_rad_s2','rdot_rad_s2']}


def jacobians(f,md,h,V,z,condition_setter=set_conditions):
    """Independent central finite differences of both nonlinear simulators.

    Same physical point and surface units. JSBSim is reinitialized for each
    perturbation; no Jacobians are transferred from one simulator to the other.
    """
    a,de,thr=z;u=np.zeros(7);u[0]=de;u[3]=thr
    st=state(md,h,V,a,a,u);x0=st.x.copy()
    def js(x,controls):
        speed=np.linalg.norm(x[:3]);alpha=np.arctan2(x[2],x[0]);beta=np.arcsin(x[1]/speed)
        condition_setter(f,-x[5],speed,alpha,x[10],controls,beta,x[9],x[6:9])
        dx=np.zeros(12);dx[[0,1,2,6,7,8]]=accelerations(f)
        dx[3:6]=[f['velocities/v-'+n+'-fps']*FT for n in ['north','east','down']]
        # Kinematic rates read from JSBSim, not copied from flightv2.
        for i,name in zip([9,10,11],['phidot','thetadot','psidot']):
            dx[i]=f['velocities/'+name+'-rad_sec']
        return dx
    As=[];Bs=[]
    for fun in [lambda x,u:eom(0,x,st_with_u(st,u)),js]:
        A=np.zeros((12,12));B=np.zeros((12,7))
        for k in [0,1,2,5,6,7,8,9,10,11]:
            step=1e-4 if k in [0,1,2,5] else 1e-5
            d=np.zeros(12);d[k]=step
            A[:,k]=(fun(x0+d,u)-fun(x0-d,u))/(2*step)
        for k in range(7):
            d=np.zeros(7);d[k]=1e-5
            B[:,k]=(fun(x0,u+d)-fun(x0,u-d))/(2e-5)
        As.append(A);Bs.append(B)
    return As,Bs


def st_with_u(st,u):
    from dataclasses import replace
    return replace(st,u=u)


def responses(directory,md,h,V,z,channel,duration=20.,dt=1/240,amplitude_deg=.25,factory=new_fdm,condition_setter=set_conditions,control_prefix="mb339"):
    a,de,thr=z;u=np.zeros(7);u[0]=de;u[3]=thr
    js_runs=[];py_runs=[]
    for amp in [0.,np.deg2rad(amplitude_deg)]:
        f=factory(directory,dt);condition_setter(f,h,V,a,a,u)
        st=state(md,h,V,a,a,u)
        times=np.arange(round(duration/dt)+1)*dt
        js=[body_state(f)]
        def control(t):
            du=np.zeros(7)
            du[channel]=amp*(1. if 1<=t<2 else -1. if 2<=t<3 else 0.)
            return u+du
        for t in times[:-1]:
            for name,v in zip(CONTROL_NAMES,control(t)):f[control_prefix+'/'+name]=v
            f.run();js.append(body_state(f))
        js_runs.append(np.array(js))
        pieces=[];x=st.x.copy()
        for start,stop in [(0,1),(1,2),(2,3),(3,duration)]:
            st.u=control((start+stop)/2)
            t=times[(times>=start)&(times<=stop)]
            sol=solve_ivp(lambda t,x:eom(t,x,st),(start,stop),x,t_eval=t,
                          rtol=1e-10,atol=1e-11,max_step=.025)
            if not sol.success:raise RuntimeError(sol.message)
            x=sol.y[:,-1];pieces.append(sol.y.T if start==0 else sol.y.T[1:])
        py_runs.append(np.vstack(pieces))
    return times,js_runs[1]-js_runs[0],py_runs[1]-py_runs[0]



def timestep_check(directory,md):
    """Check pulse-edge integration sensitivity over the first four seconds."""
    h,V=3050.,130.;z=trim_python(md,h,V);records=[]
    for dt in [1/240,1/480]:
        t,j,p=responses(directory,md,h,V,z,0,duration=4.,dt=dt)
        records.append({'dt_s':dt,'pitch_rate_max_abs_error_deg_s':
                        float(np.rad2deg(np.max(abs(j[:,7]-p[:,7]))))})
    return records


def main():
    import jsbsim
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'benchmarks/results/mb339_jsbsim')
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    directory=ROOT/'benchmarks/jsbsim_aircraft';xml=export_model(directory);md=mb339_model()
    result={'state_order':['u','v','w','north','east','down','p','q','r','phi','theta','psi'],
        'control_order':CONTROL_NAMES,'jsbsim_version':jsbsim.__version__,'model_xml':str(xml.relative_to(ROOT)),
        'shared_data':'Full MB339 nonlinear Mach tables, control derivatives, mass/inertia and thrust law.',
        'limitations':'Estimated aircraft data; independent simulator comparison, not independent aerodynamic validation. Flat Earth versus rotating curved Earth and atmosphere/gravity differences remain.',
        'snapshots':snapshot_checks(directory,md),'cases':[]}
    for h,V in [(3050.,130.),(6000.,180.)]:
        py=trim_python(md,h,V);f=new_fdm(directory);jt=trim_jsbsim(f,h,V,py)
        As,Bs=jacobians(f,md,h,V,py)
        c={'altitude_m':h,'TAS_m_s':V,'python_trim':py.tolist(),'jsbsim_trim':jt.tolist(),
           'trim_order':['alpha_rad','equivalent_elevator_rad','throttle'],
           'python_poles':pole_records(As[0]),'jsbsim_poles':pole_records(As[1]),
           'max_pole_relative_difference':{},'responses':{}}
        for label,ix in [('longitudinal',LONG),('lateral',LAT)]:
            p=np.linalg.eigvals(As[0][np.ix_(ix,ix)]);j=np.linalg.eigvals(As[1][np.ix_(ix,ix)])
            rows,cols=linear_sum_assignment(abs(p[:,None]-j[None,:]))
            c['max_pole_relative_difference'][label]=float(max(abs(p[rows]-j[cols])/abs(j[cols])))
        tag=f'{int(h)}m'
        np.savez(out/f'{tag}_matrices.npz',python_A=As[0],jsbsim_A=As[1],python_B=Bs[0],jsbsim_B=Bs[1])
        import matplotlib.pyplot as plt
        fig,axs=plt.subplots(3,2,figsize=(11,8),layout='constrained')
        for row,(channel,label,indices) in enumerate([(0,'elevator',[7,10]),(1,'aileron',[6,9]),(2,'rudder',[8,1])]):
            t,j,p=responses(directory,md,h,V,py,channel)
            ix=[0,1,2,5,6,7,8,9,10,11]
            np.savetxt(out/f'{tag}_{label}.csv',np.column_stack([t,j[:,ix],p[:,ix]]),delimiter=',',
                header='time_s,'+','.join(prefix+n for prefix in ['js_','py_'] for n in ['du','dv','dw','ddown','dp','dq','dr','dphi','dtheta','dpsi']),comments='')
            metrics={}
            for col,k in enumerate(indices):
                scale=1. if k==1 else 180/np.pi
                yj=j[:,k]*scale;yp=p[:,k]*scale
                n={7:'q (deg/s)',10:'theta (deg)',6:'p (deg/s)',9:'phi (deg)',8:'r (deg/s)',1:'v (m/s)'}[k]
                metrics[n]={'max_abs_error':float(max(abs(yp-yj))),'rms_error':float(np.sqrt(np.mean((yp-yj)**2))),
                            'jsbsim_peak':float(max(abs(yj)))}
                ax=axs[row,col];ax.plot(t,yj,label='JSBSim native XML');ax.plot(t,yp,'--',label='flightv2 Python')
                ax.set(xlabel='Time (s)',ylabel=n,title=f'{label} doublet ±0.25 deg');ax.grid(alpha=.3)
            c['responses'][label]=metrics
        axs[0,0].legend(fontsize=8);fig.suptitle(f'MB339: identical full tables, {h:g} m, {V:g} m/s')
        fig.savefig(out/f'{tag}_responses.png',dpi=160);plt.close(fig)
        result['cases'].append(c)
    result['timestep_check']=timestep_check(directory,md)
    (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
