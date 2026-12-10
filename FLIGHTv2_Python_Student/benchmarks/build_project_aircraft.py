"""Import the missing MAE 331 paired aircraft and verify their Python models.

Pairings: F16/F4N, DHC6/C130, MD11/B747, P51/PC7. The existing F16 JSON is retained.
Direct physical controls, frozen loading and clean configurations are explicit.
Equivalent thrust replaces stock engines, propellers and controllers; original
source aircraft/installations are never edited.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.integrate import solve_ivp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flightv2 import Config,load_aircraft,run,eom,atmos
from flightv2.jsbsim_data import parse_expression,level_flight_config
from mb339_jsbsim import ROOT,FT,SLUG,LB,LBF,state,trim_python,CONTROL_NAMES
from jsbsim_comparison import pole_records

# Distinct model-specific checks, not an expectation that paired planes agree.
SPECS={
    'P51':dict(stem='p51',source_name='p51d',conditions=[(1500.,100.),(3000.,120.)],mach=[.1,.65],alpha=[-.12,.27],flap_range=50.),
    'PC7':dict(stem='pc7',source_name='pc7',conditions=[(1500.,75.),(3000.,85.)],mach=[.1,.45],alpha=[-.12,.27],flap_range=60.),
    'F4N':dict(stem='f4n',conditions=[(3050.,160.),(6000.,200.)],mach=[.2,.85],alpha=[-.12,.3],flap_range=30.),
    'DHC6':dict(stem='dhc6',conditions=[(1500.,65.),(3000.,75.)],mach=[.1,.35],alpha=[-.12,.26],flap_range=40.),
    'C130':dict(stem='c130',conditions=[(1500.,100.),(3000.,120.)],mach=[.15,.65],alpha=[-.12,.3],flap_range=40.),
    'MD11':dict(stem='md11',conditions=[(3050.,170.),(6000.,210.)],mach=[.2,.85],alpha=[-.12,.3],flap_range=30.),
    'B747':dict(stem='b747',conditions=[(3050.,170.),(6000.,210.)],mach=[.2,.85],alpha=[-.12,.3],flap_range=30.),
}
PAIRINGS=[('F16','F4N'),('DHC6','C130'),('MD11','B747'),('P51','PC7')]
DIRECTORY=ROOT/'benchmarks/jsbsim_aircraft'


def resolve_engine(root,folder,name):
    for path in [folder/'Engines'/(name+'.xml'),folder/'engines'/(name+'.xml'),root/'engine'/(name+'.xml')]:
        if path.is_file():return path
    raise FileNotFoundError(name)


def extract_aircraft(root,name):
    import jsbsim
    spec=SPECS[name];source_name=spec.get('source_name',name);folder=root/'aircraft'/source_name;path=folder/(source_name+'.xml');source=ET.parse(path).getroot()
    f=jsbsim.FGFDMExec(str(root));f.set_debug_level(0)
    if not f.load_model(source_name):raise RuntimeError(f'Cannot load {name}')
    f['ic/h-sl-ft']=10000;f['ic/vt-fps']=400;f.run_ic()
    tensor=np.asarray(f.get_mass_balance().get_J())*SLUG*FT**2
    cg=np.array([f['inertia/cg-'+a+'-in'] for a in 'xyz'])*.0254
    metrics=source.find('metrics')
    rp=np.array([float(metrics.find("location[@name='AERORP']/"+a).text) for a in 'xyz'])*.0254
    engines=[];thrust=0.;shaft_hp=0.
    for engine in source.findall('propulsion/engine'):
        file=resolve_engine(root,folder,engine.get('file'));xml=ET.parse(file).getroot()
        reference=float(xml.findtext('milthrust','0'));thrust+=reference*LBF
        power=float(xml.findtext('maxpower',xml.findtext('maxhp','0')));shaft_hp+=power
        engines.append({'file':str(file),'type':xml.tag,'reference_thrust_lbf':reference,
            'rated_power_hp':power if power else None,
            'sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
    power_proxy=name in ('P51','PC7')
    if power_proxy:thrust=.8*shaft_hp*745.69987158227/100.
    params=dict(mSim=f['inertia/mass-slugs']*SLUG,Ixx=tensor[0,0],Iyy=tensor[1,1],Izz=tensor[2,2],Ixz=-tensor[0,2],
        S=float(metrics.findtext('wingarea'))*FT**2,b=float(metrics.findtext('wingspan'))*FT,
        cBar=float(metrics.findtext('chord'))*FT,StaticThrust=thrust)
    functions=[]
    for element in source.find('aerodynamics'):
        group=[element] if element.tag=='function' else list(element) if element.tag=='axis' else []
        for fn in group:
            expression=[c for c in fn if c.tag!='description']
            if len(expression)!=1:raise ValueError('Expected one supported expression')
            functions.append({'name':fn.get('name'),'axis':element.get('name') if element.tag=='axis' else None,
                'description':fn.findtext('description',''),'expression':parse_expression(expression[0])})
    props={(e.text or '').strip() for e in source.find('aerodynamics').iter('property')}
    fixed={}
    if name=='F4N':fixed.update({'systems/BLC/active':0.,'fcs/flap-pos-norm':0.,'fcs/flap-pos-deg':0.})
    if name=='DHC6':fixed['systems/propulsion/thrust-coefficient']=0.
    if name in ('P51','PC7'):fixed['propulsion/engine/prop-induced-velocity_fps']=0.
    if name=='P51':
        fixed.update({p:0. for p in ['systems/alpha_buffet/sine_wave','systems/alpha_buffet/strength','systems/compressabilty/sine_wave','systems/compressabilty/strength']})
    if name=='PC7':fixed.update({'propulsion/engine[0]/thrust-coefficient':0.,'fcs/gear-no-wow':1.})
    data={'format':'flightv2.jsbsim_aero','version':1,'name':name+'_JSBSim_direct','aircraft_family':name,
        'parameters':params,'inertia_tensor_kg_m2':tensor.tolist(),
        'aerorp_from_cg_body_m':((rp-cg)*[-1,1,-1]).tolist(),
        'source':{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'jsbsim_version':jsbsim.__version__,
            'upstream':f'https://github.com/JSBSim-Team/jsbsim/blob/master/aircraft/{source_name}/{source_name}.xml',
            'fileheader':ET.tostring(source.find('fileheader'),encoding='unicode'),'engines':engines,
            'quality':'Source model status and educational/estimated-data qualifications are retained in the original fileheader.'},
        'configuration':{'loading':'Default source tanks/payload; mass, CG and full inertia frozen',
            'cg_structural_m':cg.tolist(),'lef_rad':0.,'gear':1. if name=='DHC6' else 0.,'flap_range_deg':spec['flap_range'],
            'controls':'Radians, ideal direct surfaces; u0+u6 pitch, u1 left aileron, -u1 right, u2 rudder. u4 unused.',
            'propulsion':'Equivalent axial thrust at CG: sum of resolved source engine milthrust ratings, with flightv2 density/altitude lapse. No stock engine, propeller, governor, afterburner or asymmetric thrust dynamics.',
            'flight_control':'Stock control augmentation, feel, actuator schedules and BLC bypassed; clean flap/speedbrake settings for validation',
            'flaps':'F4N is locked clean because source normalized flap travel has no angular calibration.' if name=='F4N' else 'Flap radians converted using source degrees/normalization; checks use zero flap.',
            'omitted_couplings':'DHC6 propulsion-dependent pitching term retained in data but evaluated at CT=0 (no propwash model).' if name=='DHC6' else 'No propwash/BLC/engine-coupling dynamics added.'},
        'fixed_properties':fixed,'inactive_control_indices':[4,5] if name=='F4N' else [4],
        'alpha_dot_coupling':'aero/alphadot-rad_sec' in props,'current_lift_induced_drag':'aero/cl-squared' in props,
        'limits':{'mach':spec['mach'],'altitude_m':[500.,10000.],'alpha_rad':spec['alpha'],'beta_abs_rad':.1},
        'functions':functions}
    if power_proxy:
        data['propulsion_model']={'kind':'shaft_power_proxy','rated_shaft_power_hp':shaft_hp,
            'assumed_propeller_efficiency':.8,'reference_speed_m_s':100.,
            'assumptions':'T=eta*P*throttle/V with inherited density/altitude lapse. No actual propeller map, governor, engine schedules, torque/P-factor or powered slipstream. StaticThrust is a compatibility reference at 100 m/s, not static thrust.'}
        data['configuration']['propulsion']=data['propulsion_model']['assumptions']
        data['configuration']['omitted_couplings']='Prop-induced velocity and thrust coefficient fixed at zero; buffet/compressibility oscillations disabled. Source tables retained.'
    if name=='PC7':data['quadratic_alpha_dot_coupling']=True
    target=ROOT/'aircraft'/(spec['stem']+'_jsbsim.json');target.write_text(json.dumps(data,indent=2)+'\n')
    original=ROOT/'aircraft/sources'/(name+'.xml');original.write_bytes(path.read_bytes())
    return target,load_aircraft(target),source


def native_load_fixture(md,source):
    """Native JSBSim force evaluator for source tables at prescribed states.

    Alpha-dot and CL² are explicit imposed instantaneous properties. This
    checks interpolation, units, wind axes and CG transfer, not engine/FCS
    transients or the source's discrete alpha-dot/CL² update order.
    """
    import jsbsim
    data=md.geometry['imported_aero'].data
    name=data['aircraft_family'];prefix=name+'_loads'
    doc=ET.Element('fdm_config',name=prefix,version='2.0',release='BETA')
    doc.append(copy.deepcopy(source.find('metrics')))
    mb=ET.SubElement(doc,'mass_balance',negated_crossproduct_inertia='false')
    I=np.array(data['inertia_tensor_kg_m2'])/(SLUG*FT**2)
    for tag,value in [('ixx',I[0,0]),('iyy',I[1,1]),('izz',I[2,2]),('ixz',-I[0,2]),('ixy',I[0,1]),('iyz',I[1,2])]:
        ET.SubElement(mb,tag,unit='SLUG*FT2').text=str(value)
    ET.SubElement(mb,'emptywt',unit='LBS').text=str(md.mSim/LB)
    loc=ET.SubElement(mb,'location',name='CG',unit='M')
    for a,value in zip('xyz',data['configuration']['cg_structural_m']):ET.SubElement(loc,a).text=str(value)
    ET.SubElement(doc,'ground_reactions');ET.SubElement(doc,'propulsion')
    fc=ET.SubElement(doc,'flight_control',name='Prescribed physical surface states')
    props=set()
    for e in source.find('aerodynamics').iter():
        if e.tag in ('property','p','independentVar'):props.add((e.text or '').strip())
    replacements={p:'course/'+p for p in props if p.startswith('fcs/') or p.startswith('systems/') or p.startswith('gear/') or p.startswith('propulsion/') or p in ['aero/alphadot-rad_sec','aero/cl-squared']}
    for p in replacements.values():ET.SubElement(fc,'property',value='0').text=p
    aero=copy.deepcopy(source.find('aerodynamics'))
    for e in aero.iter():
        if e.tag in ('property','p','independentVar') and (e.text or '').strip() in replacements:e.text=replacements[e.text.strip()]
    doc.append(aero);folder=DIRECTORY/prefix;folder.mkdir(parents=True,exist_ok=True);ET.indent(doc)
    ET.ElementTree(doc).write(folder/(prefix+'.xml'),encoding='utf-8',xml_declaration=True)
    f=jsbsim.FGFDMExec(None);f.set_debug_level(0);f.set_aircraft_path(str(DIRECTORY));f.load_model(prefix)
    return f,replacements


def snapshot_checks(md,source):
    f,repl=native_load_fixture(md,source);rng=np.random.default_rng(331);errs=[];peaks=[]
    data=md.geometry['imported_aero'].data;spec=SPECS[data['aircraft_family']]
    for i in range(12):
        h,V=spec['conditions'][i%2];alpha=rng.uniform(.01,.12);beta=rng.uniform(-.03,.03)
        rates=rng.uniform(-.015,.015,3);adot=rng.uniform(-.02,.02)
        u=np.zeros(7);u[:3]=rng.uniform(-.02,.02,3);u[3]=.3;u[6]=rng.uniform(-.01,.01)
        f['ic/h-sl-ft']=h/FT;f['ic/vt-fps']=V/FT;f['ic/alpha-rad']=alpha;f['ic/beta-rad']=beta;f['ic/theta-rad']=alpha
        for a,v in zip('pqr',rates):f['ic/'+a+'-rad_sec']=v
        vals={'fcs/elevator-pos-rad':u[0]+u[6],'fcs/left-aileron-pos-rad':u[1],
            'fcs/mag-elevator-pos-rad':abs(u[0]+u[6]),'fcs/rudder-pos-rad':u[2],
            'aero/alphadot-rad_sec':adot,'aero/cl-squared':0.}
        vals.update(data.get('fixed_properties',{}))
        for p,new in repl.items():f[new]=vals.get(p,0.)
        f.run_ic()
        # Use lift evaluated by native JSBSim to set that same instantaneous CL².
        lift=sum(f[fn['name']] for fn in data['functions'] if fn['axis']=='LIFT')
        if 'aero/cl-squared' in repl:
            f[repl['aero/cl-squared']]=(lift/(f['aero/qbar-psf']*md.S/FT**2))**2
            f.run_ic()
        F,M=md.geometry['imported_aero'].loads(md,alpha,beta,V,rates,h,u,
            density=f['atmosphere/rho-slugs_ft3']*SLUG/FT**3,sound_speed=f['atmosphere/a-fps']*FT,alpha_dot=adot,reynolds=f['aero/Re'])
        jF=np.array([f['forces/fb'+a+'-aero-lbs'] for a in 'xyz'])*LBF
        jM=np.array([f['moments/'+a+'-aero-lbsft'] for a in 'lmn'])*LBF*FT
        errs.append(np.r_[F-jF,M-jM]);peaks.append(np.abs(np.r_[jF,jM]))
    error=np.max(np.abs(errs),axis=0);scale=np.maximum(np.max(peaks,axis=0),1.)
    if np.max(error/scale)>1e-6:raise RuntimeError(md.ACtype+' independent native loads disagree')
    return {'n':12,'max_abs_force_N_moment_Nm_error':error.tolist(),
            'component_peak_relative_error':(error/scale).tolist(),
            'scope':'Native source aerodynamic formulas, imposed instantaneous alpha-dot and CL squared, matched atmosphere; not full stock FCS/engine comparison.'}


def python_response(md,h,V,cfg,channel,end=8.):
    alpha,theta,phi=np.deg2rad([cfg.alpha,cfg.theta,cfg.phi])
    u=np.zeros(7);u[6]=np.deg2rad(cfg.dS);u[3]=cfg.dT
    u[1]=np.deg2rad(cfg.dA);u[2]=np.deg2rad(cfg.dR)
    st=state(md,h,V,alpha,theta,u,phi=phi);x=st.x.copy();rows=[];times=[]
    for start,stop,sign in [(0.,1.,0),(1.,2.,1),(2.,3.,-1),(3.,end,0)]:
        st.u=u.copy();st.u[channel]+=np.deg2rad(.1)*sign
        t=np.linspace(start,stop,int((stop-start)*30)+1)
        sol=solve_ivp(lambda t,x:eom(t,x,st),(start,stop),x,t_eval=t,rtol=2e-8,atol=1e-10,max_step=.08)
        if not sol.success:raise RuntimeError(sol.message)
        x=sol.y[:,-1];keep=slice(None) if start==0 else slice(1,None)
        rows.extend(sol.y.T[keep]);times.extend(t[keep])
    return np.array(times),np.array(rows)-st.x


def check_aircraft(md,source,out):
    name=md.geometry['imported_aero'].data['aircraft_family'];spec=SPECS[name]
    check={'aircraft':name,'snapshots':snapshot_checks(md,source),'conditions':[]}
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(10,8),layout='constrained')
    for col,(h,V) in enumerate(spec['conditions']):
        cfg=level_flight_config(md,h,V,LINEAR=1,SIMUL=1,tf=3.)
        res=run(cfg,model=md,verbose=False)
        st=state(md,h,V,np.deg2rad(cfg.alpha),np.deg2rad(cfg.theta),
            np.array([0,np.deg2rad(cfg.dA),np.deg2rad(cfg.dR),cfg.dT,0,0,np.deg2rad(cfg.dS)]),phi=np.deg2rad(cfg.phi))
        residual=eom(0,st.x,st)[[0,1,2,6,7,8]]
        if max(abs(residual))>1e-7 or not np.isfinite(res.x).all():raise RuntimeError(name+' trim/flight failed')
        drift=float(np.max(abs(res.x[:,5]+h)))
        c={'altitude_m':h,'TAS_m_s':V,'trim':{'alpha_deg':cfg.alpha,'pitch_surface_deg':cfg.dS,'throttle':cfg.dT,
                'aileron_deg':cfg.dA,'rudder_deg':cfg.dR,'bank_deg':cfg.phi,'theta_deg':cfg.theta},
            'six_acceleration_trim_residual':residual.tolist(),'trim_cost':float(residual@residual),'three_second_altitude_drift_m':drift,'poles':pole_records(res.Fmodel),
            'full_system_max_eigenvalue_real':float(max(np.linalg.eigvals(res.Fmodel).real)),
            'control_response_peaks':{}}
        for row,(channel,label,k) in enumerate([(0,'pitch',7),(1,'roll',6),(2,'yaw',8)]):
            t,x=python_response(md,h,V,cfg,channel)
            rate=np.rad2deg(x[:,k]);c['control_response_peaks'][label+'_rate_deg_s']=float(max(abs(rate)))
            axes[row,col].plot(t,rate);axes[row,col].set(title=f'{name}, {h:g} m / {V:g} m/s',xlabel='Time (s)',ylabel=label+' rate (deg/s)');axes[row,col].grid(alpha=.3)
            np.savetxt(out/f'{name}_{int(h)}m_{label}.csv',np.column_stack([t,x]),delimiter=',',
                header='time_s,du,dv,dw,dnorth,deast,ddown,dp,dq,dr,dphi,dtheta,dpsi',comments='')
        np.savez(out/f'{name}_{int(h)}m_matrices.npz',A=res.Fmodel,B=res.Gmodel)
        check['conditions'].append(c)
    fig.suptitle('Python nonlinear responses to ±0.1° direct-surface doublets')
    fig.savefig(out/(name+'_responses.png'),dpi=140);plt.close(fig)
    return check


def main():
    import jsbsim
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-root',type=Path,default=Path(jsbsim.get_default_root_dir()))
    p.add_argument('--only',choices=list(SPECS),nargs='+');args=p.parse_args()
    out=ROOT/'benchmarks/results/project_pairings';out.mkdir(parents=True,exist_ok=True)
    results=[]
    for name in args.only or SPECS:
        path,md,source=extract_aircraft(args.source_root,name)
        r=check_aircraft(md,source,out);r['input']=str(path.relative_to(ROOT));results.append(r)
        (out/(name+'_checks.json')).write_text(json.dumps(r,indent=2)+'\n');print(name,'PASS',flush=True)
    write_pairing_manifest()


def write_pairing_manifest():
    manifest={'format':'flightv2.project_pairings','version':1,
        'pairings':[{'members':list(pair)} for pair in PAIRINGS],
        'demonstration_pairings':[{'members':['T38','MB339'],'purpose':'class demonstration'}],
        'demonstration_inputs':{'T38':{'kind':'json','path':'aircraft/t38_jsbsim.json'},
            'MB339':{'kind':'built_in','ACtype':'MB339'}},
        'demonstration_conditions':{'altitude_m':3050.,'TAS_m_s':130.},
        'inputs':{name:'aircraft/'+(SPECS[name]['stem'] if name in SPECS else 'f16')+'_jsbsim.json' for pair in PAIRINGS for name in pair},
        'conditions':{name:[list(c) for c in SPECS[name]['conditions']] if name in SPECS else [[3050.,160.],[6000.,200.]] for pair in PAIRINGS for name in pair},
        'checks':{name:'benchmarks/results/project_pairings/'+name+'_checks.json' for name in SPECS},
        'F16_existing_comparison':'benchmarks/results/f16_jsbsim/comparison.json',
        'scope':'Project pairings; each imported aircraft checked on its own source data and flight conditions. Paired aircraft need not have matching dynamics.'}
    (ROOT/'aircraft/project_pairings.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (ROOT/'benchmarks/results/project_pairings/pairings.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':main()
