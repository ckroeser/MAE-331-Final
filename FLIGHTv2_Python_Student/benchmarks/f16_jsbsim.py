"""Build an F-16 student input from local JSBSim data and cross-check it.

The Python aircraft input preserves full aerodynamic tables, frozen loading
and CG. A native JSBSim comparison copy uses those same source aero functions,
direct physical surfaces and a matched simple jet law, with no stock FBW.
"""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flightv2.jsbsim_data import parse_expression
from flightv2 import load_aircraft, atmos, eom
from mb339_jsbsim import (new_fdm,set_conditions,trim_python,trim_jsbsim,jacobians,
    responses,accelerations,CONTROL_NAMES,FT,SLUG,LB,LBF,ROOT,export_model,state)
from jsbsim_comparison import pole_records,LONG,LAT

NAME='F16_direct'
DIRECTORY=ROOT/'benchmarks/jsbsim_aircraft'
f16_conditions=partial(set_conditions,control_prefix='f16')
f16_fdm=partial(new_fdm,model_name=NAME)


def build_input(source_root):
    import jsbsim
    xml_path=source_root/'aircraft/f16/f16.xml'
    source=ET.parse(xml_path).getroot()
    # The native loader resolves tank and pilot mass/CG/inertia at default loading.
    f=jsbsim.FGFDMExec(str(source_root));f.set_debug_level(0)
    if not f.load_model('f16'):raise RuntimeError('Cannot load source F16')
    f['ic/h-sl-ft']=10000;f['ic/vt-fps']=500;f.run_ic()
    J=np.asarray(f.get_mass_balance().get_J())*SLUG*FT**2
    if np.max(abs(J[[0,1],[1,2]]))>1e-8:raise ValueError('Nonzero Ixy/Iyz not supported')
    metrics=source.find('metrics')
    cg=np.array([f['inertia/cg-'+a+'-in'] for a in 'xyz'])*.0254
    rp=np.array([float(metrics.find("location[@name='AERORP']/"+a).text) for a in 'xyz'])*.0254
    offset=(rp-cg)*[-1,1,-1]
    params=dict(mSim=f['inertia/mass-slugs']*SLUG,Ixx=J[0,0],Iyy=J[1,1],Izz=J[2,2],Ixz=-J[0,2],
        S=float(metrics.findtext('wingarea'))*FT**2,b=float(metrics.findtext('wingspan'))*FT,
        cBar=float(metrics.findtext('chord'))*FT,StaticThrust=17800*LBF)
    functions=[]
    for element in source.find('aerodynamics'):
        group=[element] if element.tag=='function' else list(element) if element.tag=='axis' else []
        for fn in group:
            if fn.tag!='function':raise ValueError('Unsupported aerodynamic axis child')
            expression=[e for e in fn if e.tag!='description']
            if len(expression)!=1:raise ValueError('Expected one aerodynamic expression')
            functions.append(dict(name=fn.get('name'),axis=element.get('name') if element.tag=='axis' else None,
                description=fn.findtext('description',''),expression=parse_expression(expression[0])))
    data={'format':'flightv2.jsbsim_aero','version':1,'name':'F16_JSBSim_direct',
        'source':{'path':str(xml_path),'sha256':hashlib.sha256(xml_path.read_bytes()).hexdigest(),
            'jsbsim_version':jsbsim.__version__,'upstream':'https://github.com/JSBSim-Team/jsbsim/blob/master/aircraft/f16/f16.xml',
            'fileheader':ET.tostring(source.find('fileheader'),encoding='unicode'),
            'license':'GPL (General Public License); preserve original author/license notice when distributing derived data.'},
        'parameters':params,'aerorp_from_cg_body_m':offset.tolist(),
        'configuration':{'loading':'JSBSim default fuel and pilot; entire mass/inertia frozen; see parameters',
            'cg_structural_m':cg.tolist(),'lef_rad':0.,'gear':0.,'speedbrake_rad':0.,
            'controls':'Physical radians, ideal actuators. u0+u6: stabilator; JSBSim aileron=u1, rudder=u2; flap=u5.',
            'propulsion':'17800 lbf military-rated reference thrust with flightv2 lapse law; no afterburner/spool dynamics',
            'flight_control':'Stock fly-by-wire/schedules bypassed in both comparison models'},
        'limits':{'mach':[.2,.85],'altitude_m':[500.,10000.],'alpha_rad':[-.1,.3],'beta_abs_rad':.1},
        'functions':functions}
    path=ROOT/'aircraft/f16_jsbsim.json';path.write_text(json.dumps(data,indent=2)+'\n')
    # Preserve the complete upstream source and GPL notice alongside derived input.
    original=ROOT/'aircraft/sources/f16.xml';original.parent.mkdir(parents=True,exist_ok=True)
    original.write_bytes(xml_path.read_bytes())
    md=load_aircraft(path)
    # Native comparison copy: source aerodynamics unchanged, fixed mass/inertia/CG.
    native=ET.Element('fdm_config',name=NAME,version='2.0',release='BETA')
    import copy
    native.append(copy.deepcopy(source.find('fileheader')))
    native.find('fileheader/description').text='F16 clean direct-surface benchmark; stock FBW/engine replaced, source aerodynamics retained.'
    native.append(copy.deepcopy(metrics))
    mb=ET.SubElement(native,'mass_balance',negated_crossproduct_inertia='false')
    for key in ['Ixx','Iyy','Izz','Ixz']:ET.SubElement(mb,key.lower(),unit='SLUG*FT2').text=str(params[key]/(SLUG*FT**2))
    ET.SubElement(mb,'emptywt',unit='LBS').text=str(params['mSim']/LB)
    position=ET.SubElement(mb,'location',name='CG',unit='M')
    for a,v in zip('xyz',cg):ET.SubElement(position,a).text=str(v)
    ET.SubElement(native,'ground_reactions')
    # Reuse only the already checked XML thrust expression, not its aero tables.
    template=ET.parse(export_model(DIRECTORY)).getroot()
    ext=copy.deepcopy(template.find('external_reactions'))
    for e in ext.iter():
        if e.text and 'mb339/' in e.text:e.text=e.text.replace('mb339/','f16/')
    thrust_values=ext.find('force/function/product').findall('value')
    thrust_values[0].text=str(params['StaticThrust']/LBF)
    # Relocate the matched force to this aircraft's CG, not structural origin.
    for a,v in zip('xyz',cg):ext.find('force/location/'+a).text=str(v)
    native.append(ext);ET.SubElement(native,'propulsion')
    fc=ET.SubElement(native,'flight_control',name='Direct surfaces; no FBW')
    ch=ET.SubElement(fc,'channel',name='Physical controls')
    mapping={'fcs/elevator-pos-rad':('sum',[('elevator-rad',1),('pitch-trim-rad',1)]),
        'fcs/aileron-pos-rad':('sum',[('aileron-rad',1)]),
        'fcs/rudder-pos-rad':('sum',[('rudder-rad',1)]),
        'fcs/flaperon-mix-rad':('sum',[('flap-rad',1)])}
    for target,(operation,inputs) in mapping.items():
        e=ET.SubElement(ch,'fcs_function',name=target)
        terms=ET.SubElement(ET.SubElement(e,'function'),operation)
        for name,sign in inputs:
            ET.SubElement(terms,'property').text='f16/'+name
            if operation=='sum' and len(inputs)==1:ET.SubElement(terms,'value').text='0'
            if sign!=1:ET.SubElement(terms,'value').text=str(sign)
        ET.SubElement(e,'output').text=target
    # Properties otherwise provided by stock gear/flap schedules are explicit constants.
    for name in ['fcs/lef-pos-rad','fcs/speedbrake-pos-rad','gear/gear-pos-norm']:
        e=ET.SubElement(ch,'fcs_function',name=name)
        ET.SubElement(ET.SubElement(e,'function'),'value').text='0'
        ET.SubElement(e,'output').text=name
    native.append(copy.deepcopy(source.find('aerodynamics')))
    folder=DIRECTORY/NAME;folder.mkdir(parents=True,exist_ok=True);ET.indent(native)
    ET.ElementTree(native).write(folder/f'{NAME}.xml',encoding='utf-8',xml_declaration=True)
    return path,md


def snapshot_checks(md):
    rng=np.random.default_rng(16);f=f16_fdm(DIRECTORY);errs=[];aerrs=[]
    for _ in range(25):
        h=rng.uniform(1000,9000);V=rng.uniform(.3,.75)*atmos(h).soundSpeed
        alpha=rng.uniform(-.03,.15);beta=rng.uniform(-.05,.05);rates=rng.uniform(-.02,.02,3)
        u=rng.uniform(-.025,.025,7);u[3]=.4
        f16_conditions(f,h,V,alpha,alpha,u,beta,0.,rates)
        # Equal atmospheric inputs isolate the independent table/force implementations.
        force,moment=md.geometry['imported_aero'].loads(md,alpha,beta,V,rates,h,u,
            density=f['atmosphere/rho-slugs_ft3']*SLUG/FT**3,sound_speed=f['atmosphere/a-fps']*FT)
        jf=np.array([f['forces/fb'+a+'-aero-lbs'] for a in 'xyz'])*LBF
        jm=np.array([f['moments/'+a+'-aero-lbsft'] for a in 'lmn'])*LBF*FT
        errs.append(np.r_[force-jf,moment-jm])
        st=state(md,h,V,alpha,alpha,u,beta,0.,rates)
        aerrs.append(accelerations(f)-eom(0,st.x,st)[[0,1,2,6,7,8]])
    return {'n':25,'force_N_moment_Nm_max_abs_difference':np.max(abs(np.array(errs)),axis=0).tolist(),
            'native_atmosphere_acceleration_max_abs_difference':np.max(abs(np.array(aerrs)),axis=0).tolist()}


def main():
    import jsbsim
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,default=Path(jsbsim.get_default_root_dir()))
    args=parser.parse_args();path,md=build_input(args.source_root)
    out=ROOT/'benchmarks/results/f16_jsbsim';out.mkdir(parents=True,exist_ok=True)
    result={'input':str(path.relative_to(ROOT)),'configuration':md.geometry['configuration'],
        'source':md.geometry['source'],'snapshots':snapshot_checks(md),'cases':[]}
    if max(result['snapshots']['force_N_moment_Nm_max_abs_difference'])>.1:
        raise RuntimeError('Imported loads disagree with native JSBSim; stop before comparing modes')
    for h,V in [(3050.,160.),(6000.,200.)]:
        z=trim_python(md,h,V);f=f16_fdm(DIRECTORY)
        zj=trim_jsbsim(f,h,V,z,condition_setter=f16_conditions)
        As,Bs=jacobians(f,md,h,V,z,condition_setter=f16_conditions)
        c={'altitude_m':h,'TAS_m_s':V,'python_trim':z.tolist(),'jsbsim_trim':zj.tolist(),
           'python_poles':pole_records(As[0]),'jsbsim_poles':pole_records(As[1]),
           'max_pole_relative_difference':{},'responses':{}}
        for label,ix in [('longitudinal',LONG),('lateral',LAT)]:
            p=np.linalg.eigvals(As[0][np.ix_(ix,ix)]);j=np.linalg.eigvals(As[1][np.ix_(ix,ix)])
            rows,cols=linear_sum_assignment(abs(p[:,None]-j[None,:]))
            c['max_pole_relative_difference'][label]=float(max(abs(p[rows]-j[cols])/np.maximum(abs(j[cols]),1e-8)))
        tag=str(int(h))+'m';np.savez(out/f'{tag}_matrices.npz',python_A=As[0],jsbsim_A=As[1],python_B=Bs[0],jsbsim_B=Bs[1])
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(3,2,figsize=(11,8),layout='constrained')
        for row,(channel,label,ix) in enumerate([(0,'stabilator',[7,10]),(1,'aileron',[6,9]),(2,'rudder',[8,1])]):
            t,j,p=responses(DIRECTORY,md,h,V,z,channel,duration=12.,amplitude_deg=.1,
                factory=f16_fdm,condition_setter=f16_conditions,control_prefix='f16')
            saved=[0,1,2,5,6,7,8,9,10,11]
            np.savetxt(out/f'{tag}_{label}.csv',np.column_stack([t,j[:,saved],p[:,saved]]),delimiter=',',
                header='time_s,'+','.join(prefix+n for prefix in ['js_','py_'] for n in ['du','dv','dw','ddown','dp','dq','dr','dphi','dtheta','dpsi']),comments='')
            metrics={}
            for col,k in enumerate(ix):
                scale=1 if k==1 else 180/np.pi;name={7:'q (deg/s)',10:'theta (deg)',6:'p (deg/s)',9:'phi (deg)',8:'r (deg/s)',1:'v (m/s)'}[k]
                a,b=j[:,k]*scale,p[:,k]*scale
                metrics[name]={'max_abs_error':float(max(abs(a-b))),'jsbsim_peak':float(max(abs(a)))}
                ax=axes[row,col];ax.plot(t,a,label='JSBSim, direct surfaces');ax.plot(t,b,'--',label='Python, imported F16')
                ax.set(xlabel='Time (s)',ylabel=name,title=f'{label} ±0.1 degree doublet');ax.grid(alpha=.3)
            c['responses'][label]=metrics
        axes[0,0].legend(fontsize=8);fig.suptitle(f'F16 source data: no FBW; {h:g} m, {V:g} m/s')
        fig.savefig(out/f'{tag}_responses.png',dpi=160);plt.close(fig);result['cases'].append(c)
    (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
