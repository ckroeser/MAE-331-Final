"""Format the locally bundled JSBSim T38 data as a standalone course input.

Physical control travel is explicitly assumed because the source aerodynamics
use normalized controls without giving angular calibration. Stock scheduling,
yaw augmentation and turbine dynamics are not imported. Tables are retained.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flightv2 import load_aircraft
from flightv2.jsbsim_data import parse_expression
from mb339_jsbsim import FT,SLUG,LBF,ROOT


def build_t38_input(source_root):
    import jsbsim
    xml=source_root/'aircraft/T38/T38.xml';root=ET.parse(xml).getroot()
    f=jsbsim.FGFDMExec(str(source_root));f.set_debug_level(0);f.load_model('T38')
    f['ic/h-sl-ft']=10000;f['ic/vt-fps']=450;f.run_ic()
    J=np.asarray(f.get_mass_balance().get_J())*SLUG*FT**2
    cg=np.array([f['inertia/cg-'+a+'-in'] for a in 'xyz'])*.0254
    metrics=root.find('metrics');rp=np.array([float(metrics.find("location[@name='AERORP']/"+a).text) for a in 'xyz'])*.0254
    params=dict(mSim=f['inertia/mass-slugs']*SLUG,Ixx=J[0,0],Iyy=J[1,1],Izz=J[2,2],Ixz=-J[0,2],
        S=float(metrics.findtext('wingarea'))*FT**2,b=float(metrics.findtext('wingspan'))*FT,
        cBar=float(metrics.findtext('chord'))*FT,StaticThrust=2*2050*LBF)
    functions=[]
    for axis in root.find('aerodynamics').findall('axis'):
        for fn in axis.findall('function'):
            expr=[e for e in fn if e.tag!='description']
            if len(expr)!=1:raise ValueError('Expected one expression')
            functions.append(dict(name=fn.get('name'),axis=axis.get('name'),description=fn.findtext('description',''),
                                   expression=parse_expression(expr[0])))
    data={'format':'flightv2.jsbsim_aero','version':1,'name':'T38_JSBSim_direct','aircraft_family':'T38',
        'parameters':params,'aerorp_from_cg_body_m':((rp-cg)*[-1,1,-1]).tolist(),
        'source':{'path':str(xml),'sha256':hashlib.sha256(xml.read_bytes()).hexdigest(),
            'jsbsim_version':jsbsim.__version__,'upstream':'https://github.com/JSBSim-Team/jsbsim/blob/master/aircraft/T38/T38.xml',
            'fileheader':ET.tostring(root.find('fileheader'),encoding='unicode'),
            'quality':'Educational Aeromatic/public-data/estimated model; source does not claim flight-test validation. Executable tables take precedence over header summary.'},
        'configuration':{'loading':'Default source fuel (two tanks) and empty mass; mass/inertia/CG frozen',
            'cg_structural_m':cg.tolist(),'lef_rad':0.,'gear':0.,'speedbrake':0.,
            'assumed_control_travel_deg':{'pitch':20.,'aileron':20.,'rudder':30.},
            'assumed_control_travel_rad':{'pitch':float(np.deg2rad(20)),'aileron':float(np.deg2rad(20)),'rudder':float(np.deg2rad(30))},
            'control_calibration_source':'Explicit user-approved teaching assumptions, not published T38 angular travel. Source normalized units are mapped linearly to these angles, bypassing stock feel/limits.',
            'controls':'u0+u6: pitch; left aileron=u1/20deg, right=-u1/20deg; rudder=u2/30deg; flap degrees converted from u5 radians; u4 unused',
            'propulsion':'Two 2050 lbf military reference thrust ratings with flightv2 lapse law; no afterburner/spool dynamics',
            'flight_control':'Direct surfaces; stock Mach feel and yaw augmentation bypassed'},
        'alpha_dot_coupling':True,'current_lift_induced_drag':True,
        'limits':{'mach':[.2,.8],'altitude_m':[500.,10000.],'alpha_rad':[-.1,.25],'beta_abs_rad':.1},
        'functions':functions}
    path=ROOT/'aircraft/t38_jsbsim.json';path.write_text(json.dumps(data,indent=2)+'\n')
    source=ROOT/'aircraft/sources/T38.xml';source.parent.mkdir(parents=True,exist_ok=True);source.write_bytes(xml.read_bytes())
    return path,load_aircraft(path)

if __name__=='__main__':
    import jsbsim
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,default=Path(jsbsim.get_default_root_dir()))
    p,md=build_t38_input(parser.parse_args().source_root)
    print(p);print(json.dumps(md.geometry['imported_aero'].data['parameters'],indent=2))
