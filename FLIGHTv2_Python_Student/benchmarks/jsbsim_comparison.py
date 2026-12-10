"""Reproducible cross-check of flightv2 against installed JSBSim aircraft.

Run from the project root: python benchmarks/jsbsim_comparison.py
JSBSim is an optional dependency. No aircraft files are changed.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flightv2.reference_aircraft import (reference_model, ReferenceCondition,
    reference_state, analytic_matrices, DYN)
from flightv2.equations_of_motion import eom

FT = .3048
SLUG = 14.5939029372
CASES = {'B747': (120., 'B747_PA'), 'f104': (150., 'F104_PA')}
LONG = [0, 2, 7, 10]
LAT = [1, 6, 8, 9]


def initialize(name):
    import jsbsim
    f = jsbsim.FGFDMExec(None)
    f.set_debug_level(0)
    if not f.load_model(name):
        raise RuntimeError(f'Cannot load JSBSim aircraft {name}')
    # This FlightGear-oriented subsystem expects an externally supplied range.
    if name == 'f104':
        f['systems/radar/range'] = 10000.
    f.set_dt(1/120)
    f['ic/h-sl-ft'] = 10000.
    f['ic/vt-fps'] = CASES[name][0]/FT
    f['gear/gear-cmd-norm'] = 0.
    f['fcs/flap-cmd-norm'] = 0.
    f['propulsion/set-running'] = -1
    f['propulsion/fuel_freeze'] = 1
    f.run_ic()
    f.do_trim(0)  # longitudinal steady, level flight; pitch trim is adjusted
    if not np.isfinite(f['aero/alpha-rad']):
        raise RuntimeError('Nonfinite trim')
    return f


def transformation(x0):
    """JSBSim [Vt,alpha,theta,q,beta,phi,p,psi,r,lat,lon,h] to SI body states.

    Tangent-plane position scaling at the equator. Only dynamic submatrices
    are used for the mode check, so Earth-radius position scaling is immaterial.
    """
    V, a, th, q, be, ph, p, ps, r, lat, lon, h = x0
    V *= FT
    T = np.zeros((12,12))
    T[0,0] = FT*np.cos(a)*np.cos(be)
    T[0,1] = -V*np.sin(a)*np.cos(be)
    T[0,4] = -V*np.cos(a)*np.sin(be)
    T[1,0] = FT*np.sin(be); T[1,4] = V*np.cos(be)
    T[2,0] = FT*np.sin(a)*np.cos(be)
    T[2,1] = V*np.cos(a)*np.cos(be)
    T[2,4] = -V*np.sin(a)*np.sin(be)
    for target,source in [(6,6),(7,3),(8,8),(9,5),(10,2),(11,7)]:
        T[target,source] = 1.
    T[3,9] = 6378137.+h*FT
    T[4,10] = (6378137.+h*FT)*np.cos(lat)
    T[5,11] = -FT
    return T


def body_state(f):
    return np.array([f[p]*FT for p in ['velocities/u-fps','velocities/v-fps',
                     'velocities/w-fps']] + [0.,0.,-f['position/h-sl-ft']*FT]
        + [f[p] for p in ['velocities/p-rad_sec','velocities/q-rad_sec',
             'velocities/r-rad_sec','attitude/phi-rad','attitude/theta-rad',
             'attitude/psi-rad']])


def matched_model(name, f, lin):
    """Transfer local load derivatives, NOT a global aero database.

    Remove the port's own gravity and transport terms before inserting the
    JSBSim dynamic-state derivatives. Thus those columns are shared inputs,
    not independent validation evidence. Attitude kinematics and gravity are
    still assembled by flightv2; altitude dependence is deliberately frozen.
    """
    md = reference_model(CASES[name][1])
    x = body_state(f); u = np.zeros(7)
    th = x[10]
    ref = ReferenceCondition(CASES[name][0], -x[5], th, x, u,
        np.zeros((6,6)), np.zeros((6,7)), np.eye(6),
        np.array([9.80665*np.sin(th),0.,-9.80665*np.cos(th),0.,0.,0.]),
        f'JSBSim bundled {name}, locally extracted load Jacobian',
        'Clean configuration; frozen local derivatives; zero incremental controls')
    inertias = {key: f[f'inertia/{key.lower()}-slugs_ft2']*SLUG*FT**2
                for key in ['Ixx','Iyy','Izz','Ixz']}
    md = replace(md, ACtype=f'JSBSim_{name}_local',
                 mSim=f['inertia/mass-slugs']*SLUG, reference=ref, **inertias)
    T = transformation(np.asarray(lin.x0))
    A = T@np.asarray(lin.system_matrix)@np.linalg.inv(T)
    bare, _ = analytic_matrices(md)
    J = (A-bare)[np.ix_(DYN,DYN)]
    return replace(md,reference=replace(ref,J=J)), A


def central_jacobian(st):
    """Finite differences of the actual Python nonlinear equations."""
    x = st.x
    A = np.empty((12,12))
    for i in range(12):
        h = 1e-5*max(abs(x[i]),1.)
        d = np.zeros(12); d[i] = h
        A[:,i] = (eom(0,x+d,st)-eom(0,x-d,st))/(2*h)
    return A


def poles(A, indices):
    return sorted(np.linalg.eigvals(A[np.ix_(indices,indices)]),
                  key=lambda z:(round(z.imag,7),z.real))


def pole_records(A):
    return {label: [[float(z.real),float(z.imag)] for z in poles(A,ix)]
            for label,ix in [('longitudinal',LONG),('lateral',LAT)]}


def free_response(name, md, disturbance, duration=20., amplitude_deg=.1):
    """Subtract an unperturbed JSBSim run to remove baseline drift.

    Reinitialize each trimmed run with identical alpha and speed. Theta or
    phi alone is perturbed, so the longitudinal test is a flight-path-angle
    disturbance, not an angle-of-attack disturbance. No controls are changed.
    """
    histories=[]
    for amplitude in [0.,amplitude_deg]:
        f = initialize(name)
        a = f['aero/alpha-deg']; th = np.rad2deg(f['attitude/theta-rad'])
        f['ic/alpha-deg'] = a
        f['ic/theta-deg'] = th+(amplitude if disturbance == 'theta' else 0.)
        f['ic/phi-deg'] = amplitude if disturbance == 'phi' else 0.
        f.run_ic()
        rows=[body_state(f)]
        for _ in range(round(duration*120)):
            if not f.run():
                raise RuntimeError('JSBSim stopped unexpectedly')
            rows.append(body_state(f))
        histories.append(np.array(rows))
    jsdelta = histories[1]-histories[0]
    # Use observed initial difference to avoid assumptions about IC precedence.
    x0 = md.reference.x.copy(); x0 += jsdelta[0]
    st=reference_state(md)
    t = np.arange(len(jsdelta))/120
    sol=solve_ivp(lambda t,x:eom(t,x,st),(0,duration),x0,t_eval=t,
                  rtol=1e-9,atol=1e-11,max_step=.025)
    if not sol.success:
        raise RuntimeError(sol.message)
    portdelta=sol.y.T-md.reference.x
    # Position is not compared: JSBSim uses geodetic coordinates.
    return t,jsdelta,portdelta


def run_case(name, output):
    import jsbsim
    f = initialize(name); lin = jsbsim.FGLinearization(f)
    expected=('Vt','Alpha','Theta','Q','Beta','Phi','P','Psi','R','Latitude','Longitude','Alt')
    if tuple(lin.x_names) != expected:
        raise ValueError(f'Unsupported JSBSim state order: {lin.x_names}')
    md,Ajs = matched_model(name,f,lin)
    st=reference_state(md); Ap=central_jacobian(st)
    aircraft_file=Path(jsbsim.get_default_root_dir())/'aircraft'/name/f'{name}.xml'
    data={'aircraft':name,'jsbsim_version':jsbsim.__version__,
          'aircraft_xml_sha256':hashlib.sha256(aircraft_file.read_bytes()).hexdigest(),
          'trim':{'TAS_m_s':md.reference.speed,'altitude_m':md.reference.altitude,
                  'alpha_deg':f['aero/alpha-deg'],'theta_deg':np.rad2deg(md.reference.theta),
                  'mass_kg':md.mSim,'elevator_deg':np.rad2deg(f['fcs/elevator-pos-rad']),
                  'throttle_norm':f['fcs/throttle-cmd-norm'],
                  'flaps_norm':f['fcs/flap-pos-norm'],'gear_norm':f['gear/gear-pos-norm'],
                  'acceleration_m_s2':[f[f'accelerations/{c}dot-ft_sec2']*FT for c in 'uvw']},
          'jsbsim_poles':pole_records(Ajs),'python_local_poles':pole_records(Ap),
          'matrix_max_abs_difference':{},'responses':{},
          'jsbsim_altitude_column_body_SI':Ajs[:,5].tolist()}
    for label,ix in [('longitudinal',LONG),('lateral',LAT)]:
        data['matrix_max_abs_difference'][label]=float(np.max(abs((Ap-Ajs)[np.ix_(ix,ix)])))
    ref=reference_model(CASES[name][1]); Ar,_=analytic_matrices(ref)
    data['published_reference']={'name':ref.ACtype,'TAS_m_s':ref.reference.speed,
         'altitude_m':ref.reference.altitude,'mass_kg':ref.mSim,'poles':pole_records(Ar),
         'source':ref.reference.source,
         'warning':'Different aerodynamic source, condition and configuration; not a pass/fail comparison.'}
    np.savez(output/f'{name}_matrices.npz',jsbsim_A_body_SI=Ajs,python_A_body_SI=Ap,
             extracted_load_J=md.reference.J,trim_state=md.reference.x,
             jsbsim_A_native=np.asarray(lin.system_matrix),
             jsbsim_B_native=np.asarray(lin.input_matrix))
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for row,(disturbance,channels) in enumerate([('theta',[7,10]),('phi',[6,9])]):
        t,j,p=free_response(name,md,disturbance)
        full=solve_ivp(lambda t,x:Ajs@x,(0,t[-1]),j[0],t_eval=t,
                       rtol=1e-10,atol=1e-12)
        linear=full.y.T
        frozen_A=Ajs.copy(); frozen_A[:,5]=0.
        frozen=solve_ivp(lambda t,x:frozen_A@x,(0,t[-1]),j[0],t_eval=t,
                         rtol=1e-10,atol=1e-12).y.T
        np.savetxt(output/f'{name}_{disturbance}_response.csv',
            np.column_stack([t,j[:,DYN],j[:,9:12],p[:,DYN],p[:,9:12]]),delimiter=',',
            header='time_s,js_du,js_dv,js_dw,js_dp,js_dq,js_dr,js_dphi,js_dtheta,js_dpsi,py_du,py_dv,py_dw,py_dp,py_dq,py_dr,py_dphi,py_dtheta,py_dpsi',comments='')
        metrics={}
        for col,k in enumerate(channels):
            label={7:'q',10:'theta',6:'p',9:'phi'}[k]
            error=np.rad2deg(p[:,k]-j[:,k]); peak=np.max(abs(np.rad2deg(j[:,k])))
            metrics[label]={'max_abs_error_deg_or_deg_s':float(np.max(abs(error))),
                            'rms_error_deg_or_deg_s':float(np.sqrt(np.mean(error**2))),
                            'peak_jsbsim_deg_or_deg_s':float(peak),
                            'jsbsim_full_linear_max_abs_error':float(np.max(abs(np.rad2deg(linear[:,k]-j[:,k])))),
                            'frozen_altitude_linear_vs_python_max_abs_error':float(np.max(abs(np.rad2deg(frozen[:,k]-p[:,k]))))}
            ax=axs[row,col]; ax.plot(t,np.rad2deg(j[:,k]),label='JSBSim nonlinear')
            ax.plot(t,np.rad2deg(p[:,k]),'--',label='Python, shared local loads')
            ax.plot(t,np.rad2deg(linear[:,k]),':',label='JSBSim full linear')
            ax.set(xlabel='Time (s)',ylabel=f'{label} perturbation (deg'+('/s)' if k in [6,7] else ')'),
                   title=f'Initial {disturbance} +0.1 deg'); ax.grid(alpha=.3)
        data['responses'][disturbance]=metrics
    axs[0,0].legend(fontsize=8)
    fig.suptitle(f'{name}: clean, 3048 m; shared local derivatives, different plants')
    fig.savefig(output/f'{name}_responses.png',dpi=160);plt.close(fig)
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('benchmarks/results/jsbsim'))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    results=[run_case(name,args.output) for name in CASES]
    (args.output/'comparison.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))

if __name__ == '__main__':
    main()
