"""Native Python evaluation of explicitly imported JSBSim aerodynamic data.

No JSBSim dependency is needed to load or fly an imported JSON file. This
reader supports only value/property/product/sum/power/absolute-value and 1D/2D/3D tables, as required by
the bundled course aircraft. Unsupported XML expressions are rejected, not approximated.
The import records loading, CG, inertia and configuration explicitly.
"""
from dataclasses import fields
from pathlib import Path
import json
import numpy as np
from .models import ModelData
from .aero import AeroOut, _thrust, TableRangeError
from .atmosphere import atmos

FT=.3048
LBF=4.4482216152605


def parse_expression(element):
    """Convert the supported XML subset to transparent, editable JSON data."""
    tag={'p':'property','v':'value'}.get(element.tag,element.tag)
    if tag=='value':return {'op':'value','value':float(element.text)}
    if tag=='property':return {'op':'property','name':element.text.strip()}
    if tag in ('product','sum','pow','abs'):return {'op':tag,'args':[parse_expression(e) for e in element]}
    if tag=='table':
        variables=[e.text.strip() for e in element.findall('independentVar')]
        if len(variables)==3:
            slices=[];breakpoints=[]
            for table in element.findall('tableData'):
                lines=[list(map(float,s.split())) for s in table.text.strip().splitlines() if s.strip()]
                breakpoints.append(float(table.get('breakPoint')))
                slices.append({'op':'table','inputs':variables[:2],'row':[s[0] for s in lines[1:]],
                    'column':lines[0],'values':[s[1:] for s in lines[1:]]})
            return {'op':'table3','input':variables[2],'breakpoints':breakpoints,'slices':slices}
        lines=[list(map(float,s.split())) for s in element.findtext('tableData').strip().splitlines() if s.strip()]
        if len(variables)==1:
            if any(len(s)!=2 for s in lines):raise ValueError('Invalid 1D table')
            return {'op':'table','inputs':variables,'row':[s[0] for s in lines],
                    'values':[s[1] for s in lines]}
        if len(variables)==2:
            return {'op':'table','inputs':variables,'row':[s[0] for s in lines[1:]],
                    'column':lines[0],'values':[s[1:] for s in lines[1:]]}
        raise ValueError('Only 1D/2D tables supported')
    raise ValueError(f'Unsupported aerodynamic expression: {tag}')


def compile_expression(e):
    op=e['op']
    if op=='value':
        value=float(e['value'])
        if not np.isfinite(value):raise ValueError('Nonfinite literal')
        return lambda p:value
    if op=='property':
        name=e['name'];return lambda p:p[name]
    if op in ('sum','pow','abs'):
        functions=[compile_expression(a) for a in e['args']]
        if op=='sum':return lambda p:sum(f(p) for f in functions)
        if op=='abs' and len(functions)==1:return lambda p:abs(functions[0](p))
        if op=='pow' and len(functions)==2:return lambda p:float(functions[0](p)**functions[1](p))
        raise ValueError('Invalid expression arity')
    if op=='product':
        functions=[compile_expression(a) for a in e['args']]
        def product(p):
            out=1.
            for f in functions:out*=f(p)
            return out
        return product
    if op=='table3':
        points=np.asarray(e['breakpoints'],float)
        slices=[compile_expression(t) for t in e['slices']]
        if len(points)<2 or len(points)!=len(slices) or not np.isfinite(points).all() or not np.all(np.diff(points)>0):
            raise ValueError('Invalid 3D table slice breakpoints')
        def table3(p):
            value=float(np.clip(p[e['input']],points[0],points[-1]))
            i=int(np.clip(np.searchsorted(points,value)-1,0,len(points)-2))
            t=(value-points[i])/(points[i+1]-points[i])
            return (1-t)*slices[i](p)+t*slices[i+1](p)
        return table3
    if op=='table':
        rows=np.asarray(e['row'],float);values=np.asarray(e['values'],float)
        inputs=e['inputs']
        if rows.ndim!=1 or len(rows)<2 or not np.all(np.diff(rows)>0) or not np.isfinite(rows).all() or not np.isfinite(values).all():
            raise ValueError('Table breakpoints/data must be finite and increasing')
        if len(inputs)==1:
            if values.shape!=rows.shape:raise ValueError('Invalid 1D shape')
            return lambda p:float(np.interp(p[inputs[0]],rows,values))
        if len(inputs)!=2:raise ValueError('Only 1D/2D tables supported')
        cols=np.asarray(e['column'],float)
        if cols.ndim!=1 or len(cols)<2 or not np.isfinite(cols).all() or not np.all(np.diff(cols)>0) or values.shape!=(len(rows),len(cols)):
            raise ValueError('Invalid 2D table shape/breakpoints')
        def table2(p):
            # Bilinear interpolation with constant edge extension, like JSBSim.
            x=float(np.clip(p[inputs[0]],rows[0],rows[-1]))
            i=int(np.clip(np.searchsorted(rows,x)-1,0,len(rows)-2))
            t=(x-rows[i])/(rows[i+1]-rows[i])
            return float((1-t)*np.interp(p[inputs[1]],cols,values[i])+t*np.interp(p[inputs[1]],cols,values[i+1]))
        return table2
    raise ValueError(f'Unsupported JSON expression: {op}')


class ImportedAero:
    def __init__(self,data):
        self.data=data
        self.functions=[(f['name'],f.get('axis'),compile_expression(f['expression'])) for f in data['functions']]

    def loads(self,md,alpha,beta,V,rates,h,u,*,density=None,sound_speed=None,alpha_dot=0.,reynolds=None):
        air=atmos(h);rho=air.airDens if density is None else density
        a=air.soundSpeed if sound_speed is None else sound_speed
        limits=self.data['limits'];M=V/a
        if not limits['mach'][0]<=M<=limits['mach'][1] or not limits['altitude_m'][0]<=h<=limits['altitude_m'][1] or not limits['alpha_rad'][0]<=alpha<=limits['alpha_rad'][1] or abs(beta)>limits['beta_abs_rad']:
            raise TableRangeError(f'{md.ACtype} is outside its declared teaching envelope; inspect limits in its JSON file')
        # Sutherland viscosity in SI for the Reynolds-dependent PC7 tables.
        mu=1.716e-5*(air.temp/273.15)**1.5*(273.15+110.4)/(air.temp+110.4)
        p={'aero/alpha-deg':float(np.rad2deg(alpha)),
           'aero/Re':rho*V*md.cBar/mu if reynolds is None else reynolds,
           'atmosphere/rho-slugs_ft3':rho*FT**3/14.59390293720636,
           'velocities/u-aero-fps':V*np.cos(alpha)*np.cos(beta)/FT,
           'aero/alpha-rad':alpha,'aero/beta-rad':beta,'velocities/mach':M,
           'aero/bi2vel':md.b/(2*V),'aero/ci2vel':md.cBar/(2*V),
           'aero/qbar-psf':.5*rho*V*V/(LBF/FT**2),
           'metrics/Sw-sqft':md.S/FT**2,'metrics/bw-ft':md.b/FT,'metrics/cbarw-ft':md.cBar/FT,
           'aero/h_b-mac-ft':h/md.b,
           'fcs/elevator-pos-rad':u[0]+u[6],
           # Direct physical surface inputs in the declared import convention.
           'fcs/aileron-pos-rad':u[1],'fcs/rudder-pos-rad':u[2],
           'fcs/flaperon-mix-rad':u[5], 'fcs/lef-pos-rad':self.data['configuration']['lef_rad'],
           'fcs/speedbrake-pos-rad':0.,'gear/gear-pos-norm':0.}
        if self.data.get('aircraft_family')=='T38':
            travel=self.data['configuration']['assumed_control_travel_rad']
            p.update({'fcs/elevator-pos-norm':(u[0]+u[6])/travel['pitch'],
                'fcs/left-aileron-pos-norm':u[1]/travel['aileron'],
                'fcs/right-aileron-pos-norm':-u[1]/travel['aileron'],
                'fcs/rudder-pos-norm':u[2]/travel['rudder'],
                'fcs/flap-pos-deg':float(np.rad2deg(u[5])),
                'fcs/mag-elevator-pos-rad':abs(u[0]+u[6]),
                'fcs/speedbrake-pos-norm':0.,'aero/alphadot-rad_sec':alpha_dot})
        p.update({'aero/mag-beta-rad':abs(beta),
            'aero/alphadot-rad_sec':alpha_dot,
            'fcs/left-aileron-pos-rad':u[1],
            'fcs/right-aileron-pos-rad':-u[1],
            'fcs/mag-elevator-pos-rad':abs(u[0]+u[6]),
            'fcs/flap-pos-deg':float(np.rad2deg(u[5])),
            'fcs/flap-pos-norm':u[5]/np.deg2rad(self.data['configuration'].get('flap_range_deg',40.)),
            'fcs/speedbrake-pos-norm':0.})
        p.update(self.data.get('fixed_properties',{}))
        p.update({f'velocities/{axis}-aero-rad_sec':v for axis,v in zip('pqr',rates)})
        p.update({f'velocities/{axis}-rad_sec':v for axis,v in zip('pqr',rates)})
        totals={axis:0. for axis in ['DRAG','SIDE','LIFT','ROLL','PITCH','YAW']}
        for name,axis,fn in self.functions:
            if axis is None:p[name]=fn(p)
        if self.data.get('current_lift_induced_drag'):
            lift=sum(fn(p) for name,axis,fn in self.functions if axis=='LIFT')
            p['aero/cl-squared']=(lift/(p['aero/qbar-psf']*p['metrics/Sw-sqft']))**2
        for name,axis,fn in self.functions:
            if axis is None:continue
            v=fn(p);p[name]=v
            if axis is not None:totals[axis]+=v
        D,Y,L=[totals[a]*LBF for a in ['DRAG','SIDE','LIFT']]
        ca,sa=np.cos(alpha),np.sin(alpha);cb,sb=np.cos(beta),np.sin(beta)
        # Native JSBSim DRAG/SIDE/LIFT are wind axes; flightv2 accepts alpha-rotated forces.
        force=np.array([-D*ca*cb-Y*ca*sb+L*sa,-D*sb+Y*cb,-D*sa*cb-Y*sa*sb-L*ca])
        moment=np.array([totals[a]*LBF*FT for a in ['ROLL','PITCH','YAW']])
        moment+=np.cross(self.data['aerorp_from_cg_body_m'],force)
        return force,moment


def load_imported_aircraft(path):
    data=json.loads(Path(path).read_text())
    if data.get('format')!='flightv2.jsbsim_aero' or data.get('version')!=1:
        raise ValueError('Expected flightv2.jsbsim_aero version 1')
    params=data['parameters']
    for n in ['mSim','Ixx','Iyy','Izz','S','b','cBar','StaticThrust']:
        if not np.isfinite(params[n]) or params[n]<=0:raise ValueError(f'{n} must be finite and positive')
    if not np.isfinite(params['Ixz']) or params['Ixx']*params['Izz']<=params['Ixz']**2:
        raise ValueError('Invalid inertia cross product')
    tensor=np.asarray(data.get('inertia_tensor_kg_m2',[[params['Ixx'],0,-params['Ixz']],[0,params['Iyy'],0],[-params['Ixz'],0,params['Izz']]]),float)
    if tensor.shape!=(3,3) or not np.isfinite(tensor).all() or not np.allclose(tensor,tensor.T) or np.min(np.linalg.eigvalsh(tensor))<=0:
        raise ValueError('Imported inertia tensor must be symmetric positive definite')
    if not np.allclose(np.diag(tensor),[params['Ixx'],params['Iyy'],params['Izz']]) or not np.isclose(tensor[0,2],-params['Ixz']):
        raise ValueError('Full inertia tensor disagrees with scalar inertia fields')
    aero=ImportedAero(data)
    tables={f.name:np.zeros(2) for f in fields(ModelData) if f.name.endswith('Table')}
    return ModelData(ACtype=data['name'],MODEL='Imported',**params,SMsim=0.,epsilon=0.,
        indep=np.array(data['limits']['mach']),moment_reference='cg',trim_label='stabilator',
        geometry={'imported_aero':aero,'source':data['source'],'configuration':data['configuration'],'inertia_tensor':tensor},**tables)


def imported_aero(x,u,alpha,beta,V,md):
    force,moment=md.geometry['imported_aero'].loads(md,alpha,beta,V,x[6:9],-x[5],u)
    qS=.5*atmos(-x[5]).airDens*V**2*md.S
    cx,cy,cz=force/qS
    return AeroOut(-cx*np.cos(alpha)-cz*np.sin(alpha),cx*np.sin(alpha)-cz*np.cos(alpha),cy,
        moment[0]/(qS*md.b),moment[1]/(qS*md.cBar),moment[2]/(qS*md.b),
        imported_thrust(md,u[3],-x[5],V))


def imported_thrust(md,throttle,h,V):
    data=md.geometry['imported_aero'].data
    thrust=_thrust(throttle,-h,atmos(h).airDens,md.StaticThrust)
    if data.get('propulsion_model',{}).get('kind')=='shaft_power_proxy':
        thrust*=data['propulsion_model']['reference_speed_m_s']/V
    return thrust


def solve_alpha_dot(md,x,V,alpha,beta,u,rhs):
    """Solve acceleration-dependent loads, including PC7 quadratic coupling.

    alphadot = (u*wdot - w*udot)/(u²+w²), with zero wind. The imported
    T38 contains a linear Cmadot term. PC7 alpha-rate lift also enters CL²,
    giving a scalar quadratic solved on the root continuous with the linear
    case. The contribution is applied once,
    after gravity and rigid-body transport, not by lagging the integrator.
    """
    aero=md.geometry['imported_aero']
    f0,m0=aero.loads(md,alpha,beta,V,x[6:9],-x[5],u,alpha_dot=0.)
    f1,m1=aero.loads(md,alpha,beta,V,x[6:9],-x[5],u,alpha_dot=1.)
    inertia=md.geometry['inertia_tensor']
    a=np.r_[(f1-f0)/md.mSim,np.linalg.solve(inertia,m1-m0)]
    b=np.zeros(6);den=x[0]**2+x[2]**2
    b[0]=-x[2]/den;b[2]=x[0]/den
    if aero.data.get('quadratic_alpha_dot_coupling'):
        fm,mm=aero.loads(md,alpha,beta,V,x[6:9],-x[5],u,alpha_dot=-1.)
        minus=np.r_[(fm-f0)/md.mSim,np.linalg.solve(inertia,mm-m0)]
        linear=(a-minus)/2;quadratic=(a+minus)/2
        qa=float(b@quadratic);qb=float(b@linear)-1.;qc=float(b@rhs)
        near=-qc/qb
        if abs(qa)<1e-14:adot=near
        else:
            disc=qb*qb-4*qa*qc
            if disc<0:raise ValueError('No real alpha-rate acceleration solution')
            q=-.5*(qb+np.copysign(np.sqrt(disc),qb))
            roots=[q/qa,qc/q] if abs(q)>1e-30 else [-qb/(2*qa)]
            adot=min(roots,key=lambda value:abs(value-near))
        return np.asarray(rhs)+linear*adot+quadratic*adot**2
    return np.linalg.solve(np.eye(6)-np.outer(a,b),rhs)


def level_flight_config(md, altitude_m, speed_m_s, **overrides):
    """Solve six steady-flight accelerations for an imported project aircraft.

    The original run() trim adjusts pitch/throttle only. Default loaded source
    aircraft can be laterally asymmetric. Here alpha, pitch surface, throttle,
    aileron, rudder and bank are free, beta/rates are zero, and pitch attitude
    enforces zero vertical speed. Returned Config has TRIM=0 to retain that
    solution; run it with model=md. All Jacobians still use finite differences.
    """
    from scipy.optimize import least_squares
    from .flight import Config
    from .equations_of_motion import SimState,eom
    if md.MODEL!='Imported':raise ValueError('Expected an imported aircraft')
    lim=md.geometry['imported_aero'].data['limits']
    def trial(z):
        alpha,pitch,throttle,aileron,rudder,phi=z
        theta=np.arctan(np.tan(alpha)*np.cos(phi))
        x=np.zeros(12);x[0]=speed_m_s*np.cos(alpha);x[2]=speed_m_s*np.sin(alpha)
        x[5]=-altitude_m;x[9]=phi;x[10]=theta
        u=np.zeros(7);u[6]=pitch;u[3]=throttle;u[1]=aileron;u[2]=rudder
        return SimState(md,u,x,speed_m_s,np.array([0.,1.]),np.zeros((2,7)),CONHIS=0)
    def residual(z):
        st=trial(z)
        return eom(0.,st.x,st)[[0,1,2,6,7,8]]
    low=max(lim['alpha_rad'][0]+1e-6,-.12);high=min(lim['alpha_rad'][1]-1e-6,.3)
    sol=least_squares(residual,[.06,-.02,.4,0.,0.,0.],
        bounds=([low,-.4,0.,-.3,-.3,-.15],[high,.4,1.,.3,.3,.15]),
        ftol=1e-12,gtol=1e-12,xtol=1e-12,max_nfev=300)
    if not sol.success or np.max(abs(residual(sol.x)))>1e-7:
        raise ValueError(f'{md.ACtype}: no six-acceleration level trim within bounds at {altitude_m:g} m, {speed_m_s:g} m/s')
    st=trial(sol.x)
    options=dict(ALTITUDE=altitude_m,Vunit='TASm',VELOCITY=speed_m_s,TRIM=0,
        alpha=np.rad2deg(sol.x[0]),theta=np.rad2deg(st.x[10]),phi=np.rad2deg(st.x[9]),
        dS=np.rad2deg(st.u[6]),dT=st.u[3],dA=np.rad2deg(st.u[1]),dR=np.rad2deg(st.u[2]),
        delu=np.zeros(7),jacobian_method='central')
    options.update(overrides)
    return Config(**options)
