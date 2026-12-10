"""Local approach models: Quaderno 16 B747 and NASA CR-2144 F-104A.

These are Taylor expansions of total non-gravitational loads, embedded in the
existing nonlinear rigid-body plant. They are NOT global aerodynamic databases.
All derivatives are at the stated condition; all public arrays use SI/radians.
F-104 published starred moments already include the product of inertia.
"""
from dataclasses import dataclass, fields
import numpy as np
from .models import ModelData

G = 9.80665
FT = .3048
SLUG = 14.5939029372
LB = .45359237
DYN = np.array([0, 1, 2, 6, 7, 8])


@dataclass(frozen=True)
class ReferenceCondition:
    speed: float
    altitude: float
    theta: float
    x: np.ndarray
    u: np.ndarray
    J: np.ndarray  # normalized total loads vs [u,v,w,p,q,r]
    B: np.ndarray  # normalized total loads vs seven controls
    E: np.ndarray  # acceleration-derivative descriptor matrix
    bias: np.ndarray
    source: str
    notes: str


def reference_model(name):
    """Build a selectable fixed-condition reference aircraft.

    Elevator and stabilator inputs both address the same pitch effector; use
    only one at a time. Throttle gain is a teaching calibration (2D/m), not
    measured engine dynamics. Baseline controls are perturbation origins,
    except throttle=0.5. The trim force bias enforces exact level equilibrium.
    """
    J = np.zeros((6, 6)); B = np.zeros((6, 7)); E = np.eye(6)
    theta = 0.
    if name == "B747_PA":
        V = 85.07
        mass = 255753.; S = 510.97; b = 59.64; c = 8.32
        ix, iy, iz, ixz = 1.94e7, 4.38e7, 6.14e7, -3.02e6
        qS = .5*1.225*V**2*S
        k = qS/mass; km = qS*c/iy
        cl, cd = 1.11, .10
        J[0,0] = -2*k*cd/V
        J[0,2] = k*(cl-.66)/V
        J[2,0] = -2*k*cl/V
        J[2,2] = -k*(cd+5.70)/V
        J[2,4] = -k*c/(2*V)*5.40
        J[4,2] = km*(-1.26)/V
        J[4,4] = km*c/(2*V)*(-20.80)
        E[2,2] -= -k*c/(2*V**2)*6.70
        E[4,2] -= km*c/(2*V**2)*(-3.20)
        B[2,0] = -k*.338; B[4,0] = km*(-1.34)
        # Stability-axis lateral derivatives; couple L,N once through inertia.
        inertia = np.array([[ix,-ixz],[-ixz,iz]])
        for column, roll, yaw, scale in (
                (1,-.221,.150,1/V), (3,-.450,-.121,b/(2*V)),
                (5,.101,-.300,b/(2*V))):
            J[[3,5],column] = np.linalg.solve(inertia, qS*b*scale*np.array([roll,yaw]))
        J[1,1] = k*(-.96)/V
        for column, roll, yaw in ((1,.0461,.0064),(2,.007,-.109)):
            B[[3,5],column] = np.linalg.solve(inertia,qS*b*np.array([roll,yaw]))
        B[1,2] = k*.175
        source = "DSV-DQV Quaderno 16, Tables 16.3/16.11, condition 2; sections 16.6.1/16.8.1"
        notes = ("Fixed trim-stability axes, physical body alpha=5.7 deg. "
                 "Uses CL=1.11 from worked longitudinal example (table rounds to 1.10). "
                 "Printed lateral matrix omits gravity bank coupling. Inertias are stability-axis values.")
    elif name == "F104_PA":
        V = 287*FT; theta = np.deg2rad(2.30)
        mass = 14226*LB; S = 196.1*FT**2; b = 21.94*FT; c = 9.55*FT
        ix,iy,iz,ixz = np.array([3582,55802,56669,2588])*SLUG*FT**2
        qS = 97.8*(LB*G/FT**2)*S
        cd = .263
        # Body-axis dimensional derivatives, Table III-3, PA column 1.
        J[0,0] = -.0737; J[0,2] = .0631
        J[2,0] = -.204; J[2,2] = -.570
        J[4,0] = .000294/FT; J[4,2] = -.00732/FT
        J[4,4] = -.317; E[4,2] -= -.000304/FT
        B[[0,2,4],0] = [1.19*FT,-29.7*FT,-4.79]
        # Table III-9: moment entries are starred, already inertia-coupled.
        J[1,1] = -.178
        J[[3,5],1] = np.array([-20.9,2.68])/V
        J[[3,5],3] = [-1.38,-.0993]
        J[[3,5],5] = [1.16,-.157]
        B[[3,5],1] = [4.76,.266]
        B[1,2] = .0317*V
        B[[3,5],2] = [5.35,-.923]
        source = ("NASA CR-2144 (1972), Tables III-2/III-3/III-9, PA column 1; "
                  "printed pages 49,50,56; https://ntrs.nasa.gov/citations/19730003312")
        notes = ("Body axes, Mach .257 at sea level; NOT the Mach .24 Napolitano "
                 "case plotted in Quaderno 16. Table III-9 supplies starred derivatives. "
                 "Pitch controls are increments about stabilator=-7.1 deg.")
    else:
        raise ValueError(f"No reference aircraft {name!r}")
    B[:,6] = B[:,0]
    B[0,3] = 2*qS*cd/mass
    x = np.zeros(12); x[0] = V*np.cos(theta); x[2] = V*np.sin(theta); x[10] = theta
    u = np.zeros(7); u[3] = .5
    bias = np.array([G*np.sin(theta),0,-G*np.cos(theta),0,0,0])
    ref = ReferenceCondition(V,0.,theta,x,u,J,B,E,bias,source,notes)
    # Legacy coefficient tables have no role in this separate model family.
    tables = {f.name:np.zeros(2) for f in fields(ModelData) if f.name.endswith("Table")}
    return ModelData(ACtype=name,MODEL="Derivative",mSim=mass,Ixx=ix,Iyy=iy,
                     Izz=iz,Ixz=ixz,cBar=c,b=b,S=S,SMsim=0.,
                     StaticThrust=2*qS*cd,epsilon=0.,indep=np.array([0.,1.]),
                     reference=ref,geometry={"local_only":True,"source":source,"notes":notes},**tables)


def reference_state(md):
    """Return an exactly balanced state for eom/lin_model/solve_ivp."""
    from .equations_of_motion import SimState
    r = md.reference
    return SimState(md,r.u.copy(),r.x.copy(),r.speed,np.array([0.,1.]),
                    np.zeros((2,7)),CONHIS=0)


def reference_config(name, **overrides):
    """Config at the documented condition, with no default control step.

    Sea-level free-response runs can hit the ground event immediately. Use
    reference_state/eom directly for the mathematical reference trajectory,
    as the companion notebook does; run(Config) retains its ground event.
    """
    from .flight import Config
    r = reference_model(name).reference
    options = dict(ACtype=name,ALTITUDE=r.altitude,Vunit="TASm",VELOCITY=r.speed,
                   alpha=np.rad2deg(r.theta),theta=np.rad2deg(r.theta),dT=.5,
                   dS=0.,delu=np.zeros(7),CONHIS=0,SIMUL=0,LINEAR=1,
                   jacobian_method="central")
    options.update(overrides)
    return Config(**options)


def reference_aero(x, u, alpha, V, md):
    """Translate the dimensional local load model into the common plant API."""
    from .aero import AeroOut
    from .atmosphere import atmos
    r = md.reference
    ng = r.bias+r.J@(x[DYN]-r.x[DYN])+r.B@(u-r.u)
    qS = .5*atmos(max(-x[5],0.)).airDens*V**2*md.S
    cx,cy,cz = md.mSim*ng[:3]/qS
    inertia = np.array([[md.Ixx,0,-md.Ixz],[0,md.Iyy,0],[-md.Ixz,0,md.Izz]])
    moments = inertia@ng[3:]
    return AeroOut(-cx*np.cos(alpha)-cz*np.sin(alpha),
                   cx*np.sin(alpha)-cz*np.cos(alpha),cy,
                   moments[0]/(qS*md.b),moments[1]/(qS*md.cBar),
                   moments[2]/(qS*md.b),0.)


def analytic_matrices(md):
    """Independent first-order assembly including gravity and transport.

    Full state order is flightv2's [u,v,w,x,y,z,p,q,r,phi,theta,psi].
    This assembly does not finite-difference the simulator.
    """
    r = md.reference; th = r.theta; u,w = r.x[[0,2]]
    A = np.zeros((12,12)); B = np.zeros((12,7))
    rhs = np.zeros((6,12)); rhs[:,DYN] = r.J
    rhs[0,7] -= w; rhs[1,6] += w; rhs[1,8] -= u; rhs[2,7] += u
    rhs[0,10] = -G*np.cos(th); rhs[1,9] = G*np.cos(th); rhs[2,10] = -G*np.sin(th)
    A[DYN,:] = np.linalg.solve(r.E,rhs); B[DYN,:] = np.linalg.solve(r.E,r.B)
    A[3,0] = np.cos(th); A[3,2] = np.sin(th)
    A[4,1] = 1.; A[4,9] = -w; A[4,11] = r.speed
    A[5,0] = -np.sin(th); A[5,2] = np.cos(th); A[5,10] = -r.speed
    A[9,6] = 1.; A[9,8] = np.tan(th); A[10,7] = 1.; A[11,8] = 1/np.cos(th)
    return A,B


def doublet_response(md, channel=0, amplitude_deg=.25, end=80., samples=801):
    """Compare nonlinear rigid-body and LTI perturbations for a 1 s doublet.

    +amplitude on [1,2), -amplitude on [2,3), zero otherwise. Integrate each
    constant-input interval separately to resolve both edges exactly. This is
    a mathematical sea-level reference experiment without a terrain event;
    atmospheric load derivatives stay frozen at the reference condition.
    """
    from scipy.integrate import solve_ivp
    from .equations_of_motion import eom
    if end <= 3 or channel not in (0,1,2,6):
        raise ValueError("end must exceed 3 s; select elevator, aileron, rudder or stabilator")
    st = reference_state(md); r = md.reference; A,B = analytic_matrices(md)
    nl = r.x.copy(); li = np.zeros(12); times=[]; nonlinear=[]; linear=[]
    for start,stop,sign in ((0.,1.,0.),(1.,2.,1.),(2.,3.,-1.),(3.,end,0.)):
        du = np.zeros(7); du[channel] = np.deg2rad(amplitude_deg)*sign
        st.u = r.u+du
        t = np.linspace(start,stop,max(3,int(samples*(stop-start)/end)+1))
        sol = solve_ivp(lambda t,x:eom(t,x,st),(start,stop),nl,t_eval=t,
                        rtol=2e-10,atol=1e-11,max_step=.2)
        sl = solve_ivp(lambda t,x:A@x+B@du,(start,stop),li,t_eval=t,
                       rtol=2e-10,atol=1e-11,max_step=.2)
        if not sol.success or not sl.success:
            raise RuntimeError("reference response integration failed")
        nl = sol.y[:,-1]; li = sl.y[:,-1]
        nominal = np.tile(r.x,(len(t),1)); nominal[:,3] += r.speed*t
        keep = slice(None) if start == 0 else slice(1,None)
        times.extend(t[keep]); nonlinear.extend((sol.y.T-nominal)[keep]); linear.extend(sl.y.T[keep])
    return np.array(times),np.array(nonlinear),np.array(linear)
