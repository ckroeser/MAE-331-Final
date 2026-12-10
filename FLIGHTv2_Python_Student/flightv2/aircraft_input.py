"""Guided, aircraft-independent entry of a student's six-DOF model.

All dimensional quantities use SI; aerodynamic derivatives are per radian,
with rates differentiated against p*b/(2V), q*c/(2V), r*b/(2V).
The resulting tables are constant below the user-declared maximum Mach:
this is a low-speed teaching model, not an inferred transonic database.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
import json
import numpy as np

from .models import ModelData
from .handbook import lifting_surface_slope, oswald_factor, downwash_gradient


@dataclass(frozen=True)
class InputField:
    name: str
    section: str
    label: str
    unit: str
    help: str
    default: float | None = None
    positive: bool = False


FIELDS = (
    InputField("mass","geometry","Aircraft mass at the modeled loading","kg","Use the flight-condition mass, not maximum takeoff mass.",positive=True),
    InputField("S","geometry","Wing reference area","m²","Use this same area for every coefficient.",positive=True),
    InputField("b","geometry","Wing span","m","Aspect ratio is calculated as b²/S.",positive=True),
    InputField("cBar","geometry","Mean aerodynamic chord","m","This is not generally the root chord.",positive=True),
    InputField("Ixx","inertia","Roll moment of inertia about the c.g.","kg m²","Enter about body axes at this loading.",positive=True),
    InputField("Iyy","inertia","Pitch moment of inertia about the c.g.","kg m²","A radius-of-gyration estimate is I=m k²; record it as an estimate.",positive=True),
    InputField("Izz","inertia","Yaw moment of inertia about the c.g.","kg m²","The principal moments must obey the triangle inequalities.",positive=True),
    InputField("Ixz","inertia","Roll-yaw product of inertia","kg m²","Tensor off-diagonals are -Ixz in this convention.",0.0),
    InputField("thrust","propulsion","Maximum installed sea-level jet thrust","N","Sum all engines. This interface uses the package jet lapse model; no propeller model.",positive=True),
    InputField("max_mach","propulsion","Upper Mach limit for these data","-","Declare the valid range; do not extend low-speed derivatives into transonic flow.",0.6,True),
    InputField("CL0","longitudinal","Lift coefficient at zero angle of attack","-","All coefficients use the wing reference area."),
    InputField("CLalpha","longitudinal","Lift-curve slope","1/rad","Positive alpha normally increases lift."),
    InputField("CD0","longitudinal","Zero-lift drag coefficient","-","Use clean parasite drag for the modeled configuration.",positive=True),
    InputField("e","longitudinal","Oswald efficiency factor","-","The induced factor is calculated as 1/(pi e AR).",positive=True),
    InputField("Cm0","longitudinal","Zero-alpha pitching moment about the c.g.","-","The entered moment tables already include c.g. effects."),
    InputField("Cmalpha","longitudinal","Pitching-moment slope about the c.g.","1/rad","Negative for a statically stable conventional aircraft."),
    InputField("CLq","longitudinal","Lift derivative with respect to qhat","-","qhat=q*c/(2V), not q in rad/s.",0.0),
    InputField("Cmq","longitudinal","Pitch damping with respect to qhat","-","Normally negative."),
    InputField("CLde","controls","Lift derivative with elevator deflection","1/rad","Positive elevator means trailing-edge down."),
    InputField("Cmde","controls","Pitch-moment derivative with elevator deflection","1/rad","Normally negative: trailing-edge down pitches the nose down."),
    InputField("CYbeta","lateral","Sideforce derivative with sideslip","1/rad","Normally negative."),
    InputField("Clbeta","lateral","Rolling-moment derivative with sideslip","1/rad","Dihedral effect is normally negative."),
    InputField("Cnbeta","lateral","Yawing-moment derivative with sideslip","1/rad","Weathercock stability is normally positive."),
    InputField("Clp","lateral","Roll damping with respect to phat","-","phat=p*b/(2V); normally negative."),
    InputField("Cnr","lateral","Yaw damping with respect to rhat","-","rhat=r*b/(2V); normally negative."),
    InputField("CYp","lateral","Sideforce derivative with respect to phat","-","Optional first approximation.",0.0),
    InputField("CYr","lateral","Sideforce derivative with respect to rhat","-","Optional first approximation.",0.0),
    InputField("Clr","lateral","Roll derivative with respect to rhat","-","Optional first approximation.",0.0),
    InputField("Cnp","lateral","Yaw derivative with respect to phat","-","Optional first approximation.",0.0),
    InputField("Clda","controls","Roll derivative with aileron deflection","1/rad","Positive aileron is left trailing-edge down; normally positive."),
    InputField("Cnda","controls","Yaw derivative with aileron deflection","1/rad","Often a small adverse-yaw term.",0.0),
    InputField("CYdr","controls","Sideforce derivative with rudder deflection","1/rad","Positive rudder is trailing-edge left; normally positive."),
    InputField("Cldr","controls","Roll derivative with rudder deflection","1/rad","Small coupling term.",0.0),
    InputField("Cndr","controls","Yaw derivative with rudder deflection","1/rad","Normally negative in this rudder convention."),
    InputField("CLdf","controls","Lift derivative with flap deflection","1/rad","Zero if this configuration has no flap model.",0.0),
    InputField("CDdf","controls","Drag derivative with flap deflection","1/rad","Zero if not modeled.",0.0),
    InputField("Cmdf","controls","Pitch derivative with flap deflection","1/rad","Zero if not modeled.",0.0),
)
FIELD_BY_NAME = {f.name:f for f in FIELDS}
SECTIONS = ("geometry","inertia","propulsion","longitudinal","lateral","controls")
TABLE_MAP = {
    "CLTable":"CL0", "CLAlphaTable":"CLalpha", "CLqHatTable":"CLq",
    "CDTable":"CD0", "CmTable":"Cm0", "CmAlphaTable":"Cmalpha", "CmqHatTable":"Cmq",
    "CLdETable":"CLde", "CLdSTable":"CLde", "CmdETable":"Cmde", "CmdSTable":"Cmde",
    "CLdFTable":"CLdf", "CDdFTable":"CDdf", "CmdFTable":"Cmdf",
    "CYBetaTable":"CYbeta", "ClBetaTable":"Clbeta", "CnBetaTable":"Cnbeta",
    "CYpHatTable":"CYp", "CYrHatTable":"CYr", "ClpHatTable":"Clp", "ClrHatTable":"Clr",
    "CnpHatTable":"Cnp", "CnrHatTable":"Cnr", "CldATable":"Clda", "CndATable":"Cnda",
    "CYdRTable":"CYdr", "CldRTable":"Cldr", "CndRTable":"Cndr",
}


class AircraftDraft:
    """Incrementally build and save an aircraft, without editing the registry.

    Start empty; fill sections with update(). describe() always reports what
    remains. Optional zeros are explicit assumptions retained in the JSON.
    """
    def __init__(self, name="MyAircraft", values=None, sources=None):
        self.name=str(name).strip()
        if not self.name:
            raise ValueError("Aircraft name cannot be empty")
        self.values={f.name:f.default for f in FIELDS if f.default is not None}
        self.sources={k:"optional default; review for this aircraft" for k in self.values}
        if values:
            self.update(values,source="entered data")
        if sources:
            self.sources.update(sources)

    def update(self, values=None, *, source="student entry", **entries):
        data=dict(values or {});data.update(entries)
        unknown=set(data)-set(FIELD_BY_NAME)
        if unknown:
            raise ValueError(f"Unknown aircraft fields: {sorted(unknown)}")
        changes={}
        for name,value in data.items():
            if value is None:
                continue
            field=FIELD_BY_NAME[name]
            try:
                scalar=np.asarray(value,dtype=float)
                if scalar.ndim!=0 or not np.isfinite(scalar): raise ValueError
                number=float(scalar)
            except (TypeError,ValueError):
                raise ValueError(f"{name}: enter one finite number in {field.unit}") from None
            if field.positive and number<=0:
                raise ValueError(f"{name}: must be positive")
            if name=="max_mach" and number>=1:
                raise ValueError("This constant-derivative input model is subsonic; max_mach must be < 1")
            changes[name]=number
        self.values.update(changes)
        self.sources.update({k:str(source) for k in changes})
        return self

    def missing(self, section=None):
        return [f.name for f in FIELDS if (section is None or f.section==section) and f.name not in self.values]

    @property
    def ready(self):
        return not self.missing()

    def section_errors(self, section):
        """Cross-field checks once enough values in a section are available."""
        v=self.values
        if section=="inertia" and not self.missing("inertia"):
            tensor=np.array([[v['Ixx'],0,-v['Ixz']],[0,v['Iyy'],0],[-v['Ixz'],0,v['Izz']]])
            principal=np.linalg.eigvalsh(tensor)
            if principal[0]<=0:
                return ["Inertia tensor must be positive definite; check Ixz and the moment units."]
            if principal[0]+principal[1]<principal[2]*(1-1e-9):
                return ["Principal moments violate the triangle inequality; no rigid body has these inertias."]
        return []

    def describe(self):
        lines=[f"Aircraft: {self.name}"]
        for section in SECTIONS:
            missing=self.missing(section)
            lines.append(f"  {section}: "+("complete" if not missing else "enter "+", ".join(missing)))
        for section in SECTIONS:
            lines.extend("  Check: "+message for message in self.section_errors(section))
        if {"S","b"} <= self.values.keys():
            lines.append(f"  Calculated aspect ratio: {self.values['b']**2/self.values['S']:.3f}")
        if {"e","S","b"} <= self.values.keys():
            lines.append(f"  Calculated K: {self.values['S']/(np.pi*self.values['e']*self.values['b']**2):.5f}")
        return "\n".join(lines)

    def estimate_from_geometry(self, *, horizontal_area, horizontal_arm, horizontal_ar,
                               vertical_area, vertical_arm, vertical_ar, fin_height,
                               static_margin, dihedral_deg, CD0, CL0=0.0, Cm0=0.0,
                               elevator_effectiveness=.5, rudder_effectiveness=.5,
                               aileron_effectiveness=.5, taper=.5):
        """Optional, transparent first estimates for conventional unswept aircraft.

        This is a teaching estimate of derivative signs and magnitudes, not a
        flight-test database. Geometry and inertia still have to be entered.
        All arms are positive distances aft/up from the c.g. The c.g. static
        margin is a declared assumption, never chosen to force stable roots.
        """
        if self.missing("geometry"):
            raise ValueError("Enter mass, S, b and cBar before estimating derivatives")
        positive=(horizontal_area,horizontal_arm,horizontal_ar,vertical_area,vertical_arm,vertical_ar)
        if not np.isfinite(positive).all() or min(positive)<=0:
            raise ValueError("Tail areas, arms and aspect ratios must be positive")
        if not np.isfinite([fin_height,static_margin,dihedral_deg,CD0,CL0,Cm0,taper,
                            elevator_effectiveness,rudder_effectiveness,aileron_effectiveness]).all():
            raise ValueError("All geometry estimates must be finite")
        if CD0<=0 or not 0<taper<=1 or any(not 0<v<=1 for v in (elevator_effectiveness,rudder_effectiveness,aileron_effectiveness)):
            raise ValueError("CD0 must be positive; taper and control effectiveness must lie in (0,1]")
        v=self.values; ar=v['b']**2/v['S']; aw=lifting_surface_slope(ar)
        e=oswald_factor(ar)
        if e<=0: raise ValueError("Aspect ratio is outside the Oswald correlation's usable range")
        ah0=lifting_surface_slope(horizontal_ar)*horizontal_area/v['S']
        ah=ah0*(1-downwash_gradient(aw,ar,e));av=lifting_surface_slope(vertical_ar)*vertical_area/v['S']
        ca=aw+ah; cle=elevator_effectiveness*ah0; cyr=rudder_effectiveness*av
        eta=horizontal_arm/v['cBar']; latarm=vertical_arm/v['b']; height=fin_height/v['b']
        self.update(dict(CL0=CL0,CLalpha=ca,CD0=CD0,e=e,Cm0=Cm0,Cmalpha=-static_margin*ca,
            CLq=2*ah*eta,Cmq=-2*ah*eta**2,CLde=cle,Cmde=-cle*eta,
            CYbeta=-av,Cnbeta=av*latarm,Clbeta=-aw*np.deg2rad(dihedral_deg)*(1+2*taper)/(6*(1+taper))-av*height,
            Clp=-aw*(1+3*taper)/(12*(1+taper)),Cnr=-2*av*latarm**2,
            Clda=aileron_effectiveness*aw/6,CYdr=cyr,Cndr=-cyr*latarm,Cldr=cyr*height),
            source="handbook estimate: unswept wing and tail; no fuselage/interference correction")
        self.geometry_assumptions=dict(horizontal_area=horizontal_area,horizontal_arm=horizontal_arm,
            horizontal_ar=horizontal_ar,vertical_area=vertical_area,vertical_arm=vertical_arm,
            vertical_ar=vertical_ar,fin_height=fin_height,static_margin=static_margin,
            dihedral_deg=dihedral_deg,CD0=CD0,CL0=CL0,Cm0=Cm0,
            elevator_effectiveness=elevator_effectiveness,rudder_effectiveness=rudder_effectiveness,
            aileron_effectiveness=aileron_effectiveness,taper=taper)
        return self

    def build(self):
        if not self.ready:
            raise ValueError("Aircraft incomplete; enter: "+", ".join(self.missing()))
        errors=[message for section in SECTIONS for message in self.section_errors(section)]
        if errors:
            raise ValueError("\n".join(errors))
        v=self.values
        tables={f.name:np.zeros(2) for f in fields(ModelData) if f.name.endswith('Table')}
        tables.update({name:np.full(2,v[key]) for name,key in TABLE_MAP.items()})
        md=ModelData(ACtype=self.name,MODEL="Mach",mSim=v['mass'],S=v['S'],b=v['b'],cBar=v['cBar'],
             Ixx=v['Ixx'],Iyy=v['Iyy'],Izz=v['Izz'],Ixz=v['Ixz'],StaticThrust=v['thrust'],
             SMsim=-v['Cmalpha']/v['CLalpha'] if v['CLalpha'] else 0,
             epsilon=1/(np.pi*v['e']*(v['b']**2/v['S'])),indep=np.array([0,v['max_mach']]),
             moment_reference="cg",trim_label="equivalent elevator",geometry={"sources":dict(self.sources),
             "input_model":"constant subsonic derivatives; elevator trim; jet thrust lapse",
             "assumptions":getattr(self,'geometry_assumptions',{})},**tables)
        from .validate import validate_model
        report=validate_model(md,check_behaviour=False,verbose=False)
        if not report:
            raise ValueError(str(report))
        return md

    def save(self,path):
        """Save partial or complete work; allow_nan=False prevents invalid JSON."""
        payload={"format":"flightv2.aircraft","version":1,"name":self.name,
                 "units":"SI; aerodynamic derivatives per radian and nondimensional rates",
                 "values":self.values,"sources":self.sources,
                 "geometry_assumptions":getattr(self,'geometry_assumptions',{})}
        Path(path).write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
        return Path(path)

    @classmethod
    def load(cls,path):
        payload=json.loads(Path(path).read_text())
        if payload.get('format')!='flightv2.aircraft' or payload.get('version')!=1:
            raise ValueError("Expected flightv2.aircraft JSON format, version 1")
        draft=cls(payload['name'],payload['values'],payload.get('sources'))
        draft.geometry_assumptions=payload.get('geometry_assumptions',{})
        return draft


def load_aircraft(path):
    """Load and validate a complete user aircraft; no registry entry is needed."""
    payload=json.loads(Path(path).read_text())
    if payload.get("format")=="flightv2.jsbsim_aero":
        from .jsbsim_data import load_imported_aircraft
        return load_imported_aircraft(path)
    return AircraftDraft.load(path).build()


def aircraft_wizard(path=None, *, input_fn=input, output=print):
    """Console/notebook questionnaire; save a draft after each completed section.

    Required data have no invented defaults. Enter ? for help, or q to save
    partial work and return. Existing JSON drafts can be resumed.
    """
    if path is not None and Path(path).exists():
        draft=AircraftDraft.load(path)
        output(f"Resuming {draft.name} from {path}")
    else:
        name=input_fn("Aircraft name: ").strip()
        draft=AircraftDraft(name)
    output("SI units; derivatives per radian. Positive elevator is trailing-edge down.\n"
           "Inputs describe one loading/configuration. Enter ? for help; q saves and exits.\n"
           "Use notebook 05 for optional estimates from tail geometry.")
    for section in SECTIONS:
        output(f"\n{section.upper()}")
        while True:
            for f in (field for field in FIELDS if field.section==section):
                while True:
                    current=draft.values.get(f.name)
                    suffix=f" [{current:g}]" if current is not None else " [required]"
                    raw=input_fn(f"{f.label} ({f.name}, {f.unit}){suffix}: ").strip()
                    if raw.lower()=='q':
                        if path is not None: draft.save(path)
                        return draft
                    if raw=='?':
                        output(f.help);continue
                    if not raw and current is not None:
                        break
                    try:
                        draft.update({f.name:float(raw)},source="wizard entry")
                    except (ValueError,TypeError) as exc:
                        output(str(exc));continue
                    break
            errors=draft.section_errors(section)
            if errors:
                output("\n".join(errors)+" Re-enter this section.")
                continue
            if path is not None: draft.save(path)
            output(draft.describe())
            break
    from .validate import validate_model
    try:
        model=draft.build()
        # Model-specific flight condition must be chosen by the student.
        output(validate_model(model,check_behaviour=False,verbose=False))
    except ValueError as exc:
        output(f"Draft saved; correct these values before flying:\n{exc}")
    return draft
