"""One explicit, saved aircraft selection shared by the project notebooks."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

SELECTION = 'project_selection.json'


def project_root(start=None):
    """Find data relative to the student's folder before the installed package."""
    path=Path.cwd() if start is None else Path(start).expanduser().resolve()
    if path.is_file():path=path.parent
    candidates=[path,*path.parents]
    if start is None:candidates.append(Path(__file__).resolve().parents[1])
    for root in candidates:
        if (root/'aircraft/project_pairings.json').is_file():return root
    raise FileNotFoundError('Cannot find aircraft/project_pairings.json. Extract the whole student ZIP, then open notebooks from inside that folder.')


def _sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def _inputs(root,pair):
    manifest_path=root/'aircraft/project_pairings.json'
    manifest=json.loads(manifest_path.read_text())
    if isinstance(pair,bool) or not isinstance(pair,int) or not 1<=pair<=len(manifest['pairings']):
        raise ValueError(f'PAIR must be an integer from 1 to {len(manifest["pairings"])}.')
    names=tuple(manifest['pairings'][pair-1]['members']);paths={}
    for name in names:
        path=(root/manifest['inputs'][name]).resolve()
        if not path.is_relative_to(root.resolve()):raise ValueError('Aircraft input must be inside the extracted project folder.')
        if not path.is_file():raise FileNotFoundError(f'Missing aircraft JSON: {path}. Extract the complete ZIP.')
        paths[name]=path
    return manifest,names,paths


@dataclass
class ProjectSelection:
    root: Path
    pair: int
    names: tuple
    models: dict
    paths: dict
    conditions: dict
    hashes: dict

    def describe(self):
        import flightv2
        print(f'PAIR {self.pair}: '+ ' / '.join(self.names))
        print(f'Data folder: {self.root}')
        print(f'FLIGHTv2 module: {Path(flightv2.__file__).resolve()}')
        for name in self.names:
            md=self.models[name]
            print(f'  {name} -> {md.ACtype} | {self.paths[name].relative_to(self.root)}')
            print(f'    mass {md.mSim:.2f} kg; S {md.S:.4f} m²; SHA256 {self.hashes[name][:12]}')
            for i,(h,v) in enumerate(self.conditions[name],1):print(f'    Condition {i}: {h:g} m, {v:g} m/s TAS')

    def config(self,name,condition=1,**options):
        from .jsbsim_data import level_flight_config
        if name not in self.names:raise ValueError(f'{name!r} is not in your saved pair {self.names}.')
        if isinstance(condition,bool) or not isinstance(condition,int) or not 1<=condition<=len(self.conditions[name]):
            raise ValueError('CONDITION must be 1 or 2.')
        protected={'ACtype','ALTITUDE','ALTunit','VELOCITY','Vunit','TRIM','alpha','theta','beta','phi','p','q','r','dA','dR','dS','dT','hdot'}
        if protected.intersection(options):
            raise ValueError('Project.config uses the assigned operating point. Select condition 1/2, or use level_flight_config explicitly for another operating point; use delx/delu for disturbances.')
        h,v=self.conditions[name][condition-1]
        return level_flight_config(self.models[name],h,v,**options)

    def run(self,name,condition=1,*,verbose=False,**options):
        from .flight import run
        return run(self.config(name,condition,**options),model=self.models[name],verbose=verbose)


def _ensure_installation(root):
    installed=Path(__file__).resolve().parents[1]
    if installed!=root.resolve():
        raise RuntimeError(f'Kernel is using FLIGHTv2 from {installed}, but the notebook data are in {root}. '
            'In the intended environment run python -m pip install -e ".[notebooks]" from the extracted folder, '
            'select that kernel and restart it. Do not mix two extracted copies.')


def select_project(pair,root=None):
    """Save PAIR once; no source aircraft data are changed."""
    root=project_root(root)
    _ensure_installation(root)
    manifest,names,paths=_inputs(root,pair)
    payload={'format':'flightv2.project_selection','version':1,'pair':pair,
        'members':list(names),'manifest_sha256':_sha(root/'aircraft/project_pairings.json'),
        'aircraft_sha256':{name:_sha(path) for name,path in paths.items()}}
    (root/SELECTION).write_text(json.dumps(payload,indent=2)+'\n')
    return load_project(root)


def load_project(root=None):
    """Load the selected JSONs; never fall back to a built-in aircraft/pair."""
    from .aircraft_input import load_aircraft
    root=project_root(root)
    _ensure_installation(root)
    path=root/SELECTION
    if not path.is_file():
        raise FileNotFoundError('No saved project selection. Open notebooks/00_project_start_here.ipynb, set PAIR, and run the selection cell first. No default aircraft has been chosen.')
    data=json.loads(path.read_text())
    if data.get('format')!='flightv2.project_selection' or data.get('version')!=1:raise ValueError('Unrecognized project selection; rerun notebook 00.')
    manifest,names,paths=_inputs(root,data.get('pair'))
    hashes={name:_sha(p) for name,p in paths.items()}
    if list(names)!=data.get('members') or data.get('manifest_sha256')!=_sha(root/'aircraft/project_pairings.json') or hashes!=data.get('aircraft_sha256'):
        raise ValueError('Your pairing manifest or aircraft data changed after selection. Review the intended files and rerun notebook 00 to confirm them, then restart/rerun the analysis notebook.')
    models={name:load_aircraft(p) for name,p in paths.items()}
    return ProjectSelection(root,data['pair'],names,models,paths,
        {name:manifest['conditions'][name] for name in names},hashes)
