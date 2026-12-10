#!/usr/bin/env python3
"""Read course aircraft JSON with Python's standard library only.

python tools/inspect_aircraft.py aircraft/f16_jsbsim.json
python tools/inspect_aircraft.py aircraft/f16_jsbsim.json --html f16_report.html
This displays data; it does not simulate an aircraft or convert it to MATLAB.
"""
import argparse
import hashlib
import html
import json
from pathlib import Path

UNITS={'mSim':'kg','S':'m²','b':'m','cBar':'m','Ixx':'kg m²','Iyy':'kg m²','Izz':'kg m²',
       'Ixz':'kg m²; body tensor xz entry is -Ixz','StaticThrust':'N; see propulsion_model for power-proxy reference speed'}
PROPERTY_UNITS={'aero/alpha-rad':'rad','aero/alpha-deg':'deg','aero/beta-rad':'rad',
 'velocities/mach':'dimensionless','aero/Re':'dimensionless','fcs/elevator-pos-rad':'rad',
 'fcs/flap-pos-deg':'deg','fcs/flap-pos-norm':'dimensionless','aero/qbar-psf':'lbf/ft²',
 'metrics/Sw-sqft':'ft²','metrics/bw-ft':'ft','metrics/cbarw-ft':'ft','aero/h_b-mac-ft':'height/span ratio; dimensionless'}


def unit(name):
    return PROPERTY_UNITS.get(name,'rad/s' if 'rad_sec' in name else 'rad' if name.endswith('-rad') else 'source property units; see format guide')


def expression(e,tables):
    op=e.get('op')
    if op=='value':return str(e['value'])
    if op=='property':return e['name']
    if op in ('table','table3'):
        tables.append(e);inputs=e.get('inputs',[e.get('input')])
        return f'Table {len(tables)}('+', '.join(inputs)+')'
    args=[expression(a,tables) for a in e.get('args',[])]
    if op=='product':return '('+' * '.join(args)+')'
    if op=='sum':return '('+' + '.join(args)+')'
    if op=='pow' and len(args)==2:return f'({args[0]})^({args[1]})'
    if op=='abs' and len(args)==1:return f'abs({args[0]})'
    return 'UNSUPPORTED EXPRESSION: '+json.dumps(e)


def esc(value):return html.escape(str(value))
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def table_html(t):
    if t['op']=='table3':
        return '<p>Slice axis: '+esc(t['input'])+' ['+esc(unit(t['input']))+']</p>'+''.join(
            '<details><summary>Slice '+esc(v)+'</summary>'+table_html(s)+'</details>' for v,s in zip(t['breakpoints'],t['slices']))
    axes=t['inputs']
    if len(axes)==1:return table([axes[0]+' ['+unit(axes[0])+']','Value (source units)'],zip(t['row'],t['values']))
    return '<p>Rows: '+esc(axes[0])+' ['+esc(unit(axes[0]))+']; columns: '+esc(axes[1])+' ['+esc(unit(axes[1]))+']</p>'+table(['row / column',*t['column']],([r,*v] for r,v in zip(t['row'],t['values'])))


def render_report(data,filename,sha):
    body='<h1>'+esc(data.get('name','Aircraft JSON'))+'</h1><p>'+esc(filename)+' | SHA256 '+esc(sha)+'</p>'
    body+='<p><strong>Data display only.</strong> No simulator or JSBSim is needed. These are educational model inputs; names and file access do not establish aircraft accuracy.</p>'
    body+='<h2>Parameters</h2>'+table(['Field','Value','Unit / meaning'],[(k,v,UNITS.get(k,'see format guide')) for k,v in data.get('parameters',data.get('values',{})).items()])
    for name in ['configuration','limits','propulsion_model','inertia_tensor_kg_m2','aerorp_from_cg_body_m','source','sources','fixed_properties']:
        if name in data:body+='<details><summary>'+esc(name)+'</summary><pre>'+esc(json.dumps(data[name],indent=2,ensure_ascii=False))+'</pre></details>'
    flags={k:data[k] for k in ['aircraft_family','alpha_dot_coupling','quadratic_alpha_dot_coupling','current_lift_induced_drag','inactive_control_indices'] if k in data}
    if flags:body+='<details><summary>Model evaluation flags</summary><pre>'+esc(json.dumps(flags,indent=2))+'</pre></details>'
    body+='<h2>Aerodynamic expressions and tables</h2><p>Function names containing “coefficient” can still return dimensional loads. Evaluate expressions in source property units; sum each axis, then convert lbf to N and lbf ft to N m. See the format guide.</p>'
    for f in data.get('functions',[]):
        tables=[];text=expression(f['expression'],tables)
        body+='<details><summary>'+esc(f['name'])+' | '+esc(f.get('axis') or 'helper')+'</summary><p>'+esc(f.get('description',''))+'</p><pre>'+esc(text)+'</pre>'
        for i,t in enumerate(tables,1):body+='<h3>Table '+str(i)+'</h3>'+table_html(t)
        body+='</details>'
    body+='<details><summary>Complete original JSON</summary><pre>'+esc(json.dumps(data,indent=2,ensure_ascii=False))+'</pre></details>'
    style='body{font:16px/1.5 system-ui;margin:35px auto;max-width:1100px;padding:0 22px;color:#182633}h1,h2{color:#234f77}summary{cursor:pointer;font-weight:600;padding:10px 0}details{border-bottom:1px solid #ddd}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f8;padding:12px}.scroll{overflow:auto}table{border-collapse:collapse;margin:12px 0}th,td{padding:7px 12px;border:1px solid #ccd4db;text-align:left}th{background:#eaf0f5}'
    return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>'+esc(data.get('name','Aircraft data'))+'</title><style>'+style+'</style><main>'+body+'</main></html>'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('json_file',type=Path);p.add_argument('--html',type=Path)
    args=p.parse_args();raw=args.json_file.read_bytes();data=json.loads(raw)
    if data.get('format') in ('flightv2.project_pairings','flightv2.project_selection'):
        raise SystemExit('This is a pairing/selection file, not an aircraft model. Choose your assigned *_jsbsim.json from aircraft/.')
    sha=hashlib.sha256(raw).hexdigest()
    print('Aircraft:',data.get('name','not supplied'));print('File:',args.json_file.resolve());print('Format:',data.get('format'),'version',data.get('version'));print('SHA256:',sha)
    for k,v in data.get('parameters',data.get('values',{})).items():print(f'{k}: {v} [{UNITS.get(k,"see format guide")}]')
    print('Configuration:',json.dumps(data.get('configuration',{}),indent=2));print('Limits:',json.dumps(data.get('limits',{}),indent=2))
    print('Aerodynamic functions:',len(data.get('functions',[])))
    for f in data.get('functions',[]):
        tables=[];text=expression(f['expression'],tables)
        print(f'{f["name"]} [{f.get("axis") or "helper"}]: {text}')
    if args.html:
        args.html.write_text(render_report(data,args.json_file.name,sha),encoding='utf-8');print('Readable report:',args.html.resolve())

if __name__=='__main__':main()
