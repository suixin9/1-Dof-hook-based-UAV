"""Parametric payload model. Run: python build.py --out /path/to/NEW-directory.
Requires Python 3.11+, cadquery 2.7, numpy, matplotlib, reportlab.
All coordinates in mm. Refuses to overwrite an existing output directory.
"""
import argparse, math, json, pathlib, zipfile, struct, collections
import xml.etree.ElementTree as ET
import cadquery as cq
import numpy as np

P = dict(base_x=60.,base_y=40.,base_z=12.,ring_outer=96.,ring_inner=76.,
         ring_y=10.,ring_center_z=80.,start_deg=-15.,arc_deg=300.,
         ring_section_diameter=10.,stem_diameter=10.,stem_exposed=20.,
         plug_x=8.,plug_y=6.,plug_r=1.,plug_depth=8.,
         socket_x=8.3,socket_y=6.3,socket_r=1.15,socket_depth=8.2,
         bolt_diameter=3.4,bolt_z=8.,root_radius=2.)

def polar(r,a):
    a=math.radians(a); return (r*math.cos(a),r*math.sin(a))

def rounded_box(x,y,z0,h,r):
    return cq.Workplane('XY').box(x,y,h,centered=(True,True,False)).edges('|Z').fillet(r).translate((0,0,z0)).val()

def build():
    a=P['start_deg']; b=a+P['arc_deg']
    rc=(P['ring_outer']+P['ring_inner'])/4; cap=P['ring_section_diameter']/2
    assert abs(P['ring_outer']-P['ring_inner']-4*cap)<1e-9
    w=(cq.Workplane('XZ').moveTo(rc,0).circle(cap)
       .revolve(P['arc_deg'],(0,0),(0,1)).val().rotate((0,0,0),(0,0,1),a))
    for deg in [a,b]:
        x,y=polar(rc,deg)
        w=w.fuse(cq.Solid.makeSphere(cap,cq.Vector(x,y,0),angleDegrees1=-90,angleDegrees2=90))
    ring=w.clean().rotate((0,0,0),(1,0,0),90).translate((0,0,P['ring_center_z']))
    # Shaft blends into the lower ring centerline, nominal outer tangent at Z32.
    basez=P['base_z'];rootz=basez+P['stem_exposed']
    stem=cq.Solid.makeCylinder(P['stem_diameter']/2,rootz-basez,cq.Vector(0,0,basez))
    stem=stem.fuse(cq.Solid.makeSphere(P['stem_diameter']/2,cq.Vector(0,0,rootz),angleDegrees1=-90,angleDegrees2=90)).clean()
    raw=ring.fuse(stem).clean()
    root_edges=[e for e in raw.Edges() if e.BoundingBox().zmin>31.9 and
                (e.geomType()=='BSPLINE' or (e.geomType()=='LINE' and 33<e.Center().z<35))]
    hook=raw.fillet(P['root_radius'],root_edges).clean()
    assert hook.isValid() and abs(hook.Volume()-raw.Volume())<100,'root fillet changed bulk volume'
    plug=rounded_box(P['plug_x'],P['plug_y'],basez-P['plug_depth'],P['plug_depth'],P['plug_r'])
    hook=hook.fuse(plug).clean()
    assert hook.Volume()>ring.Volume(),'plug union lost ring'
    block=cq.Workplane('XY').box(P['base_x'],P['base_y'],P['base_z'],centered=(True,True,False)).val()
    socket=rounded_box(P['socket_x'],P['socket_y'],basez-P['socket_depth'],P['socket_depth']+1,P['socket_r'])
    hole=cq.Solid.makeCylinder(P['bolt_diameter']/2,60,cq.Vector(0,-30,P['bolt_z']),cq.Vector(0,1,0))
    return hook.cut(hole).clean(),block.cut(socket).cut(hole).clean(),ring,root_edges

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);args=ap.parse_args()
    out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=False)
    hook,block,ring,edges=build()
    for name,s in [('hook_ring_stem',hook),('payload_block',block)]:
        assert s.isValid() and len(s.Solids())==1,name
        cq.exporters.export(s,str(out/(name+'.step')))
        from deliver import write_stl
        write_stl(out/(name+'.stl'),s)
        print(name,'volume',s.Volume(),'bounds',s.BoundingBox(),'valid',s.isValid())
    print('root edges',len(edges),'interference',hook.intersect(block).Volume())
    from deliver import deliver
    report=deliver(out,hook,block,ring,P)
    from package_files import package
    package(out,P,report)
    print(json.dumps(report['mass'],indent=2))
