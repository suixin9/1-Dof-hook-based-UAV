"""Export/round-trip checks, true model-only 3MF, CAD previews and PDF.
Imported by build.py; no machine, material, temperature or G-code settings.
"""
import pathlib,json,math,zipfile,struct,collections,xml.etree.ElementTree as ET
import numpy as np
import cadquery as cq

NS='http://schemas.microsoft.com/3dmanufacturing/core/2015/02'
def mesh(shape):
    v,t=shape.tessellate(.015,.06)
    v=np.array([p.toTuple() for p in v]);t=np.array(t,dtype=int)
    # OCC duplicates face seams and sphere poles; weld and remove collapsed pole facets.
    v,inv=np.unique(np.round(v,5),axis=0,return_inverse=True);t=inv[t]
    keep=(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,2]!=t[:,0]);t=t[keep]
    return v,t

def write_stl(path,s):
    v,t=mesh(s);mesh_check(v,t)
    with path.open('wb') as f:
        f.write(b'Payload ring v1 | mm | cleaned CAD tessellation'.ljust(80,b' '));f.write(struct.pack('<I',len(t)))
        for tri in v[t]:
            n=np.cross(tri[1]-tri[0],tri[2]-tri[0]);n/=np.linalg.norm(n)
            f.write(struct.pack('<12fH',*n,*tri.flatten(),0))

def mesh_check(v,t):
    # Weld only for checking; CAD exporters duplicate boundary vertices per face.
    _,inv=np.unique(np.round(v,5),axis=0,return_inverse=True)
    f=inv[t]; edges=collections.defaultdict(list)
    for i,(a,b,c) in enumerate(f):
        assert len({int(a),int(b),int(c)})==3,'degenerate triangle'
        for x,y in [(a,b),(b,c),(c,a)]:edges[tuple(sorted((int(x),int(y))))].append((i,int(x),int(y)))
    assert all(len(es)==2 and es[0][1:]==es[1][1:][::-1] for es in edges.values()),'nonmanifold/open/inconsistent winding'
    adj=collections.defaultdict(list)
    for es in edges.values():
        a,b=es[0][0],es[1][0];adj[a].append(b);adj[b].append(a)
    seen={0};todo=[0]
    while todo:
        for j in adj[todo.pop()]:
            if j not in seen:seen.add(j);todo.append(j)
    assert len(seen)==len(t),'disconnected mesh'
    vol=float(np.einsum('ij,ij->i',v[t[:,0]],np.cross(v[t[:,1]],v[t[:,2]])).sum()/6)
    assert vol>0
    return dict(vertices=len(v),triangles=len(t),closed=True,consistent_winding=True,
                connected_components=1,signed_volume_mm3=vol,weld_check_resolution_mm=.00001)

def read_stl(p):
    raw=p.read_bytes();n=struct.unpack_from('<I',raw,80)[0]
    assert len(raw)==84+50*n
    a=np.frombuffer(raw, dtype=np.dtype([('normal','<f4',(3,)),('v','<f4',(3,3)),('attr','<u2')]),count=n,offset=84)
    v=a['v'].reshape(-1,3).astype(float);return v,np.arange(3*n).reshape(n,3)

def write_3mf(path,objects):
    ET.register_namespace('',NS)
    def tag(s):return '{'+NS+'}'+s
    root=ET.Element(tag('model'),{'unit':'millimeter','{http://www.w3.org/XML/1998/namespace}lang':'en-US'})
    resources=ET.SubElement(root,tag('resources'));build=ET.SubElement(root,tag('build'))
    for i,(name,v,t) in enumerate(objects,1):
        obj=ET.SubElement(resources,tag('object'),{'id':str(i),'type':'model','name':name})
        m=ET.SubElement(obj,tag('mesh'));vs=ET.SubElement(m,tag('vertices'));ts=ET.SubElement(m,tag('triangles'))
        for x,y,z in v:ET.SubElement(vs,tag('vertex'),dict(x=f'{x:.8f}',y=f'{y:.8f}',z=f'{z:.8f}'))
        for a,b,c in t:ET.SubElement(ts,tag('triangle'),dict(v1=str(a),v2=str(b),v3=str(c)))
        ET.SubElement(build,tag('item'),{'objectid':str(i)})
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml','<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr('_rels/.rels','<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr('3D/3dmodel.model',ET.tostring(root,encoding='utf-8',xml_declaration=True))

def check_3mf(path,count):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        root=ET.fromstring(z.read('3D/3dmodel.model'));assert root.attrib['unit']=='millimeter'
        ns={'m':NS};objs=root.findall('m:resources/m:object',ns);items=root.findall('m:build/m:item',ns)
        assert len(objs)==len(items)==count
        reports=[]
        for o in objs:
            v=np.array([[float(e.attrib[k]) for k in ['x','y','z']] for e in o.findall('m:mesh/m:vertices/m:vertex',ns)])
            t=np.array([[int(e.attrib[k]) for k in ['v1','v2','v3']] for e in o.findall('m:mesh/m:triangles/m:triangle',ns)])
            assert t.min()>=0 and t.max()<len(v)
            reports.append(dict(name=o.attrib['name'],bounds_mm=[v.min(0).tolist(),v.max(0).tolist()],mesh=mesh_check(v,t)))
        return dict(unit='millimeter',object_count=len(objs),build_items=len(items),objects=reports)

def bounds(s):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    b=Bnd_Box();BRepBndLib.AddOptimal_s(s.wrapped,b,False,False)
    a=np.array(b.Get());return dict(min=a[:3].tolist(),max=a[3:].tolist(),size=(a[3:]-a[:3]).tolist())

def previews(out,hook,block,p,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from render import render
    def view(name,shapes,elev,azim,section=False):
        render(out/(name+'.png'),shapes,name,elev,azim)
    view('front',[hook,block],0,-90);view('side',[hook,block],0,0);view('isometric',[hook,block],23,-60)
    cutter=cq.Workplane('XY').box(200,100,300,centered=(True,False,False)).translate((0,-100,-20)).val()
    view('assembly_section',[hook.cut(cutter),block.cut(cutter)],15,-70,True)
    dimension_front(out,hook,block,p,report)
    # A separate image demonstrates actual build placement and support gaps.
    view_print(out,report)

def dimension_front(out,hook,block,p,r):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    fig,ax=plt.subplots(figsize=(10,10))
    for s,col in [(hook,'#6099be'),(block,'#c6cdd1')]:
        v,t=mesh(s);ax.add_collection(PolyCollection(v[t][:,:,[0,2]],facecolors=col,edgecolors='none',rasterized=True))
    ax.plot([0,0],[0,133],'k-.',lw=.6);ax.plot([-51,51],[80,80],'k-.',lw=.6)
    def dim(a,b,label,offset=(0,0)):
        ax.annotate('',xy=a,xytext=b,arrowprops=dict(arrowstyle='<->',lw=.9))
        mid=(np.array(a)+b)/2+offset;ax.text(*mid,label,ha='center',va='center',fontsize=9,bbox=dict(fc='white',ec='none',pad=1))
    dim((-59,0),(-59,128),'128',(-2,0));dim((-48,137),(48,137),'96')
    dim((-30,-6),(30,-6),'60');dim((36,0),(36,12),'12',(2,0));dim((-13,12),(-13,32),'20',(-3,0))
    dim((-5,23),(5,23),'10',(0,3))
    for angle in [-75,-15]:
        a=math.radians(angle);ax.plot([0,43*math.cos(a)],[80,80+43*math.sin(a)],'k--',lw=.7)
    ax.annotate('60 deg opening sector\naxis -45 deg\n300 deg nominal arc',xy=(26,58),xytext=(47,75),fontsize=9,arrowprops=dict(arrowstyle='->'))
    ax.annotate(f"Measured rounded-tip gap\n{r['opening_gap_mm']:.2f} mm",xy=(28,51),xytext=(46,35),fontsize=9,arrowprops=dict(arrowstyle='->'))
    ax.text(-47,118,f"ID {p['ring_inner']:g}\nCircular section diameter 10\nSpherical end caps R5",fontsize=9)
    ax.text(-48,-14,'Base depth Y = 40. Ring center = (0, 0, 80).\nBolt axis Y, X=0, Z=8, diameter 3.4.',fontsize=10)
    ax.set(xlim=(-69,88),ylim=(-22,146),aspect='equal',title='Actual CAD front projection | dimension check | mm')
    ax.axis('off');fig.savefig(out/'dimension_front.png',dpi=180,bbox_inches='tight');plt.close(fig)

def view_print(out,r):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig,ax=plt.subplots(figsize=(10,7))
    for obj in r['3mf']['objects']:
        lo,hi=np.array(obj['bounds_mm']);size=hi-lo
        ax.add_patch(Rectangle(lo[:2],*size[:2],fill=False,lw=2))
        ax.text(lo[0]+2,lo[1]+size[1]/2,obj['name']+'\n'+' x '.join(f'{s:.1f}' for s in size)+' mm',fontsize=10)
    ax.set(xlim=(-5,175),ylim=(-5,135),xlabel='Build X mm',ylabel='Build Y mm',aspect='equal',title='3MF actual placement (machine envelope NOT verified)')
    ax.text(2,131,'A: support curved undersides and elevated plug. B: check horizontal hole bridging.',fontsize=9)
    ax.grid(alpha=.2);fig.savefig(out/'print_layout.png',dpi=160,bbox_inches='tight');plt.close(fig)

def pdf(out,p,r):
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    c=canvas.Canvas(str(out/'dimension_check.pdf'),pagesize=(842,595))
    for title,img,lines in [
        ('Dimension check - front and side','dimension_front.png',[
            f"All units mm. Base 60 x 40 x 12. Stem diameter {p['stem_diameter']:g}, nominal exposed length 20.",
            f"Ring OD {p['ring_outer']:g}, ID {p['ring_inner']:g}, center Z{p['ring_center_z']:g}; nominal body arc 300 deg.",
            f"Gap sector -75 to -15 deg; bisector -45 deg. Measured tip gap {r['opening_gap_mm']:.4f}.",
            f"Plug {p['plug_x']:g} x {p['plug_y']:g} R1, Z4..12. Socket {p['socket_x']:g} x {p['socket_y']:g} R1.15, depth 8.2.",
            'Hole diameter 3.4, axis Y at X0 Z8. Total clamp length 40; M3 x50 recommended.'
        ]),
        ('Assembly section / fit check','assembly_section.png',[
            'Section removes Y<0 to expose socket and coaxial bolt holes. Hardware not modeled.',
            f"Interference volume: {r['assembly_interference_mm3']:.9f} mm3. Plug bottom clearance 0.2.",
            'Socket clearance: 0.15 per straight side, nominal 0.15 radial at rounded corners.',
            'Dimension check document, not a toleranced production drawing. Print fit coupon first.'
        ]),
        ('Print placement and mass estimate','print_layout.png',[
            f"PLA solid parts {r['mass']['PLA_parts_g']:.2f} g; including 8 g hardware reserve {r['mass']['PLA_total_g']:.2f} g.",
            f"PETG solid parts {r['mass']['PETG_parts_g']:.2f} g; including 8 g hardware reserve {r['mass']['PETG_total_g']:.2f} g.",
            'Mass is a CAD-volume estimate; support, brim and process effects are not measured.',
            'No printer profile, material, temperature or G-code stored in 3MF. Check 3DP-201 bed size.',
            'Load capacity, fatigue life, actual fit and attachment success remain unverified.'
        ])]:
        c.setFont('Helvetica-Bold',17);c.drawString(30,565,title)
        c.drawImage(str(out/img),30,135,width=530,height=420,preserveAspectRatio=True,anchor='c')
        if img=='dimension_front.png':c.drawImage(str(out/'side.png'),560,155,width=265,height=380,preserveAspectRatio=True)
        c.setFont('Helvetica',10)
        for i,line in enumerate(lines):c.drawString(30,112-i*18,line)
        c.showPage()
    c.save()

def deliver(out,hook,block,ring,p):
    r={'parameters':p,'parts':{}}
    for name,s in [('hook_ring_stem',hook),('payload_block',block)]:
        re=cq.importers.importStep(str(out/(name+'.step'))).val()
        assert re.isValid() and len(re.Solids())==1
        assert abs(re.Volume()-s.Volume())/s.Volume()<1e-5
        v,t=read_stl(out/(name+'.stl'));check=mesh_check(v,t)
        assert abs(check['signed_volume_mm3']-s.Volume())/s.Volume()<.002
        r['parts'][name]=dict(valid_solid=True,solid_count=1,volume_mm3=s.Volume(),bounds_mm=bounds(s),
            step_roundtrip_volume_mm3=re.Volume(),stl=check)
    asm=cq.Assembly(name='payload_ring_v1');asm.add(hook,name='hook_ring_stem');asm.add(block,name='payload_block')
    asm.export(str(out/'assembly.step'))
    reread=cq.importers.importStep(str(out/'assembly.step')).val()
    assert reread.isValid() and len(reread.Solids())==2
    r['assembly_step_solids']=len(reread.Solids());r['assembly_bounds_mm']=bounds(reread)
    r['assembly_interference_mm3']=hook.intersect(block).Volume();assert abs(r['assembly_interference_mm3'])<1e-7
    a=p['start_deg'];b=a+p['arc_deg'];rc=(p['ring_outer']+p['ring_inner'])/4
    crops=[]
    for deg in [a,b]:
        rad=math.radians(deg);center=cq.Vector(rc*math.cos(rad),0,p['ring_center_z']+rc*math.sin(rad))
        # Full sphere, not OCC's default upper hemisphere.
        crops.append(ring.intersect(cq.Solid.makeSphere(7,center,angleDegrees1=-90,angleDegrees2=90)))
    r['opening_gap_mm']=crops[0].distance(crops[1]);assert r['opening_gap_mm']>20
    # Fit and insertion: straight plug fits socket; test swept insertion solid including rounded ends.
    from build import rounded_box
    plug=rounded_box(p['plug_x'],p['plug_y'],4,8,p['plug_r'])
    r['plug_min_distance_to_block_mm']=plug.distance(block)
    assert .149<r['plug_min_distance_to_block_mm']<.151
    swept=rounded_box(p['plug_x'],p['plug_y'],4,30,p['plug_r'])
    assert swept.intersect(block).Volume()<1e-7
    probe=cq.Solid.makeCylinder(p['bolt_diameter']/2,60,cq.Vector(0,-30,p['bolt_z']),cq.Vector(0,1,0))
    r['bolt_axis_check']=dict(axis=[0,1,0],point=[0,0,p['bolt_z']],diameter_mm=p['bolt_diameter'],
        hook_obstruction_mm3=hook.intersect(probe).Volume(),block_obstruction_mm3=block.intersect(probe).Volume())
    assert abs(r['bolt_axis_check']['hook_obstruction_mm3'])<1e-7 and abs(r['bolt_axis_check']['block_obstruction_mm3'])<1e-7
    r['minimum_nominal_ligaments_mm']=dict(plug_side_of_bolt=(p['plug_x']-p['bolt_diameter'])/2,
        plug_above_below_bolt=(p['plug_depth']-p['bolt_diameter'])/2,socket_floor=12-p['socket_depth'])
    seat=cq.Solid.makeCylinder(p['stem_diameter']/2,.1,cq.Vector(0,0,11.9)).intersect(block)
    r['stem_shoulder_seating_area_mm2']=seat.Volume()/.1
    total=sum(s.Volume() for s in [hook,block])/1000
    r['mass']=dict(total_parts_cm3=total,PLA_density_g_cm3=1.24,PETG_density_g_cm3=1.27,
        PLA_parts_g=total*1.24,PETG_parts_g=total*1.27,hardware_reserve_g=8.,
        PLA_total_g=total*1.24+8,PETG_total_g=total*1.27+8)
    # Bake rigid rotations/translations into independent print objects, all above Z=0.
    ph=hook.rotate((0,0,0),(1,0,0),90);bb=bounds(ph)
    ph=ph.translate(tuple(-np.array(bb['min'])));bh=bounds(ph)
    pb=block.translate((bh['size'][0]+10+30,20,0))
    objects=[('hook_ring_stem',*mesh(ph)),('payload_block',*mesh(pb))]
    r['geometric_overhang_screen']={}
    for name,v,t in objects:
        tri=v[t];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);mag=np.linalg.norm(cross,axis=1)
        nz=cross[:,2]/np.maximum(mag,1e-15);mask=(nz<-math.cos(math.pi/4))&(tri.mean(1)[:,2]>.05)
        r['geometric_overhang_screen'][name]=dict(downward_faces_steeper_than_45_deg=int(mask.sum()),
            candidate_surface_area_mm2=float(mag[mask].sum()/2),
            note='Conservative geometric screen, not sliced supports. Check bed contact, bridging and support accessibility.')
    write_3mf(out/'payload_parts.3mf',objects);r['3mf']=check_3mf(out/'payload_parts.3mf',2)
    for obj in objects:
        # Individual files start at their own local build origin.
        name,v,t=obj;v=v-v.min(0);write_3mf(out/(name+'.3mf'),[(name,v,t)]);check_3mf(out/(name+'.3mf'),1)
    lo0,hi0=np.array(r['3mf']['objects'][0]['bounds_mm']);lo1,hi1=np.array(r['3mf']['objects'][1]['bounds_mm'])
    assert hi0[0]<lo1[0] and min(lo0[2],lo1[2])>=-1e-6
    r['print_combined_size_mm']=(np.maximum(hi0,hi1)-np.minimum(lo0,lo1)).tolist()
    r['notes']=['Mass and hardware reserve are estimates, not sliced/measured weights.',
        'No structural load, fatigue, actual attachment or printer qualification performed.',
        'Support requirements are geometric assessment; no machine-specific slicing performed.']
    (out/'validation.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
    previews(out,hook,block,p,r);pdf(out,p,r)
    return r
