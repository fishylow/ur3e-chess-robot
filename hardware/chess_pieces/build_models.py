"""Generate the printable chess piece prisms. Requires CadQuery, NumPy and Matplotlib.

Each piece is a 25 x 25 x 55 mm prism with a centred 20 x 20 x 2 mm open recess on top for a paper insert.
Writes next to this script (overwriting): single_piece.step/.stl, white/black_16_pieces.stl/.3mf (4 x 4 print
layouts), chess_pieces_preview.png and validation.json.
"""
from pathlib import Path
import json, struct, zipfile
import xml.etree.ElementTree as ET
from collections import Counter
import numpy as np
import cadquery as cq

OUT = Path(__file__).resolve().parent
# Millimetres: piece edge, piece height, recess edge, recess depth, gap between pieces in a layout.
SIZE, HEIGHT, POCKET, DEPTH, GAP = 25.0, 55.0, 20.0, 2.0, 5.0
FLOOR = HEIGHT - DEPTH
PITCH = SIZE + GAP
token = cq.Workplane('XY').box(SIZE, SIZE, HEIGHT, centered=(False, False, False))
cutter = cq.Workplane('XY').box(POCKET, POCKET, DEPTH + 1, centered=(False, False, False)).translate(((SIZE-POCKET)/2, (SIZE-POCKET)/2, FLOOR))
solid = token.cut(cutter).val()
assert solid.isValid() and len(solid.Solids()) == 1
assert abs(solid.Volume() - (SIZE*SIZE*HEIGHT-POCKET*POCKET*DEPTH)) < 1e-6
cq.exporters.export(solid, str(OUT/'single_piece.step'))
vv, ff = solid.tessellate(0.01)
verts, lookup, remap = [], {}, []
for p in vv:
    key = tuple(round(v, 8) for v in p.toTuple())
    if key not in lookup:
        lookup[key] = len(verts)
        verts.append(key)
    remap.append(lookup[key])
v = np.array(verts)
f = np.array([[remap[i] for i in face] for face in ff], dtype=int)

def check_mesh(v, f):
    """Assert a closed, consistently oriented mesh without degenerate triangles; return its volume."""
    edges = Counter(tuple(sorted((int(a),int(b)))) for t in f for a,b in zip(t, np.roll(t,-1)))
    assert all(n == 2 for n in edges.values()), 'Non-manifold mesh'
    oriented = Counter((int(a),int(b)) for t in f for a,b in zip(t,np.roll(t,-1)))
    assert all(oriented[(b,a)] == n for (a,b),n in oriented.items())
    t = v[f]
    assert np.all(np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)>1e-9)
    volume = np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()/6
    assert volume > 0
    return float(volume)

def write_stl(path, vertices, faces):
    with path.open('wb') as stream:
        stream.write(b'Chess marker trays | dimensions in millimetres'.ljust(80,b' '))
        stream.write(struct.pack('<I',len(faces)))
        for tri in vertices[faces]:
            n = np.cross(tri[1]-tri[0],tri[2]-tri[0]); n /= np.linalg.norm(n)
            stream.write(struct.pack('<12fH', *n, *tri.flatten(), 0))

volume = check_mesh(v,f)
assert abs(volume-solid.Volume()) < 1e-6
write_stl(OUT/'single_piece.stl',v,f)
# 4 x 4 print layout: 16 copies of the same mesh, PITCH apart.
offsets =[(x*PITCH,y*PITCH,0) for y in range(4) for x in range(4)]
pv = np.concatenate([v+o for o in offsets])
pf = np.concatenate([f+i*len(v) for i in range(16)])
assert np.allclose(pv.max(axis=0)-pv.min(axis=0),[115,115,HEIGHT])
assert abs(check_mesh(pv,pf)-16*volume)<1e-6

NS = 'http://schemas.microsoft.com/3dmanufacturing/core/2015/02'
ET.register_namespace('',NS)
def tag(s): return '{'+NS+'}'+s
def write_3mf(color):
    root = ET.Element(tag('model'), {'unit':'millimeter','{http://www.w3.org/XML/1998/namespace}lang':'en-US'})
    ET.SubElement(root,tag('metadata'),{'name':'Title'}).text=f'{color.title()} chess pieces - 16 identical trays'
    resources=ET.SubElement(root,tag('resources'))
    mat=ET.SubElement(resources,tag('basematerials'),{'id':'1'})
    ET.SubElement(mat,tag('base'),{'name':color.title(), 'displaycolor':'#F2F2F2FF' if color=='white' else '#252525FF'})
    build=ET.SubElement(root,tag('build'))
    for i,offset in enumerate(offsets):
        oid=str(i+2)
        ob=ET.SubElement(resources,tag('object'),{'id':oid,'type':'model','name':f'{color}_piece_{i+1:02d}','pid':'1','pindex':'0'})
        mesh=ET.SubElement(ob,tag('mesh')); vertices=ET.SubElement(mesh,tag('vertices')); triangles=ET.SubElement(mesh,tag('triangles'))
        for p in v:
            ET.SubElement(vertices,tag('vertex'),dict(zip(('x','y','z'),map(str,p))))
        for t in f:
            ET.SubElement(triangles,tag('triangle'),dict(zip(('v1','v2','v3'),map(str,t))))
        x,y,z=offset
        ET.SubElement(build,tag('item'),{'objectid':oid,'transform':f'1 0 0 0 1 0 0 0 1 {x} {y} {z}'})
    path=OUT/f'{color}_16_pieces.3mf'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml','<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr('_rels/.rels','<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr('3D/3dmodel.model',ET.tostring(root,encoding='utf-8',xml_declaration=True))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        parsed=ET.fromstring(z.read('3D/3dmodel.model'))
        assert len(parsed.findall('.//'+tag('object')))==16
        assert len(parsed.find(tag('build')))==16
    return path

for color in ('white','black'):
    write_stl(OUT/f'{color}_16_pieces.stl',pv,pf)
    write_3mf(color)

# Technical preview drawn directly from the exported model mesh.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
fig=plt.figure(figsize=(14,9),facecolor='#edf1f5')
fig.suptitle('CHESS PIECES · 55 mm HEIGHT / 2 mm RECESS',x=.055,y=.975,ha='left',fontsize=24,fontweight='bold',color='#172638')
fig.text(.055,.922,'32 identical pieces  /  two separate print layouts  /  all dimensions in mm',fontsize=12,color='#4a5a6a')
for pos,color,fc in [(221,'White','#e8e9ed'),(222,'Black','#434b56')]:
    ax=fig.add_subplot(pos,projection='3d',facecolor='#edf1f5')
    outer=np.array([[0,0],[SIZE,0],[SIZE,SIZE],[0,SIZE]])
    wall=(SIZE-POCKET)/2
    inner=np.array([[wall,wall],[SIZE-wall,wall],[SIZE-wall,SIZE-wall],[wall,SIZE-wall]])
    def at(p,z): return [p[0],p[1],z]
    quads=[[at(p,FLOOR) for p in inner]]; shades=[.84]
    for k in range(4):
        j=(k+1)%4
        quads += [[at(outer[k],0),at(outer[j],0),at(outer[j],HEIGHT),at(outer[k],HEIGHT)],
                  [at(inner[k],FLOOR),at(inner[j],FLOOR),at(inner[j],HEIGHT),at(inner[k],HEIGHT)],
                  [at(outer[k],HEIGHT),at(outer[j],HEIGHT),at(inner[j],HEIGHT),at(inner[k],HEIGHT)]]
        shades += [.70,.60,1.0]
    polys=[np.array(q)+o for o in offsets for q in quads]
    colors=[np.array(to_rgb(fc))*s for o in offsets for s in shades]
    ax.add_collection3d(Poly3DCollection(polys,facecolors=colors,edgecolors='#788491' if color=='White' else '#151f2b',linewidths=.35))
    ax.set(xlim=(-5,120),ylim=(-5,120),zlim=(0,65)); ax.set_box_aspect((1,1,.52)); ax.view_init(elev=40,azim=-62); ax.set_axis_off()
    ax.set_title(f'{color.upper()}  |  16 pieces  |  115 × 115 footprint',fontsize=12,color='#172638',pad=0)
ax=fig.add_subplot(223,facecolor='#edf1f5')
ax.add_patch(Rectangle((0,0),25,25,facecolor='#ced6df',edgecolor='#172638',lw=2))
ax.add_patch(Rectangle((2.5,2.5),20,20,facecolor='#f7f9fb',edgecolor='#172638',lw=1.5))
ax.annotate('',(-.2,-3),(25.2,-3),arrowprops={'arrowstyle':'<->','color':'#172638'})
ax.text(12.5,-4.6,'25 mm',ha='center',fontsize=12)
ax.text(12.5,13,'20 × 20 mm\nopen recess',ha='center',va='center',fontsize=14,color='#172638')
ax.text(27,12.5,'2.5 mm\nwalls',ha='left',va='center',fontsize=11)
ax.set(xlim=(-5,40),ylim=(-7,29));ax.set_aspect('equal');ax.axis('off');ax.set_title('ONE PIECE · TOP VIEW',fontsize=12,loc='left',color='#172638')
ax=fig.add_subplot(224,facecolor='#edf1f5')
for x,y,w,h in [(0,0,SIZE,FLOOR),(0,FLOOR,2.5,DEPTH),(22.5,FLOOR,2.5,DEPTH)]:
    ax.add_patch(Rectangle((x,y),w,h,facecolor='#ced6df',edgecolor='#172638',lw=1))
ax.annotate('',(-4,0),(-4,HEIGHT),arrowprops={'arrowstyle':'<->'})
ax.text(-7,HEIGHT/2,'55 mm',rotation=90,ha='center',va='center',fontsize=11)
ax.annotate('2 mm recess',xy=(12.5,54),xytext=(30,53),arrowprops={'arrowstyle':'->'},fontsize=11)
ax.text(12.5,25,'53 mm\nbelow recess',ha='center',va='center',fontsize=11,color='#172638')
ax.set(xlim=(-10,60),ylim=(-3,60));ax.set_aspect('equal');ax.axis('off');ax.set_title('ONE PIECE · CENTRE SECTION',fontsize=12,loc='left',color='#172638')
fig.text(.055,.035,'Print flat, recess upward.  5 mm gaps between pieces.  No connecting raft or physical base is modelled.',fontsize=11,color='#4a5a6a')
fig.subplots_adjust(top=.88,bottom=.10,hspace=.15,wspace=.1)
fig.savefig(OUT/'chess_pieces_preview.png',dpi=170,facecolor=fig.get_facecolor());plt.close(fig)
report={'piece_dimensions_mm':[SIZE,SIZE,HEIGHT],'recess_mm':[POCKET,POCKET,DEPTH],'body_below_recess_mm':FLOOR,'walls_mm':(SIZE-POCKET)/2,'pieces_per_layout':16,'layout_dimensions_mm':[115,115,HEIGHT],'gap_mm':GAP,'piece_volume_mm3':volume,'valid_cad_solid':True,'watertight_consistently_oriented_mesh':True,'three_mf_objects_per_file':16,'printer_profile_embedded':False,'physical_print_tested':False}
(OUT/'validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
