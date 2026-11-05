"""Orthographic CPU depth-buffer rendering of actual CAD triangles (opaque parts)."""
import math
import numpy as np

def render(path,shapes,name,elev,azim):
    from deliver import mesh
    import matplotlib.pyplot as plt
    el,az=map(math.radians,[elev,azim])
    eye=np.array([math.cos(el)*math.cos(az),math.cos(el)*math.sin(az),math.sin(el)])
    right=np.cross([0,0,1],eye);right/=np.linalg.norm(right);up=np.cross(eye,right)
    data=[]
    for shape,rgb in zip(shapes,[[77,137,178],[181,193,200]]):
        v,t=mesh(shape);tri=v[t];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-15)
        selected=normal@eye>1e-9
        tri=tri[selected];normal=normal[selected]
        xyz=np.stack([tri@right,tri@up,tri@eye],axis=-1)
        light=.42+.58*np.maximum(0,normal@np.array([-.25,-.55,.7969]))
        data.append((xyz,np.clip(light[:,None]*rgb,0,255)))
    allxy=np.concatenate([d[0].reshape(-1,3) for d in data]);lo=allxy[:,:2].min(0);hi=allxy[:,:2].max(0)
    scale=1000/max(hi-lo);width=int((hi[0]-lo[0])*scale)+45;height=int((hi[1]-lo[1])*scale)+45
    image=np.full((height,width,3),255,dtype=np.uint8);depth=np.full((height,width),-np.inf)
    for tris,colors in data:
        tris=tris.copy();tris[:,:,:2]=(tris[:,:,:2]-lo)*scale+20
        tris[:,:,1]=height-tris[:,:,1]
        for tr,col in zip(tris,colors):
            xmin,ymin=np.maximum(np.floor(tr[:,:2].min(0)).astype(int),0)
            xmax,ymax=np.minimum(np.ceil(tr[:,:2].max(0)).astype(int),[width-1,height-1])
            if xmax<xmin or ymax<ymin:continue
            xx,yy=np.meshgrid(np.arange(xmin,xmax+1)+.5,np.arange(ymin,ymax+1)+.5)
            a,b,c=tr;den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
            if abs(den)<1e-12:continue
            w0=((b[1]-c[1])*(xx-c[0])+(c[0]-b[0])*(yy-c[1]))/den
            w1=((c[1]-a[1])*(xx-c[0])+(a[0]-c[0])*(yy-c[1]))/den;w2=1-w0-w1
            z=w0*a[2]+w1*b[2]+w2*c[2]
            old=depth[ymin:ymax+1,xmin:xmax+1]
            visible=(w0>=-1e-9)&(w1>=-1e-9)&(w2>=-1e-9)&(z>old)
            old[visible]=z[visible];image[ymin:ymax+1,xmin:xmax+1][visible]=col
    fig,ax=plt.subplots(figsize=(8,9));ax.imshow(image);ax.axis('off')
    ax.set_title('PAYLOAD RING V1 | '+name.replace('_',' ').upper(),fontsize=14,pad=12)
    fig.text(.08,.035,'Actual CAD geometry | mm | opaque depth-buffer render | hardware omitted',fontsize=9)
    if name=='front':fig.text(.08,.06,'OD96 / ID76 | ring + stem diameter10 | base60 x40 x12 | total height128',fontsize=9)
    if name=='assembly_section':fig.text(.08,.06,'Section at Y=0; Y<0 removed to expose joint and bolt passage',fontsize=9)
    fig.savefig(path,dpi=150,bbox_inches='tight');plt.close(fig)
