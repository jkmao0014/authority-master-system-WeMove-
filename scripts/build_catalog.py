"""Build meter-scale catalog meshes and geometric opening metadata from source GLB files."""
from pathlib import Path
import hashlib,json,shutil,argparse
import numpy as np
import trimesh
from PIL import Image,ImageDraw
from scipy.ndimage import label,distance_transform_edt
ROOT=Path(__file__).resolve().parents[1]

def openings(m):
    pitch=0.002
    low,high=m.bounds
    axes=[np.linspace(low[k],high[k],max(3,int(round((high[k]-low[k])/pitch))+1)) for k in range(3)]
    nx,ny,nz=map(len,axes);solid=np.zeros((nx,ny,nz),bool)
    # Parity scan in +Z with an off-grid perturbation to avoid shared triangle edges.
    hits=[[[] for _ in range(ny)] for __ in range(nx)]
    for t in m.triangles:
        x0,x1=max(0,np.searchsorted(axes[0],t[:,0].min()-1e-7)-1),min(nx,np.searchsorted(axes[0],t[:,0].max()+1e-7)+1)
        y0,y1=max(0,np.searchsorted(axes[1],t[:,1].min()-1e-7)-1),min(ny,np.searchsorted(axes[1],t[:,1].max()+1e-7)+1)
        a,b,c=t;den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-14:continue
        xx,yy=np.meshgrid(axes[0][x0:x1]+1.1e-8,axes[1][y0:y1]+2.3e-8,indexing='ij')
        u=((b[1]-c[1])*(xx-c[0])+(c[0]-b[0])*(yy-c[1]))/den
        v=((c[1]-a[1])*(xx-c[0])+(a[0]-c[0])*(yy-c[1]))/den
        inside=(u>=0)&(v>=0)&(u+v<=1)
        zz=u*a[2]+v*b[2]+(1-u-v)*c[2]
        for ix,iy in np.argwhere(inside):hits[x0+ix][y0+iy].append(float(zz[ix,iy]))
    for x in range(nx):
        for y in range(ny):
            h=np.unique(np.round(hits[x][y],8))
            if len(h)%2:continue
            for lo,hi in zip(h[::2],h[1::2]):solid[x,y]|=(axes[2]>=lo-1e-7)&(axes[2]<=hi+1e-7)
    # Boundary columns are reconstructed from the inward neighbor for numerical stability.
    solid[0]=solid[1];solid[-1]=solid[-2];solid[:,0]=solid[:,1];solid[:,-1]=solid[:,-2]
    padded=np.pad(solid,4,constant_values=False)
    clear=distance_transform_edt(~padded,sampling=pitch)[4:-4,4:-4,4:-4]
    free=(~solid)&(clear>=0.006)
    labels,n=label(free)
    ports=[]
    for axis in range(3):
        for side in [-1,1]:
            sl=[slice(None)]*3;sl[axis]=0 if side<0 else -1
            face=free[tuple(sl)];parts,num=label(face)
            for part in range(1,num+1):
                indices=np.argwhere(parts==part)
                if len(indices)<2:continue
                full=np.insert(indices,axis,0 if side<0 else len(axes[axis])-1,axis=1)
                # Highest clearance, with the component centroid breaking ties.
                distances=clear[tuple(full.T)];candidates=full[distances>=distances.max()-0.0001]
                center=full.mean(axis=0);idx=candidates[np.argmin(np.linalg.norm(candidates-center,axis=1))]
                p=np.array([axes[k][idx[k]] for k in range(3)])
                normal=[0,0,0];normal[axis]=side
                ports.append({'id':f'{"xyz"[axis]}{"+" if side>0 else "-"}:{part}', 'position_m':np.round(p,8).tolist(),'normal':normal,'clearance_m':round(float(clear[tuple(idx)]),6),'component':int(labels[tuple(idx)])})
    return ports,{'method':'mesh-parity-voxel-clearance@1','pitch_m':pitch,'reference_ball_radius_m':0.006,'precision':'broadphase','watertight':bool(m.is_watertight)}

def thumbnail(m,path):
    img=Image.new('RGB',(240,190),(246,244,240));draw=ImageDraw.Draw(img)
    verts=m.triangles
    view=np.array([.60,-.73,.64]);view/=np.linalg.norm(view);right=np.cross([0,0,1],view);right/=np.linalg.norm(right);up=np.cross(view,right)
    uv=np.stack([verts@right,-verts@up],axis=-1);scale=145/max(np.ptp(uv[:,:,0]),np.ptp(uv[:,:,1]));uv=uv*scale+[120,100]
    light=np.array([-.4,-.7,1]);light/=np.linalg.norm(light)
    shade=.62+.38*np.maximum(0,m.face_normals@light)
    for k in np.argsort(verts.mean(axis=1)@view):
        c=tuple(int(v*shade[k]) for v in (202,163,116));draw.polygon([tuple(p) for p in uv[k]],fill=c)
    img.save(path)

def main(source):
    out=ROOT/'apps/web/public/catalog';out.mkdir(parents=True,exist_ok=True);rows=[]
    for f in sorted(Path(source).rglob('*.glb')):
        if f.stem=='ball':continue
        rel=f.relative_to(source);mid=rel.with_suffix('').as_posix();slug=mid.replace('/','-')
        m=trimesh.load(f,force='scene').to_geometry();m.merge_vertices();m.remove_unreferenced_vertices()
        source_center=m.bounds.mean(axis=0);m.apply_translation(-source_center);m.apply_scale(.001)
        m.apply_transform(np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]]))
        p=m.triangles.reshape(-1,3).astype('<f4');n=np.repeat(m.face_normals,3,axis=0).astype('<f4');raw=np.concatenate([p,n],axis=1).tobytes();(out/(slug+'.bin')).write_bytes(raw)
        shutil.copyfile(f,out/(slug+'.glb'));thumbnail(m,out/(slug+'.png'))
        ports,check=openings(m)
        row={'id':mid,'name':f.stem,'family':rel.parts[0],'mesh_url':'catalog/'+slug+'.bin','model_url':'catalog/'+slug+'.glb','thumbnail':'catalog/'+slug+'.png','source_path':'assets/models/'+rel.as_posix(),'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'mesh_sha256':hashlib.sha256(raw).hexdigest(),'dimensions_m':np.round(m.extents,8).tolist(),'source_center_mm':np.round(source_center,8).tolist(),'vertices':len(p),'ports':ports,'route_check':check,'encoding':None}
        rows.append(row);print(mid,len(p)//3,len(ports),flush=True)
    doc={'schema_version':'wemove-model-catalog@1','unit':'m','footprint_m':[.048,.048],'models':rows}
    (ROOT/'reference_data/catalog.json').write_text(json.dumps(doc,ensure_ascii=False))
    (ROOT/'packages/track-core/catalog.ts').write_text('namespace WTrack { export const CATALOG: Model[] = '+json.dumps(rows,ensure_ascii=False)+'; }\n')
    print('catalog count',len(rows),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('source');main(ap.parse_args().source)
