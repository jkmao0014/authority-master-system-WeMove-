import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { Matrix4, Vector3, Quaternion } from '../../assets/vendor/three/build/three.core.js';

// Read the same glTF triangles and node transforms used for visible GLBs.
// No convex hull, groove substitute, smoothing, or fabricated collision surface.
export function loadGlbCollisionMesh(filename) {
    const file=readFileSync(filename);
    if(file.length<20||file.toString('ascii',0,4)!=='glTF'||file.readUInt32LE(4)!==2||file.readUInt32LE(8)!==file.length)throw Error('invalid-glb-header');
    let document,binary;
    for(let offset=12;offset<file.length;){
        const length=file.readUInt32LE(offset),type=file.readUInt32LE(offset+4);
        if(offset+8+length>file.length)throw Error('truncated-glb-chunk');
        const chunk=file.subarray(offset+8,offset+8+length);
        if(type===0x4e4f534a)document=JSON.parse(chunk.toString('utf8').replaceAll('\0','').trim());
        if(type===0x004e4942)binary=chunk;
        offset+=8+length;
    }
    if(!document||!binary)throw Error('missing-glb-chunks');
    const readers={5121:[1,'readUInt8'],5123:[2,'readUInt16LE'],5125:[4,'readUInt32LE'],5126:[4,'readFloatLE']};
    function accessor(index,components){
        const a=document.accessors?.[index],v=document.bufferViews?.[a?.bufferView],reader=readers[a?.componentType];
        if(!a||!v||!reader||a.sparse||a.normalized||v.buffer!==0||a.type!==(components===3?'VEC3':'SCALAR'))throw Error('unsupported-glb-accessor');
        const [bytes,method]=reader,stride=v.byteStride||components*bytes,start=(v.byteOffset||0)+(a.byteOffset||0);
        if(a.count<1||start+(a.count-1)*stride+components*bytes>binary.length)throw Error('invalid-accessor-bounds');
        return Array.from({length:a.count},(_,i)=>Array.from({length:components},(_,j)=>binary[method](start+i*stride+j*bytes)));
    }
    const vertices=[],indices=[],active=new Set();
    function visit(index,parent){
        if(active.has(index))throw Error('cyclic-glb-nodes');active.add(index);
        const node=document.nodes[index];if(!node)throw Error('missing-glb-node');
        const local=node.matrix?new Matrix4().fromArray(node.matrix):new Matrix4().compose(new Vector3(...(node.translation||[0,0,0])),new Quaternion(...(node.rotation||[0,0,0,1])),new Vector3(...(node.scale||[1,1,1])));
        const matrix=new Matrix4().multiplyMatrices(parent,local);
        if(node.mesh!=null)for(const primitive of document.meshes[node.mesh].primitives){
            if((primitive.mode??4)!==4||primitive.extensions?.KHR_draco_mesh_compression)throw Error('unsupported-glb-primitive');
            const positions=accessor(primitive.attributes.POSITION,3),offset=vertices.length/3;
            for(const p of positions){const v=new Vector3(...p).applyMatrix4(matrix);if(![v.x,v.y,v.z].every(Number.isFinite))throw Error('nonfinite-glb-vertex');vertices.push(v.x,v.y,v.z);}
            const ids=primitive.indices==null?positions.map((_,i)=>i):accessor(primitive.indices,1).flat();
            if(ids.length%3||ids.some(i=>!Number.isInteger(i)||i<0||i>=positions.length))throw Error('invalid-triangle-indices');
            indices.push(...ids.map(i=>i+offset));
        }
        for(const child of node.children||[])visit(child,matrix);
        active.delete(index);
    }
    const scene=document.scenes?.[document.scene??0];if(!scene)throw Error('missing-glb-scene');
    for(const index of scene.nodes||[])visit(index,new Matrix4());
    if(!indices.length)throw Error('empty-glb-collider');
    const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
    for(let i=0;i<vertices.length;i++) { min[i%3]=Math.min(min[i%3],vertices[i]); max[i%3]=Math.max(max[i%3],vertices[i]); }
    return {vertices:new Float32Array(vertices),indices:new Uint32Array(indices),bounds:{min,max},sha256:createHash('sha256').update(file).digest('hex'),triangleCount:indices.length/3};
}
