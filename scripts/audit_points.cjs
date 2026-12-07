/** Audit native indices against the source point generators and classify shared edges. */
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const {WSource} = require('../packages/compiled/core.cjs');
const ROOT = path.resolve(__dirname, '..');
class Vector3 {
  constructor(x=0,y=0,z=0){this.x=x;this.y=y;this.z=z;this.isVector3=true;}
  clone(){return new Vector3(this.x,this.y,this.z);}
  normalize(){const n=Math.hypot(this.x,this.y,this.z)||1;this.x/=n;this.y/=n;this.z/=n;return this;}
  dot(v){return this.x*v.x+this.y*v.y+this.z*v.z;}
  toArray(){return [this.x,this.y,this.z];}
}
function audit() {
  const context = vm.createContext({THREE:{Vector3}, selectablePoints:[], scene:{remove(){}},
    currentMode:'full', showBezierPointMarker:position=>({position}), console});
  vm.runInContext(fs.readFileSync(path.join(ROOT,'reference_data/source-functions.js'),'utf8'),context,{timeout:1000});
  const functions = {full:'generateSelectablePoints',threequater:'generate34SelectablePoints',half:'generateHalfSelectablePoints'};
  const records=[];
  const report={schema_version:'native-point-audit@1',source_file:WSource.DATA.source_file,
    source_sha256:WSource.DATA.source_sha256,coordinate_frame:'block_native',unit:'mm',bodies:[]};
  for (const body of WSource.bodies) {
    context.currentMode=body;
    vm.runInContext(functions[body]+'()',context,{timeout:1000});
    const points=context.selectablePoints;
    const native=WSource.DATA.bodies[body].points;
    assert.equal(points.length,native.length);
    for(let index=0;index<points.length;index++){
      const original=points[index],stored=native[index];
      assert.equal(stored.index,index);
      assert.deepEqual(original.position.toArray(),stored.display_mm);
      context.samplePosition=original.position;context.sampleNormal=original.normal;
      const cut=vm.runInContext('snapOutwardIfEdge(samplePosition)',context,{timeout:1000});
      const normal=vm.runInContext('normalFromPreSnapSurface(samplePosition,sampleNormal)',context,{timeout:1000});
      assert.deepEqual(cut.toArray(),stored.cut_mm);
      assert.deepEqual(normal.toArray(),stored.normal);
      const group=WSource.coincidentPoints(body,index);
      records.push({body,index,platform_face:WSource.pointFace(stored),display_mm:stored.display_mm,
        cut_mm:stored.cut_mm,cut_normal:stored.normal,surface_normal:stored.face_normal,
        shared_indices:group.map(p=>p.index)});
    }
    const stats=WSource.pointStatistics(body);
    assert.equal(stats.duplicate_indices,0);
    assert.equal(stats.display_positions,stats.indices);
    assert.equal(stats.same_face_duplicate_groups,0);
    assert.equal(stats.shared_edge_groups,stats.coincident_groups.length);
    report.bodies.push({...stats,source_generator_match:true});
  }
  return {report,records};
}
if(require.main===module){
  const {report,records}=audit();
  fs.writeFileSync(path.join(ROOT,'reference_data/point-statistics.json'),JSON.stringify(report,null,2)+'\n');
  fs.writeFileSync(path.join(ROOT,'reference_data/native-points.json'),JSON.stringify(records,null,2)+'\n');
  const header=['body','index','platform_face','display_x_mm','display_y_mm','display_z_mm','cut_x_mm','cut_y_mm','cut_z_mm','cut_normal_x','cut_normal_y','cut_normal_z','surface_normal_x','surface_normal_y','surface_normal_z','shared_indices'];
  const lines=records.map(p=>[p.body,p.index,p.platform_face,...p.display_mm,...p.cut_mm,...p.cut_normal,...p.surface_normal,p.shared_indices.join('|')].join(','));
  fs.writeFileSync(path.join(ROOT,'reference_data/native-points.csv'),'\ufeff'+[header.join(','),...lines].join('\n')+'\n');
  console.log(JSON.stringify(report.bodies.map(b=>({body:b.body,indices:b.indices,source_match:b.source_generator_match,shared_edge_groups:b.shared_edge_groups,shared_edges:b.shared_edges.length})),null,2));
}
module.exports={audit};
