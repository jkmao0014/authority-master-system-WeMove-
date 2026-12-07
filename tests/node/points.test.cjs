const test=require('node:test'),assert=require('node:assert/strict');
const {WSource,WCode}=require('../../packages/compiled/core.cjs');
const {audit}=require('../../scripts/audit_points.cjs');
test('source generators agree with every stored index, display point, cut point and normal',()=>{
  const {report,records}=audit();assert.equal(records.length,127+107+86);assert.ok(report.bodies.every(b=>b.source_generator_match));
});
for(const [body,count,cutCount,groups] of [['full',127,91,36],['threequater',107,75,32],['half',86,58,28]]){
  test(body+' preserves a contiguous full index range',()=>{
    const indices=WSource.designPointIndices(body);assert.deepEqual(indices,Array.from({length:count},(_,i)=>i));
  });
  test(body+' has distinct display positions and no same-face duplicate',()=>{
    const s=WSource.pointStatistics(body);assert.equal(s.display_positions,count);assert.equal(s.cut_positions,cutCount);
    assert.equal(s.duplicate_indices,0);assert.equal(s.same_face_duplicate_groups,0);assert.equal(s.shared_corner_groups,0);
  });
  test(body+' shared cuts belong to adjacent faces on 12 physical edges',()=>{
    const s=WSource.pointStatistics(body);assert.equal(s.shared_edges.length,12);assert.equal(s.shared_edge_groups,groups);
    for(const g of s.coincident_groups){assert.equal(g.classification,'shared_edge');assert.equal(g.indices.length,2);
      assert.notEqual(g.faces[0],g.faces[1]);assert.notDeepEqual(g.display_mm[0],g.display_mm[1]);
      assert.equal(g.boundary_axes.length,2);assert.equal(g.surface_normals[0].reduce((v,x,k)=>v+x*g.surface_normals[1][k],0),0);
    }
  });
  test(body+' face grouping cannot mutate point order or encode identity',()=>{
    const before=WCode.canonical(WSource.DATA.bodies[body]);WSource.pointStatistics(body);
    for(const face of Object.keys(WSource.faceNames))WSource.DATA.bodies[body].points.filter(p=>WSource.pointFace(p)===face);
    assert.equal(WCode.canonical(WSource.DATA.bodies[body]),before);
  });
}
test('complete cube has exactly three shared pairs per edge',()=>{
  assert.ok(WSource.pointStatistics('full').shared_edges.every(e=>e.count===3));
});
test('indices 2 and 47 meet on one edge with different display points',()=>{
  const g=WSource.coincidentPoints('full',2);assert.deepEqual(g.map(p=>p.index),[2,47]);
  assert.deepEqual(g.map(p=>p.display_mm),[[0,-24,22],[0,-22,24]]);assert.ok(g.every(p=>p.cut_mm.join(',')==='0,-24,24'));
});
test('special index 126 remains independent',()=>{
  const p=WSource.DATA.bodies.full.points[126];assert.deepEqual(p.display_mm,[0,15,0]);
  assert.deepEqual(WSource.pointStatistics('full').special_indices,[126]);assert.deepEqual(WSource.coincidentPoints('full',126).map(p=>p.index),[126]);
});
test('native encoding and source hash remain unchanged',()=>{
  assert.equal(WSource.DATA.source_sha256,'d96c71d76a3866c7133510af584d56ecf4effbb3d3e3b72e5252edb77a499555');
  assert.equal(WSource.numeric(WSource.defaultSpec()),'0190020100110002392243');assert.equal(WSource.legacy(WSource.defaultSpec()),'y1F');
});
