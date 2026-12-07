namespace WSource {
    export type Face = 'x+'|'x-'|'y+'|'y-'|'z+'|'z-';
    export const faceNames:Record<Face,string> = {
        'z+': '上表面 / +Z', 'z-': '下表面 / −Z', 'x+': '右表面 / +X',
        'x-': '左表面 / −X', 'y+': '后表面 / +Y', 'y-': '前表面 / −Y'
    };
    export interface CoincidentGroup {
        cut_mm:V; indices:number[]; faces:Face[]; display_mm:V[]; cut_normals:V[];
        surface_normals:V[]; boundary_axes:number[]; edge_id:string;
        classification:'shared_edge'|'shared_corner'|'duplicate_face_point'|'other';
    }
    export function pointFace(p:Point):Face {
        const normal = WGeo.nativeToLocal(p.face_normal);
        const axis = normal.findIndex(v => Math.abs(v) > 0.5);
        if (axis < 0) throw Error('INVALID_FACE_NORMAL · 原生点缺少有效表面法向');
        return ('xyz'[axis] + (normal[axis] > 0 ? '+' : '-')) as Face;
    }
    function grouped(points:Point[], field:'cut_mm'|'display_mm'):Map<string,Point[]> {
        const groups = new Map<string,Point[]>();
        for (const point of points) {
            const key = point[field].join(',');
            groups.set(key, [...(groups.get(key) || []), point]);
        }
        return groups;
    }
    /** Index identity includes its surface; equal cut coordinates do not imply equal points. */
    export function pointStatistics(body:Body) {
        const source = DATA.bodies[body];
        const cuts = grouped(source.points, 'cut_mm'), display = grouped(source.points, 'display_mm');
        const lower:V = [-24, -24, -24], upper:V = [24, -24 + source.height_mm, 24];
        const coincident_groups:CoincidentGroup[] = [...cuts.values()].filter(g => g.length > 1).map(group => {
            const point = group[0], boundary_axes = [0,1,2].filter(k => point.cut_mm[k] === lower[k] || point.cut_mm[k] === upper[k]);
            const faces = group.map(pointFace), uniqueFaces = new Set(faces);
            const surfaceAxes = group.map(p => p.face_normal.findIndex(v => Math.abs(v) > .5));
            const distinctSurfaces = uniqueFaces.size === group.length && new Set(surfaceAxes).size === group.length;
            const onSurfaces = group.every((p, n) => {
                const axis = surfaceAxes[n];
                return axis >= 0 && p.cut_mm[axis] === (p.face_normal[axis] > 0 ? upper[axis] : lower[axis]);
            });
            const classification = boundary_axes.length === 2 && group.length === 2 && distinctSurfaces && onSurfaces ? 'shared_edge' :
                boundary_axes.length === 3 && distinctSurfaces && onSurfaces ? 'shared_corner' :
                uniqueFaces.size < group.length ? 'duplicate_face_point' : 'other';
            return {cut_mm: point.cut_mm, indices: group.map(p => p.index), faces,
                display_mm: group.map(p => p.display_mm), cut_normals: group.map(p => p.normal),
                surface_normals: group.map(p => p.face_normal), boundary_axes,
                edge_id: boundary_axes.map(k => 'xyz'[k]+'='+point.cut_mm[k]).join(';'), classification};
        });
        const edgeGroups = new Map<string, number[][]>();
        for (const group of coincident_groups.filter(g => g.classification === 'shared_edge')) {
            edgeGroups.set(group.edge_id, [...(edgeGroups.get(group.edge_id) || []), group.indices]);
        }
        return {body, source_sha256:DATA.source_sha256, indices:source.points.length,
            index_min:Math.min(...source.points.map(p=>p.index)), index_max:Math.max(...source.points.map(p=>p.index)),
            display_positions:display.size, cut_positions:cuts.size,
            duplicate_indices:source.points.length-new Set(source.points.map(p=>p.index)).size,
            same_face_duplicate_groups:coincident_groups.filter(g=>g.classification==='duplicate_face_point').length,
            shared_edge_groups:coincident_groups.filter(g=>g.classification==='shared_edge').length,
            shared_corner_groups:coincident_groups.filter(g=>g.classification==='shared_corner').length,
            special_indices:source.points.filter(p=>[0,1,2].every(k=>p.cut_mm[k]>lower[k]&&p.cut_mm[k]<upper[k])).map(p=>p.index),
            coincident_groups,
            shared_edges:[...edgeGroups.entries()].map(([edge_id,groups])=>({edge_id,groups,count:groups.length})),
            faces:Object.entries(faceNames).map(([id,label])=>({id,label,count:source.points.filter(p=>pointFace(p)===id).length}))};
    }
    export function coincidentPoints(body:Body,index:number):Point[] {
        const point = DATA.bodies[body].points.find(p=>p.index===index);
        return point ? DATA.bodies[body].points.filter(p=>p.cut_mm.every((v,k)=>v===point.cut_mm[k])) : [];
    }
    export function designPointIndices(body:Body):number[] {
        return DATA.bodies[body].points.map(p=>p.index);
    }
}
