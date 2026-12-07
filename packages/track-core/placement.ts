namespace WTrack {
    export type PlacementDirection = 'auto'|'x+'|'x-'|'y+'|'y-'|'z+'|'z-';
    export interface PlacementBox {min:V;max:V;half?:V}
    export interface Layer {bottom_mm:number;top_mm:number;ids:string[]}
    export interface Placement {position_m:V;quaternion_xyzw:Q}

    export const placementLabels = {
        auto: '自动选择空位', 'x+': '右侧 / +X', 'x-': '左侧 / −X',
        'y+': '后侧 / +Y', 'y-': '前侧 / −Y', 'z+': '上方叠放 / +Z', 'z-': '下方 / −Z'
    };
    export const identity = ():Q => [0, 0, 0, 1];
    export const integerMillimeters = (p:V):V => p.map(v => Math.round(v * 1000) / 1000) as V;
    /** The editor places axis-aligned cuboids; persisted poses remain SI rigid transforms. */
    export function halfExtents(d:Definition, q:Q):V {
        const sizes = WTrack.dimensions(d).map(v => Math.round(v * 1000) / 2000);
        const axes = [0, 1, 2].map(k => WTrack.rotate([k === 0 ? 1 : 0, k === 1 ? 1 : 0, k === 2 ? 1 : 0], q));
        return [0, 1, 2].map(k => axes.reduce((sum, a, j) => sum + Math.abs(a[k]) * sizes[j], 0)) as V;
    }
    export function boxOf(s:Scheme, i:Instance) {
        const h = halfExtents(s.definitions[i.definition_ref], i.quaternion_xyzw);
        return { min: WGeo.sub(i.position_m, h), max: WGeo.add(i.position_m, h), half: h };
    }
    export function boxesIntersect(a:PlacementBox, b:PlacementBox, tolerance = 0.00025) {
        return [0, 1, 2].every(k => Math.min(a.max[k], b.max[k]) - Math.max(a.min[k], b.min[k]) > tolerance);
    }
    export function orthogonal(q:Q) {
        return [0, 1, 2].every(k => {
            const p = WTrack.rotate([k === 0 ? 1 : 0, k === 1 ? 1 : 0, k === 2 ? 1 : 0], q);
            return p.every(v => Math.abs(v - Math.round(v)) < 1e-6);
        });
    }
    export function orientations():Q[] {
        const result:Q[] = [], seen = new Set<string>();
        for (const x of [0, 90, 180, 270])
            for (const y of [0, 90, 180, 270])
                for (const z of [0, 90, 180, 270]) {
                    const q = WTrack.multiply(WTrack.axis(2, z), WTrack.multiply(WTrack.axis(1, y), WTrack.axis(0, x)));
                    const key = [WTrack.rotate([1, 0, 0], q), WTrack.rotate([0, 1, 0], q)].flat().map(Math.round).join(',');
                    if (!seen.has(key)) {
                        seen.add(key);
                        result.push(q.map(v => Math.abs(v) < 1e-10 ? 0 : v) as Q);
                    }
                }
        return result;
    }
    export function nearestOrthogonal(q:Q):Q {
        return orientations().sort((a, b) => Math.abs(b.reduce((sum, v, k) => sum + v * q[k], 0)) - Math.abs(a.reduce((sum, v, k) => sum + v * q[k], 0)))[0];
    }
    export function rotatePlaced(s:Scheme, i:Instance, a:number, degrees:number) {
        if (!Number.isInteger(degrees / 90))
            throw Error('ORTHOGONAL_ROTATION_REQUIRED · 平放积木按 90° 的整数倍旋转');
        if (!orthogonal(i.quaternion_xyzw))
            throw Error('ALIGNMENT_REQUIRED · 请先将此积木放平');
        const bottom = boxOf(s, i).min[2];
        i.quaternion_xyzw = WTrack.multiply(WTrack.axis(a, degrees), i.quaternion_xyzw);
        i.position_m[2] = bottom + halfExtents(s.definitions[i.definition_ref], i.quaternion_xyzw)[2];
        i.position_m = WTrack.integerMillimeters(i.position_m);
    }
    export function flattenPlaced(s:Scheme, i:Instance) {
        const bottom = Math.max(0, Math.round(boxOf(s, i).min[2] * 1000) / 1000);
        i.quaternion_xyzw = nearestOrthogonal(i.quaternion_xyzw);
        i.position_m[2] = bottom + halfExtents(s.definitions[i.definition_ref], i.quaternion_xyzw)[2];
        i.position_m = WTrack.integerMillimeters(i.position_m);
    }
    export function placement(s:Scheme, d:Definition, anchorId = '', direction:PlacementDirection = 'auto', q:Q = WTrack.identity()):Placement {
        const rotation = nearestOrthogonal(q), h = halfExtents(d, rotation);
        const anchor = s.instances.find(i => i.id === anchorId) || s.instances[s.instances.length - 1];
        if (!anchor)
            return { position_m: WTrack.integerMillimeters([0, 0, h[2]]), quaternion_xyzw: rotation };
        if (!orthogonal(anchor.quaternion_xyzw))
            throw Error('ALIGNMENT_REQUIRED · 请先将参照积木放平后再贴合');
        const a = boxOf(s, anchor);
        const candidates = direction === 'auto' ? ['x+', 'y+', 'x-', 'y-', 'z+'] : [direction];
        const positions:V[] = [];
        for (const face of candidates) {
            const k = 'xyz'.indexOf(face[0]), sign = face[1] === '+' ? 1 : -1;
            const p:V = [anchor.position_m[0], anchor.position_m[1], a.min[2] + h[2]];
            p[k] = (sign > 0 ? a.max[k] : a.min[k]) + sign * h[k];
            positions.push(WTrack.integerMillimeters(p));
        }
        for (const p of positions) {
            const box = { min: WGeo.sub(p, h), max: WGeo.add(p, h) };
            if (box.min[2] < -0.0001)
                continue;
            if (s.instances.every(i => !boxesIntersect(box, boxOf(s, i))))
                return { position_m: p, quaternion_xyzw: rotation };
        }
        if (direction === 'auto') {
            const overlappingXY = s.instances.map(i => boxOf(s, i)).filter(b => b.max[0] > anchor.position_m[0] - h[0] && b.min[0] < anchor.position_m[0] + h[0] &&
                b.max[1] > anchor.position_m[1] - h[1] && b.min[1] < anchor.position_m[1] + h[1]);
            const top = Math.max(0, ...overlappingXY.map(b => b.max[2]));
            return { position_m: WTrack.integerMillimeters([anchor.position_m[0], anchor.position_m[1], top + h[2]]), quaternion_xyzw: rotation };
        }
        throw Error('PLACEMENT_OCCUPIED · 此面已有积木或位于地面以下，请换一个贴合方向');
    }
    export function portSnap(s:Scheme, i:Instance, sourcePort:string, target:Endpoint):Placement {
        if (i.id === target.instance_id)
            throw Error('INVALID_TARGET · 请选择另一块积木');
        const source = WTrack.ports(s.definitions[i.definition_ref]).find(p => p.id === sourcePort);
        if (!source)
            throw Error('UNKNOWN_PORT · 请选择当前积木的端口');
        const goal = WTrack.endpoint(s, target);
        const candidates = orientations().filter(q => WGeo.dot(WTrack.rotate(source.normal, q), goal.normal) < -0.995);
        candidates.sort((a, b) => Math.abs(b.reduce((sum, v, k) => sum + v * i.quaternion_xyzw[k], 0)) - Math.abs(a.reduce((sum, v, k) => sum + v * i.quaternion_xyzw[k], 0)));
        for (const q of candidates) {
            const p = WTrack.integerMillimeters(WGeo.sub(goal.position_m, WTrack.rotate(source.position_m, q)));
            const h = halfExtents(s.definitions[i.definition_ref], q), box = { min: WGeo.sub(p, h), max: WGeo.add(p, h) };
            if (box.min[2] < -0.0001 || s.instances.some(other => other.id !== i.id && boxesIntersect(box, boxOf(s, other))))
                continue;
            if (Math.hypot(...WGeo.sub(WGeo.add(p, WTrack.rotate(source.position_m, q)), goal.position_m)) <= 0.0025)
                return { position_m: p, quaternion_xyzw: q };
        }
        throw Error('NO_FLAT_PORT_MATCH · 此端口无法在平放、整数毫米且无实体重叠的条件下对齐');
    }
    export function layers(s:Scheme):Layer[] {
        const groups = new Map<number,Layer>();
        for (const i of s.instances) {
            const b = boxOf(s, i), bottom = Math.round(b.min[2] * 1000), top = Math.round(b.max[2] * 1000);
            const group = groups.get(bottom) || { bottom_mm: bottom, top_mm: top, ids: [] };
            group.top_mm = Math.max(group.top_mm, top);
            group.ids.push(i.id);
            groups.set(bottom, group);
        }
        return [...groups.values()].sort((a, b) => a.bottom_mm - b.bottom_mm);
    }
    export function structuralIssues(s:Scheme):string[] {
        const issues:string[] = [];
        for (const i of s.instances) {
            if (!orthogonal(i.quaternion_xyzw))
                issues.push(i.id + '：积木尚未平放');
            if (i.position_m.some(v => Math.abs(v * 1000 - Math.round(v * 1000)) > 1e-6))
                issues.push(i.id + '：位置需使用整数毫米');
            const b = boxOf(s, i);
            if (b.min[2] < -0.00025)
                issues.push(i.id + '：积木穿过地面');
        }
        const checked = WTrack.check(s);
        issues.push(...checked.issues.filter(v => v.includes('包围盒重叠')));
        return issues;
    }
    export function simulationReady(s:Scheme):{ready:boolean;reason:string} {
        try {
            WTrack.validate(s);
            if (!s.instances.length)
                return { ready: false, reason: '请先加入积木' };
            if (!s.start)
                return { ready: false, reason: '请选择滚珠释放端口' };
            WTrack.endpoint(s, s.start);
            if (s.instances.length > 100)
                return { ready: false, reason: '单次物理仿真最多 100 块积木' };
            return { ready: true, reason: '' };
        }
        catch (e) {
            return { ready: false, reason: e instanceof Error ? e.message : String(e) };
        }
    }
}
