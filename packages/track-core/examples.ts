namespace WTrack {
    function catalogDefinition(id:string):Definition { return { kind: 'catalog', model_id: id, model_sha256: WTrack.model(id).sha256 }; }
    function add(s:Scheme, id:string, modelId:string, mm:number[], q:Q = WTrack.identity()) {
        s.definitions[modelId] ||= catalogDefinition(modelId);
        s.instances.push({ id, definition_ref: modelId, position_m: mm.map(v => v / 1000) as V, quaternion_xyzw: q });
        s.build_order.push(id);
    }
    export function preset(count = 3, initialSpeed = 0.26) {
        const s = WTrack.blank();
        s.name = count + ' 块平放直轨';
        s.category = 'straight';
        s.ball.initial_speed_mps = initialSpeed;

        for (let n = 0; n < count; n++)
            add(s, 'b' + (n + 1), 'edited/2', [n * 48 - Math.floor(count / 2) * 48, 0, 24]);
        s.start = { instance_id: 'b1', port_id: 'x-:2' };
        s.finish = { instance_id: 'b' + count, port_id: 'x+:2' };
        s.connections = WTrack.check(s).connections;
        return s;
    }
    export function curvePreset() {
        const s = WTrack.blank();
        s.name = '五块平放转弯轨道';
        s.category = 'curve';
        s.ball.initial_speed_mps = 0.40;
        const coords = [[96, 0, 24], [48, 0, 24], [0, 0, 24], [0, -48, 24], [0, -96, 24]];
        coords.forEach((p, n) => add(s, 'c' + (n + 1), n === 2 ? 'edited/5' : 'edited/2', p, n > 2 ? WTrack.axis(2, 90) : WTrack.identity()));
        s.start = { instance_id: 'c1', port_id: 'x+:2' };
        s.finish = { instance_id: 'c5', port_id: 'x-:2' };
        s.connections = WTrack.check(s).connections;
        return s;
    }
    export function bridgePreset() {
        const s = WTrack.blank();
        s.name = '双层支撑直轨';
        s.category = 'multilevel';
        s.ball.initial_speed_mps = 0.30;
        for (let n = 0; n < 3; n++)
            add(s, 'support' + (n + 1), 'base/base', [(n - 1) * 48, 0, 24]);
        for (let n = 0; n < 3; n++)
            add(s, 'upper' + (n + 1), 'edited/2', [(n - 1) * 48, 0, 72]);
        s.start = { instance_id: 'upper1', port_id: 'x-:2' };
        s.finish = { instance_id: 'upper3', port_id: 'x+:2' };
        s.connections = WTrack.check(s).connections;
        return s;
    }
    export function cascadePreset() {
        const s = WTrack.blank();
        s.name = '三层阶梯落差';
        s.category = 'multilevel';
        s.ball.initial_speed_mps = 0.28;
        add(s, 'support-a1', 'base/base', [-48, 0, 24]);
        add(s, 'support-a2', 'base/base', [-48, 0, 72]);
        add(s, 'support-b1', 'base/base', [0, 0, 24]);
        add(s, 'drop1', 'edited/2', [-48, 0, 120]);
        add(s, 'drop2', 'edited/2', [0, 0, 72]);
        add(s, 'drop3', 'edited/2', [48, 0, 24]);
        s.start = { instance_id: 'drop1', port_id: 'x-:2' };
        s.finish = { instance_id: 'drop3', port_id: 'x+:2' };
        s.connections = WTrack.check(s).connections;
        return s;
    }
    export function cascadeCrossPreset() {
        const s = cascadePreset();
        s.name = '三层阶梯与十字终点';

        add(s, 'extension', 'edited/2', [96, 0, 24]);
        add(s, 'destination', 'edited/31', [144, 0, 24]);
        s.finish = { instance_id: 'destination', port_id: 'x+:1' };
        s.connections = WTrack.check(s).connections;
        return s;
    }
    export function towerPreset() {
        const s = WTrack.blank();
        s.name = '五层竖直通孔';
        s.category = 'multilevel';
        s.ball.initial_speed_mps = 0;
        const code = WSource.numeric({ body: 'full', pairs: [[0, 21]] });
        s.definitions.shaft = { kind: 'code', geometry_code: code, rule_sha256: WSource.DATA.source_sha256 };
        for (let n = 0; n < 5; n++) {
            s.instances.push({ id: 'shaft' + (n + 1), definition_ref: 'shaft', position_m: [0, 0, (24 + n * 48) / 1000], quaternion_xyzw: WTrack.identity() });
            s.build_order.push('shaft' + (n + 1));
        }
        s.start = { instance_id: 'shaft5', port_id: 'pair-21:21' };
        s.finish = { instance_id: 'shaft1', port_id: 'pair-21:0' };
        s.connections = WTrack.check(s).connections;
        return s;
    }
    export function gapPreset() {
        const s = preset();
        s.name = '缺口自由落球';
        s.category = 'diagnostic';
        s.ball.initial_speed_mps = 0.26;
        s.instances = s.instances.filter(i => i.id !== 'b2');
        s.build_order = s.build_order.filter(id => id !== 'b2');
        s.connections = [];
        s.connections = WTrack.check(s).connections;
        return s;
    }
    export const EXAMPLES = [
        { id: 'flat-three', name: '三块平放直轨', description: '三块 48 mm 积木平放，给滚珠 0.26 m/s 初速度。', expected: 'reached', create: () => preset() },
        { id: 'flat-curve', name: '五块平放转弯轨道', description: '直轨与弯轨组合，转向积木旋转 90°，所有积木底面落地。', expected: 'reached', create: curvePreset },
        { id: 'two-level', name: '双层支撑直轨', description: '底层三块支撑，上层三块轨道；层底高 0 / 48 mm。', expected: 'reached', create: bridgePreset },
        { id: 'cascade', name: '三层阶梯落差', description: '三层实心支撑与轨道；滚珠越过开口后在重力作用下落到下一层。', expected: 'reached', create: cascadePreset },
        { id: 'cascade-cross', name: '三层阶梯与十字终点', description: '阶梯连接直轨和十字积木，滚珠从顶部槽滚入下行孔道，经侧孔继续下落。', expected: 'reached', create: cascadeCrossPreset },
        { id: 'tower-five', name: '五层竖直通孔', description: '五块参数化通孔积木竖直堆叠；滚珠从顶层零初速度释放。', expected: 'reached', create: towerPreset },
        { id: 'gap', name: '缺口自由落球', description: '移除中间积木，观察滚珠离轨、自由下落及地面接触。', expected: 'not_reached', create: gapPreset },
        { id: 'stationary', name: '水平零初速度', description: '轨道连通但没有初始推动，用于观察静止状态。', expected: 'not_reached', create: () => { const s = preset(3, 0); s.name = '水平零初速度'; s.category = 'diagnostic'; return s; } }
    ];
    export function example(id:string) {
        const info = WTrack.EXAMPLES.find(e => e.id === id);
        if (!info)
            throw Error('UNKNOWN_EXAMPLE · 示例不存在');
        const s = info.create();
        s.name = info.name;
        s.description = info.description;
        s.example_id = info.id;
        return WTrack.validate(s);
    }
}