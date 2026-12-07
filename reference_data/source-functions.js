const SCORE_POINT_MAPPING_FIXED = {
    '0_22_24': 1,
    '24_22_0': 5,
    '0_22_-24': 3,
    '-24_22_0': 2,
    '0_24_22': 1,
    '22_24_0': 5,
    '0_24_-22': 3,
    '-22_24_0': 2,
    '0_24_0': 4,
    '0_0_24': 6,
    '0_0_-24': 7,
    '-24_0_0': 8,
    '24_0_0': 9,
    '0_-22_24': 10,
    '0_-24_22': 10,
    '24_-12_0': 11,
    '0_-12_-24': 14,
    '-24_-12_0': 12,
    '0_-12_24': 13,
    '24_-22_0': 50,
    '22_-24_0': 50,
    '0_-22_-24': 30,
    '0_-24_-22': 30,
    '-24_-22_0': 20,
    '-22_-24_0': 20,
    '0_-24_0': 40,
    '-22_0_24': 100,
    '-24_0_22': 100,
    '22_0_24': 400,
    '24_0_22': 400,
    '22_0_-24': 300,
    '24_0_-22': 300,
    '-22_0_-24': 200,
    '-24_0_-22': 200,
    '-24_12_0': 202,
    '0_12_24': 303,
    '24_12_0': 101,
    '0_12_-24': 404,
    '0_-24_-12': 1000,
    '24_0_-12': 2000,
    '0_24_-12': 3000,
    '-24_0_-12': 4000,
    '24_0_12': 20000,
    '0_24_12': 30000,
    '-24_0_12': 40000,
    '0_-24_12': 10000,
    '12_24_0': 2000000,
    '12_0_-24': 1000000,
    '12_-24_0': 4000000,
    '12_0_24': 3000000,
    '-12_0_-24': 100000,
    '-12_-24_0': 400000,
    '-12_0_24': 300000,
    '-12_24_0': 200000
};
const CUSTOM64_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const BASE64_ALPHABET = CUSTOM64_ALPHABET;
const FIXED_ENCODE_LEN = 3;
const BITS_PER_INDEX = 8n;
function encodePipe64ByIndices(startIndex, endIndex) {
    const big = (BigInt(startIndex) << BITS_PER_INDEX) | BigInt(endIndex);
    let n = big;
    const chars = [];
    while (n > 0n) {
        const rem = Number(n & 63n);
        chars.push(BASE64_ALPHABET[rem]);
        n = n >> 6n;
    }
    if (chars.length === 0)
        chars.push(BASE64_ALPHABET[0]);
    const s = chars.join('');
    return s.padEnd(FIXED_ENCODE_LEN, BASE64_ALPHABET[0]);
}
function decodePipe64ToIndices(encoded) {
    let n = 0n;
    let shift = 0n;
    for (let i = 0; i < encoded.length; i++) {
        const ch = encoded[i];
        const idx = CUSTOM64_ALPHABET.indexOf(ch);
        if (idx === -1)
            continue;
        n += (BigInt(idx) << shift);
        shift += 6n;
    }
    const mask = (1n << BITS_PER_INDEX) - 1n;
    const endIndex = Number(n & mask);
    const startIndex = Number((n >> BITS_PER_INDEX) & mask);
    return { startIndex, endIndex };
}
function generateHalfSelectablePoints() {
    for (const p of selectablePoints) {
        scene.remove(p.marker);
    }
    selectablePoints = [];
    const baseY = -24;
    const topY = 0;
    const coords = [0, 12, 22, -12, -22];
    const facePoints = [];
    for (let xi of coords) {
        for (let zi of coords) {
            if (Math.abs(xi) === 22 && Math.abs(zi) === 22)
                continue;
            facePoints.push([xi, zi]);
        }
    }
    for (const [x, z] of facePoints) {
        const pos = new THREE.Vector3(x, baseY, z);
        const marker = showBezierPointMarker(pos, 0x00ffff);
        let pipeNormal = new THREE.Vector3(0, 1, 0);
        selectablePoints.push({
            position: pos,
            normal: pipeNormal,
            marker: marker
        });
    }
    for (const [x, z] of facePoints) {
        const pos = new THREE.Vector3(x, topY, z);
        const marker = showBezierPointMarker(pos, 0x00ffff);
        let pipeNormal = new THREE.Vector3(0, -1, 0);
        selectablePoints.push({
            position: pos,
            normal: pipeNormal,
            marker: marker
        });
    }
    const xs = [12, 0, -12];
    const ys = [-22, -12, -2];
    for (const x of xs) {
        for (const y of ys) {
            const pos = new THREE.Vector3(x, y, 24);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(0, 0, -1),
                marker: marker
            });
        }
    }
    for (const x of [22, -22]) {
        const y = -12;
        const pos = new THREE.Vector3(x, y, 24);
        const marker = showBezierPointMarker(pos, 0x00ffff);
        selectablePoints.push({
            position: pos,
            normal: new THREE.Vector3(0, 0, -1),
            marker: marker
        });
    }
    for (const x of xs) {
        for (const y of ys) {
            const pos = new THREE.Vector3(x, y, -24);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(0, 0, 1),
                marker: marker
            });
        }
    }
    for (const x of [22, -22]) {
        const y = -12;
        const pos = new THREE.Vector3(x, y, -24);
        const marker = showBezierPointMarker(pos, 0x00ffff);
        selectablePoints.push({
            position: pos,
            normal: new THREE.Vector3(0, 0, 1),
            marker: marker
        });
    }
    for (const z of xs) {
        for (const y of ys) {
            const pos = new THREE.Vector3(24, y, z);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(-1, 0, 0),
                marker: marker
            });
        }
    }
    for (const z of [22, -22]) {
        const y = -12;
        const pos = new THREE.Vector3(24, y, z);
        const marker = showBezierPointMarker(pos, 0x00ffff);
        selectablePoints.push({
            position: pos,
            normal: new THREE.Vector3(-1, 0, 0),
            marker: marker
        });
    }
    for (const z of xs) {
        for (const y of ys) {
            const pos = new THREE.Vector3(-24, y, z);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(1, 0, 0),
                marker: marker
            });
        }
    }
    for (const z of [22, -22]) {
        const y = -12;
        const pos = new THREE.Vector3(-24, y, z);
        const marker = showBezierPointMarker(pos, 0x00ffff);
        selectablePoints.push({
            position: pos,
            normal: new THREE.Vector3(1, 0, 0),
            marker: marker
        });
    }
}
function generate34SelectablePoints() {
    for (const p of selectablePoints) {
        scene.remove(p.marker);
    }
    selectablePoints = [];
    const baseY = -24;
    const topY = 12;
    const coords = [0, 12, 22, -12, -22];
    const facePoints = [];
    for (let xi of coords) {
        for (let zi of coords) {
            if (Math.abs(xi) === 22 && Math.abs(zi) === 22)
                continue;
            facePoints.push([xi, zi]);
        }
    }
    for (const [x, z] of facePoints) {
        const pos = new THREE.Vector3(x, baseY, z);
        const marker = showBezierPointMarker(pos, 0x00ffff);
        let pipeNormal = new THREE.Vector3(0, 1, 0);
        selectablePoints.push({
            position: pos,
            normal: pipeNormal,
            marker: marker
        });
    }
    for (const [x, z] of facePoints) {
        const pos = new THREE.Vector3(x, topY, z);
        const marker = showBezierPointMarker(pos, 0x00ffff);
        let pipeNormal = new THREE.Vector3(0, -1, 0);
        selectablePoints.push({
            position: pos,
            normal: pipeNormal,
            marker: marker
        });
    }
    const xs = [12, 0, -12];
    const ys = [-22, -12, 0, 10];
    for (const x of xs) {
        for (const y of ys) {
            const pos = new THREE.Vector3(x, y, 24);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(0, 0, -1),
                marker: marker
            });
        }
    }
    for (const x of [22, -22]) {
        for (const y of [-12, 0]) {
            const pos = new THREE.Vector3(x, y, 24);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(0, 0, -1),
                marker: marker
            });
        }
    }
    for (const x of xs) {
        for (const y of ys) {
            const pos = new THREE.Vector3(x, y, -24);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(0, 0, 1),
                marker: marker
            });
        }
    }
    for (const x of [22, -22]) {
        for (const y of [-12, 0]) {
            const pos = new THREE.Vector3(x, y, -24);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(0, 0, 1),
                marker: marker
            });
        }
    }
    for (const z of xs) {
        for (const y of ys) {
            const pos = new THREE.Vector3(24, y, z);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(-1, 0, 0),
                marker: marker
            });
        }
    }
    for (const z of [22, -22]) {
        for (const y of [-12, 0]) {
            const pos = new THREE.Vector3(24, y, z);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(-1, 0, 0),
                marker: marker
            });
        }
    }
    for (const z of xs) {
        for (const y of ys) {
            const pos = new THREE.Vector3(-24, y, z);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(1, 0, 0),
                marker: marker
            });
        }
    }
    for (const z of [22, -22]) {
        for (const y of [-12, 0]) {
            const pos = new THREE.Vector3(-24, y, z);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(1, 0, 0),
                marker: marker
            });
        }
    }
    const customPos2 = new THREE.Vector3(0, 1, 0);
    const customMarker2 = showBezierPointMarker(customPos2, 0x00ffff);
    selectablePoints.push({
        position: customPos2,
        normal: new THREE.Vector3(0, -1, 0),
        marker: customMarker2
    });
}
function generateSelectablePoints() {
    for (const p of selectablePoints) {
        scene.remove(p.marker);
    }
    selectablePoints = [];
    const baseY = -24;
    const topY = 24;
    const coords = [0, 12, 22, -12, -22];
    const facePoints = [];
    for (let xi of coords) {
        for (let zi of coords) {
            if (Math.abs(xi) === 22 && Math.abs(zi) === 22)
                continue;
            facePoints.push([xi, zi]);
        }
    }
    for (const [x, z] of facePoints) {
        const pos = new THREE.Vector3(x, baseY, z);
        const marker = showBezierPointMarker(pos, 0x00ffff);
        let pipeNormal = new THREE.Vector3(0, 1, 0);
        selectablePoints.push({
            position: pos,
            normal: pipeNormal,
            marker: marker
        });
    }
    for (const [x, z] of facePoints) {
        const pos = new THREE.Vector3(x, topY, z);
        const marker = showBezierPointMarker(pos, 0x00ffff);
        let pipeNormal = new THREE.Vector3(0, -1, 0);
        selectablePoints.push({
            position: pos,
            normal: pipeNormal,
            marker: marker
        });
    }
    const xs = [12, 0, -12];
    const ys = [-22, -12, 0, 12, 22];
    for (const x of xs) {
        for (const y of ys) {
            const pos = new THREE.Vector3(x, y, 24);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(0, 0, -1),
                marker: marker
            });
        }
    }
    for (const x of [22, -22]) {
        for (const y of [-12, 0, 12]) {
            const pos = new THREE.Vector3(x, y, 24);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(0, 0, -1),
                marker: marker
            });
        }
    }
    for (const x of xs) {
        for (const y of ys) {
            const pos = new THREE.Vector3(x, y, -24);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(0, 0, 1),
                marker: marker
            });
        }
    }
    for (const x of [22, -22]) {
        for (const y of [-12, 0, 12]) {
            const pos = new THREE.Vector3(x, y, -24);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(0, 0, 1),
                marker: marker
            });
        }
    }
    for (const z of xs) {
        for (const y of ys) {
            const pos = new THREE.Vector3(24, y, z);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(-1, 0, 0),
                marker: marker
            });
        }
    }
    for (const z of [22, -22]) {
        for (const y of [-12, 0, 12]) {
            const pos = new THREE.Vector3(24, y, z);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(-1, 0, 0),
                marker: marker
            });
        }
    }
    for (const z of xs) {
        for (const y of ys) {
            const pos = new THREE.Vector3(-24, y, z);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(1, 0, 0),
                marker: marker
            });
        }
    }
    for (const z of [22, -22]) {
        for (const y of [-12, 0, 12]) {
            const pos = new THREE.Vector3(-24, y, z);
            const marker = showBezierPointMarker(pos, 0x00ffff);
            selectablePoints.push({
                position: pos,
                normal: new THREE.Vector3(1, 0, 0),
                marker: marker
            });
        }
    }
    const customPos = new THREE.Vector3(0, 15, 0);
    const customMarker = showBezierPointMarker(customPos, 0x00ffff);
    selectablePoints.push({
        position: customPos,
        normal: new THREE.Vector3(0, -1, 0),
        marker: customMarker
    });
}
function getPointScoreByPosition(position) {
    const key = `${Math.round(position.x)}_${Math.round(position.y)}_${Math.round(position.z)}`;
    if (SCORE_POINT_MAPPING_FIXED[key] !== undefined)
        return SCORE_POINT_MAPPING_FIXED[key];
    let bestIdx = -1;
    let bestDist = Infinity;
    for (let i = 0; i < selectablePoints.length; i++) {
        const d = selectablePoints[i].position.distanceTo(position);
        if (d < bestDist) {
            bestDist = d;
            bestIdx = i;
        }
    }
    if (bestIdx !== -1 && bestDist <= 3.0) {
        const p = selectablePoints[bestIdx].position;
        const k = `${Math.round(p.x)}_${Math.round(p.y)}_${Math.round(p.z)}`;
        if (SCORE_POINT_MAPPING_FIXED[k] !== undefined)
            return SCORE_POINT_MAPPING_FIXED[k];
    }
    const tryKeys = new Set();
    const pushKey = (x, y, z) => tryKeys.add(`${Math.round(x)}_${Math.round(y)}_${Math.round(z)}`);
    const x = position.x, y = position.y, z = position.z;
    if (Math.abs(x) === 24)
        pushKey(Math.sign(x) * 22, y, z);
    if (Math.abs(y) === 24)
        pushKey(x, Math.sign(y) * 22, z);
    if (Math.abs(z) === 24)
        pushKey(x, y, Math.sign(z) * 22);
    if (Math.abs(y) === 12)
        pushKey(x, 10, z);
    if (Math.abs(y) === 24 && y < 0)
        pushKey(x, -22, z);
    if (Math.abs(y) === 0)
        pushKey(x, -2, z);
    if (Math.abs(y) === 24 && y < 0)
        pushKey(x, -22, z);
    for (const k of tryKeys) {
        if (SCORE_POINT_MAPPING_FIXED[k] !== undefined)
            return SCORE_POINT_MAPPING_FIXED[k];
    }
    return 0;
}
function rotateAroundYAxis(vector, angleDeg) {
    const angle = (angleDeg * Math.PI) / 180;
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    const x = vector.x * cos - vector.z * sin;
    const z = vector.x * sin + vector.z * cos;
    return new THREE.Vector3(x, vector.y, z);
}
function rotatePosition(position, faceUp, yRotation) {
    let rotated = position.clone();
    switch (faceUp) {
        case 0:
            break;
        case 1:
            rotated = new THREE.Vector3(rotated.x, -rotated.y, -rotated.z);
            break;
        case 2:
            rotated = new THREE.Vector3(-rotated.y, rotated.x, rotated.z);
            break;
        case 3:
            rotated = new THREE.Vector3(rotated.y, -rotated.x, rotated.z);
            break;
        case 4:
            rotated = new THREE.Vector3(rotated.x, rotated.z, -rotated.y);
            break;
        case 5:
            rotated = new THREE.Vector3(rotated.x, -rotated.z, rotated.y);
            break;
    }
    if (yRotation !== 0) {
        rotated = rotateAroundYAxis(rotated, yRotation);
    }
    return rotated;
}
function identifyPipeType(normalizedStartPos, normalizedEndPos) {
    const normalizeCoord = (pos) => {
        return {
            x: Math.round(pos.x),
            y: Math.round(pos.y),
            z: Math.round(pos.z)
        };
    };
    const start = normalizeCoord(normalizedStartPos);
    const end = normalizeCoord(normalizedEndPos);
    const createTypeChecker = (standardStart, standardEnd) => {
        const eq = (a, b) => a.x === b.x && a.y === b.y && a.z === b.z;
        const rotateRound = (vec, angleDeg) => {
            const r = rotateAroundYAxis(new THREE.Vector3(vec.x, vec.y, vec.z), angleDeg);
            return { x: Math.round(r.x), y: Math.round(r.y), z: Math.round(r.z) };
        };
        return (s, e) => {
            const angles = [0, 90, 180, 270];
            for (const ang of angles) {
                const rs = rotateRound(s, ang);
                const re = rotateRound(e, ang);
                const match1 = (rs.x === standardStart.x && rs.y === standardStart.y && rs.z === standardStart.z &&
                    re.x === standardEnd.x && re.y === standardEnd.y && re.z === standardEnd.z);
                const match2 = (rs.x === standardEnd.x && rs.y === standardEnd.y && rs.z === standardEnd.z &&
                    re.x === standardStart.x && re.y === standardStart.y && re.z === standardStart.z);
                if (match1 || match2)
                    return true;
            }
            if (eq(standardStart, standardEnd)) {
                const sR = { x: Math.round(s.x), y: Math.round(s.y), z: Math.round(s.z) };
                const eR = { x: Math.round(e.x), y: Math.round(e.y), z: Math.round(e.z) };
                if (eq(sR, standardStart) && eq(eR, standardStart))
                    return true;
                const dx = s.x - e.x, dy = s.y - e.y, dz = s.z - e.z;
                if (Math.abs(dx) < 1 && Math.abs(dy) < 1 && Math.abs(dz) < 1) {
                    const mid = { x: Math.round((s.x + e.x) / 2), y: Math.round((s.y + e.y) / 2), z: Math.round((s.z + e.z) / 2) };
                    if (eq(mid, standardStart))
                        return true;
                }
            }
            return false;
        };
    };
    const typeCheckers = [
        { code: '000', checker: createTypeChecker({ x: 0, y: 24, z: 0 }, { x: 0, y: 0, z: 24 }) },
        { code: '001', checker: createTypeChecker({ x: -24, y: 24, z: 0 }, { x: 0, y: 24, z: 24 }) },
        { code: '010', checker: createTypeChecker({ x: 0, y: 24, z: 24 }, { x: 0, y: 24, z: -24 }) },
        { code: '011', checker: createTypeChecker({ x: 0, y: 0, z: 24 }, { x: 0, y: 0, z: -24 }) },
        { code: '100', checker: createTypeChecker({ x: 0, y: 0, z: -24 }, { x: 24, y: -12, z: 0 }) },
        { code: '101', checker: createTypeChecker({ x: 0, y: 0, z: 24 }, { x: 24, y: -12, z: 0 }) },
        { code: '110', checker: createTypeChecker({ x: 24, y: -12, z: 0 }, { x: 0, y: 24, z: 0 }) },
        {
            code: '111',
            checker: (s, e) => {
                return (s.x === 0 && s.y === 24 && s.z === 0 && e.x === 0 && e.y === 24 && e.z === 0);
            }
        }
    ];
    for (const typeChecker of typeCheckers) {
        if (typeChecker.checker(start, end)) {
            return typeChecker.code;
        }
    }
    return '000';
}
function findPipeNormalizedOrientation(startPos, endPos) {
    let minScore = Infinity;
    let bestRotation = null;
    const faces = ['+Y', '-Y'];
    const yRotations = [0, 90, 180, 270];
    for (let faceUp = 0; faceUp < 2; faceUp++) {
        for (let yRot = 0; yRot < 4; yRot++) {
            const angleDeg = yRotations[yRot];
            const rotatedStart = rotatePosition(startPos, faceUp, angleDeg);
            const rotatedEnd = rotatePosition(endPos, faceUp, angleDeg);
            const startScore = getPointScoreByPosition(rotatedStart);
            const endScore = getPointScoreByPosition(rotatedEnd);
            const score = startScore + endScore;
            if (score < minScore) {
                minScore = score;
                bestRotation = {
                    faceUp: faces[faceUp],
                    yRotation: angleDeg,
                    score: score,
                    faceIndex: faceUp,
                    yRotIndex: yRot
                };
            }
            else if (score === minScore && bestRotation) {
                try {
                    const currType = identifyPipeType(rotatedStart, rotatedEnd);
                    const prevRotStart = rotatePosition(startPos, bestRotation.faceIndex, bestRotation.yRotation);
                    const prevRotEnd = rotatePosition(endPos, bestRotation.faceIndex, bestRotation.yRotation);
                    const prevType = identifyPipeType(prevRotStart, prevRotEnd);
                    if (currType === '010' && prevType !== '010') {
                        bestRotation = {
                            faceUp: faces[faceUp],
                            yRotation: angleDeg,
                            score: score,
                            faceIndex: faceUp,
                            yRotIndex: yRot
                        };
                    }
                    else if (currType === '010' && prevType === '010') {
                        const currXsZero = (Math.round(rotatedStart.x) === 0 && Math.round(rotatedEnd.x) === 0);
                        const prevXsZero = (Math.round(prevRotStart.x) === 0 && Math.round(prevRotEnd.x) === 0);
                        if (currXsZero && !prevXsZero) {
                            bestRotation = {
                                faceUp: faces[faceUp],
                                yRotation: angleDeg,
                                score: score,
                                faceIndex: faceUp,
                                yRotIndex: yRot
                            };
                        }
                    }
                }
                catch (e) {
                    console.warn('轨道类型优先判定时出错：', e);
                }
            }
        }
    }
    return bestRotation;
}
function generatePipeBinaryCode(pipeIndex) {
    if (!generatedPipesMeta || !generatedPipesMeta[pipeIndex]) {
        return null;
    }
    const meta = generatedPipesMeta[pipeIndex];
    const parseKeyToPosition = (key) => {
        const parts = key.split('_');
        if (parts.length === 3) {
            return new THREE.Vector3(parseFloat(parts[0]), parseFloat(parts[1]), parseFloat(parts[2]));
        }
        return null;
    };
    const startPos = parseKeyToPosition(meta.startKey);
    const endPos = parseKeyToPosition(meta.endKey);
    if (!startPos || !endPos) {
        return null;
    }
    if (generatedPipesMeta && generatedPipesMeta[pipeIndex] && generatedPipesMeta[pipeIndex].singlePoint) {
        const faceBit = (startPos.y >= 0) ? '0' : '1';
        const yRotBits = '00';
        const positionCode = faceBit + yRotBits;
        const typeCode = '111';
        const binaryCode = positionCode + typeCode;
        const normalized = { faceUp: faceBit === '0' ? '+Y' : '-Y', yRotation: 0, score: 0, faceIndex: faceBit === '0' ? 0 : 1, yRotIndex: 0 };
        return {
            code: binaryCode,
            positionCode: positionCode,
            typeCode: typeCode,
            normalized: normalized,
            pipeType: typeCode
        };
    }
    const normalized = findPipeNormalizedOrientation(startPos, endPos);
    if (!normalized) {
        return null;
    }
    const normalizedStart = rotatePosition(startPos, normalized.faceIndex, normalized.yRotation);
    const normalizedEnd = rotatePosition(endPos, normalized.faceIndex, normalized.yRotation);
    const pipeType = identifyPipeType(normalizedStart, normalizedEnd);
    const faceBit = normalized.faceIndex === 0 ? '0' : '1';
    let yRotBits = '';
    switch (normalized.yRotation) {
        case 0:
            yRotBits = '00';
            break;
        case 90:
            yRotBits = '01';
            break;
        case 180:
            yRotBits = '10';
            break;
        case 270:
            yRotBits = '11';
            break;
        default: yRotBits = '00';
    }
    const positionCode = faceBit + yRotBits;
    const typeCode = pipeType;
    const binaryCode = positionCode + typeCode;
    return {
        code: binaryCode,
        positionCode: positionCode,
        typeCode: typeCode,
        normalized: normalized,
        pipeType: pipeType
    };
}
function snapOutwardIfEdge(srcVec) {
    const tol = 0.1;
    const v = srcVec.clone();
    if (currentMode === 'full') {
        if (Math.abs(Math.abs(v.x) - 22) < tol)
            v.x = Math.sign(v.x) * 24;
        if (Math.abs(Math.abs(v.y) - 22) < tol)
            v.y = Math.sign(v.y) * 24;
        if (Math.abs(Math.abs(v.z) - 22) < tol)
            v.z = Math.sign(v.z) * 24;
    }
    else if (currentMode === 'threequater') {
        if (Math.abs(v.y - 10) < tol)
            v.y = 12;
        if (Math.abs(v.y + 22) < tol)
            v.y = -24;
        if (Math.abs(Math.abs(v.x) - 22) < tol)
            v.x = Math.sign(v.x) * 24;
        if (Math.abs(Math.abs(v.z) - 22) < tol)
            v.z = Math.sign(v.z) * 24;
    }
    else if (currentMode === 'half') {
        if (Math.abs(v.y + 2) < tol)
            v.y = 0;
        if (Math.abs(v.y + 22) < tol)
            v.y = -24;
        if (Math.abs(Math.abs(v.x) - 22) < tol)
            v.x = Math.sign(v.x) * 24;
        if (Math.abs(Math.abs(v.z) - 22) < tol)
            v.z = Math.sign(v.z) * 24;
    }
    return v;
}
function normalFromPreSnapSurface(prePos, fallbackNormal) {
    const near = (v, t, tol = 0.15) => Math.abs(v - t) < tol;
    const candidates = [];
    if (near(prePos.x, -24))
        candidates.push(new THREE.Vector3(1, 0, 0));
    if (near(prePos.x, 24))
        candidates.push(new THREE.Vector3(-1, 0, 0));
    if (near(prePos.y, -24))
        candidates.push(new THREE.Vector3(0, 1, 0));
    if (near(prePos.y, 24))
        candidates.push(new THREE.Vector3(0, -1, 0));
    if (near(prePos.z, -24))
        candidates.push(new THREE.Vector3(0, 0, 1));
    if (near(prePos.z, 24))
        candidates.push(new THREE.Vector3(0, 0, -1));
    if (candidates.length === 0) {
        return (fallbackNormal && fallbackNormal.isVector3) ? fallbackNormal.clone() : new THREE.Vector3(0, 1, 0);
    }
    if (candidates.length === 1)
        return candidates[0];
    const base = (fallbackNormal && fallbackNormal.isVector3) ? fallbackNormal.clone().normalize() : new THREE.Vector3(0, 1, 0);
    let best = candidates[0];
    let bestDot = -Infinity;
    for (const c of candidates) {
        const d = base.dot(c.clone().normalize());
        if (d > bestDot) {
            bestDot = d;
            best = c;
        }
    }
    return best;
}
function updateMarkerVisibilityAfterFirstSelection() {
    if (bezierPoints.length !== 1)
        return;
    const firstPoint = bezierPoints[0].displayPosition ? bezierPoints[0].displayPosition : bezierPoints[0].position;
    const firstNormal = bezierPoints[0].normal;
    let topY = 24;
    let topY2 = 22;
    let topY3 = 12;
    if (currentMode === 'half') {
        topY = 0;
        topY2 = -2;
        topY3 = -12;
    }
    else if (currentMode === 'threequater') {
        topY = 12;
        topY2 = 10;
        topY3 = 0;
    }
    const approxEq = (p, x, y, z, tol = 0.2) => Math.abs(p.x - x) < tol && Math.abs(p.y - y) < tol && Math.abs(p.z - z) < tol;
    let specialModeActive = false;
    let whitelist = [];
    if (currentMode === 'full' && approxEq(firstPoint, 0, 15, 0)) {
        specialModeActive = true;
        whitelist = [
            new THREE.Vector3(0, 0, 24), new THREE.Vector3(0, 0, -24), new THREE.Vector3(-24, 0, 0), new THREE.Vector3(24, 0, 0),
            new THREE.Vector3(0, -12, 24), new THREE.Vector3(0, -12, -24), new THREE.Vector3(-24, -12, 0), new THREE.Vector3(24, -12, 0)
        ];
    }
    if (currentMode === 'threequater' && approxEq(firstPoint, 0, 1, 0)) {
        specialModeActive = true;
        whitelist = [
            new THREE.Vector3(0, -12, 24), new THREE.Vector3(0, -12, -24), new THREE.Vector3(-24, -12, 0), new THREE.Vector3(24, -12, 0)
        ];
    }
    selectablePoints.forEach(p => {
        if (p.marker.material.color.getHex() === 0xff0000) {
            p.marker.visible = true;
            return;
        }
        if (specialModeActive) {
            if (approxEq(p.position, firstPoint.x, firstPoint.y, firstPoint.z)) {
                p.marker.visible = true;
                return;
            }
            let allowed = false;
            for (const w of whitelist) {
                if (p.position.distanceTo(w) < 0.5) {
                    allowed = true;
                    break;
                }
            }
            p.marker.visible = allowed;
            return;
        }
        const pos = p.position;
        const normal = p.normal;
        if ((Math.abs(firstPoint.x - 22) < 0.1 && Math.abs(pos.x - 22) < 0.1) || (Math.abs(firstPoint.x + 22) < 0.1 && Math.abs(pos.x + 22) < 0.1)) {
            if (firstPoint.distanceTo(pos) <= 13) {
                p.marker.visible = false;
                return;
            }
            p.marker.visible = true;
            return;
        }
        if ((Math.abs(firstPoint.y + 22) < 0.1 && Math.abs(pos.y + 22) < 0.1) || (Math.abs(firstPoint.y - topY2) < 0.1 && Math.abs(pos.y - topY2) < 0.1)) {
            if (firstPoint.distanceTo(pos) <= 13) {
                p.marker.visible = false;
                return;
            }
            p.marker.visible = true;
            return;
        }
        if ((Math.abs(firstPoint.z - 22) < 0.1 && Math.abs(pos.z - 22) < 0.1) || (Math.abs(firstPoint.z + 22) < 0.1 && Math.abs(pos.z + 22) < 0.1)) {
            if (firstPoint.distanceTo(pos) <= 13) {
                p.marker.visible = false;
                return;
            }
            p.marker.visible = true;
            return;
        }
        if ((Math.abs(firstPoint.x - 22) < 0.1) && (Math.abs(pos.x - 12) < 0.1)) {
            p.marker.visible = false;
            return;
        }
        if ((Math.abs(firstPoint.x + 22) < 0.1) && (Math.abs(pos.x + 12) < 0.1)) {
            p.marker.visible = false;
            return;
        }
        if ((Math.abs(firstPoint.y - topY2) < 0.1) && (Math.abs(pos.y - topY3) < 0.1)) {
            p.marker.visible = false;
            return;
        }
        if ((Math.abs(firstPoint.y + 22) < 0.1) && (Math.abs(pos.y + 12) < 0.1)) {
            p.marker.visible = false;
            return;
        }
        if ((Math.abs(firstPoint.z - 22) < 0.1) && (Math.abs(pos.z - 12) < 0.1)) {
            p.marker.visible = false;
            return;
        }
        if ((Math.abs(firstPoint.z + 22) < 0.1) && (Math.abs(pos.z + 12) < 0.1)) {
            p.marker.visible = false;
            return;
        }
        if (Math.abs(firstPoint.x + 24) < 0.1 && (Math.abs(firstPoint.z - 22) < 0.1 || Math.abs(firstPoint.z + 22) < 0.1 || Math.abs(firstPoint.y + 22) < 0.1 || Math.abs(firstPoint.y - topY2) < 0.1)) {
            if (Math.abs(pos.x - 22) < 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.x - 24) < 0.1 && (Math.abs(firstPoint.z - 22) < 0.1 || Math.abs(firstPoint.z + 22) < 0.1 || Math.abs(firstPoint.y + 22) < 0.1 || Math.abs(firstPoint.y - topY2) < 0.1)) {
            if (Math.abs(pos.x + 22) < 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.y - topY) < 0.1 && (Math.abs(firstPoint.x - 22) < 0.1 || Math.abs(firstPoint.x + 22) < 0.1 || Math.abs(firstPoint.z - 22) < 0.1 || Math.abs(firstPoint.z + 22) < 0.1)) {
            if (Math.abs(pos.y + 22) < 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.y + 24) < 0.1 && (Math.abs(firstPoint.x - 22) < 0.1 || Math.abs(firstPoint.x + 22) < 0.1 || Math.abs(firstPoint.z - 22) < 0.1 || Math.abs(firstPoint.z + 22) < 0.1)) {
            if (Math.abs(pos.y - topY2) < 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.z - 24) < 0.1 && (Math.abs(firstPoint.x - 22) < 0.1 || Math.abs(firstPoint.x + 22) < 0.1 || Math.abs(firstPoint.y + 22) < 0.1 || Math.abs(firstPoint.y - topY2) < 0.1)) {
            if (Math.abs(pos.z + 22) < 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.z + 24) < 0.1 && (Math.abs(firstPoint.x - 22) < 0.1 || Math.abs(firstPoint.x + 22) < 0.1 || Math.abs(firstPoint.y + 22) < 0.1 || Math.abs(firstPoint.y - topY2) < 0.1)) {
            if (Math.abs(pos.z - 22) < 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        const normalDot = firstNormal.clone().normalize().dot(normal.clone().normalize());
        const isSamePlane = Math.abs(normalDot - 1) < 0.001;
        if (isSamePlane) {
            const dist = firstPoint.distanceTo(pos);
            if (dist < 23) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.y + 24) < 0.1 && (Math.abs(pos.y + 22) < 0.1 || Math.abs(pos.x - 22) < 0.1 || Math.abs(pos.x + 22) < 0.1 || Math.abs(pos.z - 22) < 0.1 || Math.abs(pos.z + 22) < 0.1)) {
            p.marker.visible = false;
            return;
        }
        if (Math.abs(firstPoint.y - topY) < 0.1 && (Math.abs(pos.y - topY2) < 0.1 || Math.abs(pos.x - 22) < 0.1 || Math.abs(pos.x + 22) < 0.1 || Math.abs(pos.z - 22) < 0.1 || Math.abs(pos.z + 22) < 0.1)) {
            p.marker.visible = false;
            return;
        }
        if (Math.abs(firstPoint.z - 24) < 0.1 && (Math.abs(pos.z - 22) < 0.1 || Math.abs(pos.x - 22) < 0.1 || Math.abs(pos.x + 22) < 0.1 || Math.abs(pos.y + 22) < 0.1 || Math.abs(pos.y - topY2) < 0.1)) {
            p.marker.visible = false;
            return;
        }
        if (Math.abs(firstPoint.z + 24) < 0.1 && (Math.abs(pos.z + 22) < 0.1 || Math.abs(pos.x - 22) < 0.1 || Math.abs(pos.x + 22) < 0.1 || Math.abs(pos.y + 22) < 0.1 || Math.abs(pos.y - topY2) < 0.1)) {
            p.marker.visible = false;
            return;
        }
        if (Math.abs(firstPoint.x - 24) < 0.1 && (Math.abs(pos.x - 22) < 0.1 || Math.abs(pos.z - 22) < 0.1 || Math.abs(pos.z + 22) < 0.1 || Math.abs(pos.y + 22) < 0.1 || Math.abs(pos.y - topY2) < 0.1)) {
            p.marker.visible = false;
            return;
        }
        if (Math.abs(firstPoint.x + 24) < 0.1 && (Math.abs(pos.x + 22) < 0.1 || Math.abs(pos.z - 22) < 0.1 || Math.abs(pos.z + 22) < 0.1 || Math.abs(pos.y + 22) < 0.1 || Math.abs(pos.y - topY2) < 0.1)) {
            p.marker.visible = false;
            return;
        }
        if (Math.abs(firstPoint.y + 22) < 0.1 && (Math.abs(pos.y + 24) < 0.1 || Math.abs(pos.y + 12) < 0.1 || Math.abs(pos.z + 22) < 0.1)) {
            p.marker.visible = false;
            return;
        }
        if (Math.abs(firstPoint.y - topY2) < 0.1 && Math.abs(pos.y - topY) < 0.1) {
            p.marker.visible = false;
            return;
        }
        if (Math.abs(firstPoint.z - 22) < 0.1 && Math.abs(pos.z - 24) < 0.1) {
            p.marker.visible = false;
            return;
        }
        if (Math.abs(firstPoint.z + 22) < 0.1 && Math.abs(pos.z + 24) < 0.1) {
            p.marker.visible = false;
            return;
        }
        if (Math.abs(firstPoint.x - 22) < 0.1 && Math.abs(pos.x - 24) < 0.1) {
            p.marker.visible = false;
            return;
        }
        if (Math.abs(firstPoint.x + 22) < 0.1 && Math.abs(pos.x + 24) < 0.1) {
            p.marker.visible = false;
            return;
        }
        if (Math.abs(firstPoint.z - 22) < 0.1 && Math.abs(firstPoint.y - topY) < 0.1) {
            if (Math.abs(pos.y - topY) < 0.1 && Math.abs(pos.z - 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.z - 22) < 0.1 && Math.abs(firstPoint.y + 24) < 0.1) {
            if (Math.abs(pos.y + 24) < 0.1 && Math.abs(pos.z - 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.z - 22) < 0.1 && Math.abs(firstPoint.x + 24) < 0.1) {
            if (Math.abs(pos.x + 24) < 0.1 && Math.abs(pos.z - 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.z - 22) < 0.1 && Math.abs(firstPoint.x - 24) < 0.1) {
            if (Math.abs(pos.x - 24) < 0.1 && Math.abs(pos.z - 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.z + 22) < 0.1 && Math.abs(firstPoint.y - topY) < 0.1) {
            if (Math.abs(pos.y - topY) < 0.1 && Math.abs(pos.z + 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.z + 22) < 0.1 && Math.abs(firstPoint.y + 24) < 0.1) {
            if (Math.abs(pos.y + 24) < 0.1 && Math.abs(pos.z + 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.z + 22) < 0.1 && Math.abs(firstPoint.x + 24) < 0.1) {
            if (Math.abs(pos.x + 24) < 0.1 && Math.abs(pos.z + 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.z + 22) < 0.1 && Math.abs(firstPoint.x - 24) < 0.1) {
            if (Math.abs(pos.x - 24) < 0.1 && Math.abs(pos.z + 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.x - 22) < 0.1 && Math.abs(firstPoint.y - topY) < 0.1) {
            if (Math.abs(pos.y - topY) < 0.1 && Math.abs(pos.x - 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.x - 22) < 0.1 && Math.abs(firstPoint.y + 24) < 0.1) {
            if (Math.abs(pos.y + 24) < 0.1 && Math.abs(pos.x - 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.x - 22) < 0.1 && Math.abs(firstPoint.z - 24) < 0.1) {
            if (Math.abs(pos.z - 24) < 0.1 && Math.abs(pos.x - 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.x - 22) < 0.1 && Math.abs(firstPoint.z + 24) < 0.1) {
            if (Math.abs(pos.z + 24) < 0.1 && Math.abs(pos.x - 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.x + 22) < 0.1 && Math.abs(firstPoint.y - topY) < 0.1) {
            if (Math.abs(pos.y - topY) < 0.1 && Math.abs(pos.x + 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.x + 22) < 0.1 && Math.abs(firstPoint.y + 24) < 0.1) {
            if (Math.abs(pos.y + 24) < 0.1 && Math.abs(pos.x + 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.x + 22) < 0.1 && Math.abs(firstPoint.z - 24) < 0.1) {
            if (Math.abs(pos.z - 24) < 0.1 && Math.abs(pos.x + 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.x + 22) < 0.1 && Math.abs(firstPoint.z + 24) < 0.1) {
            if (Math.abs(pos.z + 24) < 0.1 && Math.abs(pos.x + 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.y + 22) < 0.1 && Math.abs(firstPoint.x - 24) < 0.1) {
            if (Math.abs(pos.x - 24) < 0.1 && Math.abs(pos.y + 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.y + 22) < 0.1 && Math.abs(firstPoint.x + 24) < 0.1) {
            if (Math.abs(pos.x + 24) < 0.1 && Math.abs(pos.y + 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.y + 22) < 0.1 && Math.abs(firstPoint.z - 24) < 0.1) {
            if (Math.abs(pos.z - 24) < 0.1 && Math.abs(pos.y + 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.y + 22) < 0.1 && Math.abs(firstPoint.z + 24) < 0.1) {
            if (Math.abs(pos.z + 24) < 0.1 && Math.abs(pos.y + 22) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.y - topY2) < 0.1 && Math.abs(firstPoint.x - 24) < 0.1) {
            if (Math.abs(pos.x - 24) < 0.1 && Math.abs(pos.y - topY2) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.y - topY2) < 0.1 && Math.abs(firstPoint.x + 24) < 0.1) {
            if (Math.abs(pos.x + 24) < 0.1 && Math.abs(pos.y - topY2) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.y - topY2) < 0.1 && Math.abs(firstPoint.z - 24) < 0.1) {
            if (Math.abs(pos.z - 24) < 0.1 && Math.abs(pos.y - topY2) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        if (Math.abs(firstPoint.y - topY2) < 0.1 && Math.abs(firstPoint.z + 24) < 0.1) {
            if (Math.abs(pos.z + 24) < 0.1 && Math.abs(pos.y - topY2) > 0.1) {
                p.marker.visible = false;
                return;
            }
        }
        p.marker.visible = true;
    });
}
