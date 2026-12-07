export const DIRS = Object.freeze([
    Object.freeze({ x: 1, z: 0, name: 'right' }),
    Object.freeze({ x: 0, z: 1, name: 'down' }),
    Object.freeze({ x: -1, z: 0, name: 'left' }),
    Object.freeze({ x: 0, z: -1, name: 'up' })
]);

export function clamp(value, min, max) {
    return Math.max(min, Math.min(max, value));
}

export function oppositeDir(dir) {
    return ((Number(dir) || 0) + 2) % 4;
}

export function rotateDir(dir, quarterTurns) {
    const turns = ((Number(quarterTurns) || 0) % 4 + 4) % 4;
    return ((Number(dir) || 0) + turns) % 4;
}

export function dirFromName(name) {
    const index = DIRS.findIndex(item => item.name === String(name || '').toLowerCase());
    return index >= 0 ? index : null;
}

export function dirName(dir) {
    return DIRS[((Number(dir) || 0) % 4 + 4) % 4].name;
}

export function directionBetween(from, to) {
    if (!from || !to) return null;
    const dx = Number(to.col ?? to.x) - Number(from.col ?? from.x);
    const dz = Number(to.row ?? to.z ?? to.y) - Number(from.row ?? from.z ?? from.y);
    if (dx === 1 && dz === 0) return 0;
    if (dx === 0 && dz === 1) return 1;
    if (dx === -1 && dz === 0) return 2;
    if (dx === 0 && dz === -1) return 3;
    return null;
}

export function moveCell(cell, dir, distance = 1, layerDelta = 0) {
    const step = DIRS[((Number(dir) || 0) % 4 + 4) % 4];
    return {
        col: Number(cell.col) + step.x * distance,
        row: Number(cell.row) + step.z * distance,
        layer: Number(cell.layer || 0) + Number(layerDelta || 0)
    };
}

export function cellKey(cell) {
    return `${Number(cell.col)},${Number(cell.row)},${Number(cell.layer || 0)}`;
}

export function columnKey(cell) {
    return `${Number(cell.col)},${Number(cell.row)}`;
}

export function manhattan3(a, b) {
    return Math.abs(Number(a.col) - Number(b.col)) +
        Math.abs(Number(a.row) - Number(b.row)) +
        Math.abs(Number(a.layer || 0) - Number(b.layer || 0));
}

export function horizontalManhattan(a, b) {
    return Math.abs(Number(a.col) - Number(b.col)) + Math.abs(Number(a.row) - Number(b.row));
}

export function euclidean3(a, b) {
    const dx = Number(a.x ?? a.col) - Number(b.x ?? b.col);
    const dy = Number(a.y ?? a.layer ?? 0) - Number(b.y ?? b.layer ?? 0);
    const dz = Number(a.z ?? a.row) - Number(b.z ?? b.row);
    return Math.hypot(dx, dy, dz);
}

export function mean(values) {
    if (!Array.isArray(values) || values.length === 0) return 0;
    return values.reduce((sum, value) => sum + Number(value || 0), 0) / values.length;
}

export function variance(values, sample = false) {
    if (!Array.isArray(values) || values.length === 0) return 0;
    if (sample && values.length < 2) return 0;
    const m = mean(values);
    const denominator = sample ? values.length - 1 : values.length;
    return values.reduce((sum, value) => sum + Math.pow(Number(value || 0) - m, 2), 0) / denominator;
}

export function standardDeviation(values, sample = false) {
    return Math.sqrt(Math.max(0, variance(values, sample)));
}

export function quantile(values, q) {
    if (!Array.isArray(values) || values.length === 0) return 0;
    const sorted = values.map(Number).sort((a, b) => a - b);
    const position = clamp(Number(q || 0), 0, 1) * (sorted.length - 1);
    const lower = Math.floor(position);
    const upper = Math.ceil(position);
    if (lower === upper) return sorted[lower];
    const weight = position - lower;
    return sorted[lower] * (1 - weight) + sorted[upper] * weight;
}

export function sigmoid(value) {
    if (value >= 0) {
        const exp = Math.exp(-value);
        return 1 / (1 + exp);
    }
    const exp = Math.exp(value);
    return exp / (1 + exp);
}

export function tanh(value) {
    return Math.tanh(value);
}

export function softplus(value) {
    if (value > 20) return value;
    if (value < -20) return Math.exp(value);
    return Math.log1p(Math.exp(value));
}

export function normalizeAngle(angle) {
    let value = Number(angle || 0);
    while (value > Math.PI) value -= Math.PI * 2;
    while (value <= -Math.PI) value += Math.PI * 2;
    return value;
}

export function angleDistance(a, b) {
    return Math.abs(normalizeAngle(Number(a || 0) - Number(b || 0)));
}

export function deepClone(value) {
    if (typeof structuredClone === 'function') return structuredClone(value);
    return JSON.parse(JSON.stringify(value));
}

export function hashString(text) {
    let hash = 2166136261;
    const source = String(text || '');
    for (let i = 0; i < source.length; i++) {
        hash ^= source.charCodeAt(i);
        hash = Math.imul(hash, 16777619);
    }
    return hash >>> 0;
}

export function createSeededRandom(seed = 1) {
    let state = Number(seed) >>> 0;
    if (state === 0) state = 0x6d2b79f5;
    return function random() {
        state += 0x6d2b79f5;
        let value = state;
        value = Math.imul(value ^ value >>> 15, value | 1);
        value ^= value + Math.imul(value ^ value >>> 7, value | 61);
        return ((value ^ value >>> 14) >>> 0) / 4294967296;
    };
}

export function gaussian(random = Math.random) {
    let u = 0;
    let v = 0;
    while (u <= Number.EPSILON) u = random();
    while (v <= Number.EPSILON) v = random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(Math.PI * 2 * v);
}

export function sampleRange(range, random = Math.random) {
    if (Array.isArray(range)) {
        const min = Number(range[0] || 0);
        const max = Number(range[1] ?? min);
        return min + random() * (max - min);
    }
    const amount = Math.abs(Number(range || 0));
    return (random() * 2 - 1) * amount;
}

export function stableStringify(value) {
    const seen = new WeakSet();
    const sortValue = item => {
        if (item === null || typeof item !== 'object') return item;
        if (seen.has(item)) throw new TypeError('无法序列化循环引用');
        seen.add(item);
        if (Array.isArray(item)) return item.map(sortValue);
        return Object.keys(item).sort().reduce((result, key) => {
            result[key] = sortValue(item[key]);
            return result;
        }, {});
    };
    return JSON.stringify(sortValue(value));
}

export function uniqueBy(items, keyFn) {
    const map = new Map();
    for (const item of items || []) {
        const key = keyFn(item);
        if (!map.has(key)) map.set(key, item);
    }
    return Array.from(map.values());
}

export function padVector(values, size) {
    const result = new Array(size).fill(0);
    for (let i = 0; i < Math.min(size, values.length); i++) result[i] = Number(values[i] || 0);
    return result;
}
