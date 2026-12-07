import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, renameSync, unlinkSync} from 'node:fs';
import {resolve} from 'node:path';
import {createHash, randomUUID} from 'node:crypto';
import {validatePose3dInput} from './scripts/lib/rendered-pose3d-web-search-v7.mjs';

export const DEFAULT_CACHE_SECONDS = 7 * 24 * 60 * 60;
const canonical = value => {
    if (Array.isArray(value)) return value.map(canonical);
    if (value && typeof value === 'object') return Object.fromEntries(
        Object.keys(value).sort().map(key => [key, canonical(value[key])]));
    return value;
};

export function normalizedDesign(body) {
    const {arm = 'stepwise-paired', ...input} = body;
    assert(['stepwise-paired', 'stepwise-all-actions', 'stepwise-single-long', 'stepwise-two-drop', 'stepwise-one-two', 'stepwise-one-three', 'stepwise-one-four-joint'].includes(arm));
    const checked = validatePose3dInput(input);
    return {arm, ...input, startModel: checked.startModel, minimumLayers: checked.minimumLayers,
        inventory: Object.fromEntries(Object.entries(checked.nativeInventory).map(([name, count]) => [name + '.glb', count]))};
}

export function createResultCache({root, directory, revision, modelId,
    ttlSeconds = DEFAULT_CACHE_SECONDS, now = Date.now}) {
    assert(Number.isSafeInteger(ttlSeconds) && ttlSeconds > 0);
    const rounds = resolve(root, 'output/platform-web/v1/designs');
    const pendingDesigns = new Map(), pendingComparisons = new Map();
    mkdirSync(directory, {recursive: true});
    mkdirSync(rounds, {recursive: true});
    const keyFor = body => createHash('sha256').update(JSON.stringify(canonical({
        revision, input: normalizedDesign(body)
    }))).digest('hex');
    const fileFor = key => resolve(directory, key + '.json');
    function load(key) {
        try {
            const entry = JSON.parse(readFileSync(fileFor(key)));
            if (entry?.version === 1 && entry.revision === revision && entry.key === key
                && Number.isFinite(entry.createdAt) && Number.isFinite(entry.expiresAt)
                && entry.result?.modelId === modelId) {
                entry.expiresAt = Math.min(entry.expiresAt, entry.createdAt + ttlSeconds * 1000);
                if (entry.expiresAt > now()) return entry;
            }
        } catch (error) {
            if (error.code !== 'ENOENT' && !(error instanceof SyntaxError)) throw error;
        }
        return null;
    }
    function store(entry) {
        const file = fileFor(entry.key), temporary = file + '.' + randomUUID() + '.tmp';
        try {
            writeFileSync(temporary, JSON.stringify(entry), {flag: 'wx'});
            renameSync(temporary, file);
        } finally {
            try {unlinkSync(temporary);} catch (error) {if (error.code !== 'ENOENT') throw error;}
        }
    }
    function compatible(round, comparison) {
        return comparison && comparison.modelId === round.modelId
            && comparison.environmentHash === round.environmentHash
            && JSON.stringify(round.entries.map(entry => entry.candidateId).sort())
                === JSON.stringify(comparison.rows.map(row => row.candidateId).sort());
    }
    function cacheInfo(entry, hit) {
        return {hit, createdAt: new Date(entry.createdAt).toISOString(),
            expiresAt: new Date(entry.expiresAt).toISOString(), ttlSeconds: (entry.expiresAt - entry.createdAt) / 1000,
            computedAt: entry.computedAt};
    }
    function comparisonView(entry, searchId, hit) {
        return {...structuredClone(entry.comparison), searchId,
            cache: {...cacheInfo(entry, hit), computedAt: entry.comparisonComputedAt,
                sourceSearchId: entry.comparison.searchId,
                sourceComparisonId: entry.comparison.comparisonId}};
    }
    function publish(entry, hit) {
        const searchId = randomUUID();
        const round = {...structuredClone(entry.round), searchId,
            predictionCache: {key: entry.key, revision}};
        writeFileSync(resolve(rounds, searchId + '.json'), JSON.stringify(round), {flag: 'wx'});
        const result = {...structuredClone(entry.result), searchId, cache: cacheInfo(entry, hit)};
        if (compatible(round, entry.comparison)) result.cachedComparison = comparisonView(entry, searchId, true);
        return result;
    }
    function seed(body, result, round, comparison, computedAt = new Date(now()).toISOString(), comparisonComputedAt = computedAt) {
        const input = normalizedDesign(body), key = keyFor(body);
        assert.equal(result.modelId, modelId);
        assert.deepEqual(result.entries, round.entries);
        assert.equal(result.environmentHash, round.environmentHash);
        assert.deepEqual(normalizedDesign({...round.input, arm: result.arm}), input);
        const createdAt = now();
        const entry = {version: 1, key, revision, input, createdAt,
            expiresAt: createdAt + ttlSeconds * 1000, computedAt,
            result: structuredClone(result), round: structuredClone(round)};
        if (compatible(round, comparison) && comparison.rows.every(row => row.label.status !== 'execution-error')) {
            entry.comparison = structuredClone(comparison);
            entry.comparisonComputedAt = comparisonComputedAt;
        }
        store(entry);
        return entry;
    }
    async function design(body, generate) {
        const key = keyFor(body), cached = load(key);
        if (cached) return publish(cached, true);
        if (pendingDesigns.has(key)) return publish(await pendingDesigns.get(key), true);
        const task = Promise.resolve().then(generate).then(result => {
            const round = JSON.parse(readFileSync(resolve(rounds, result.searchId + '.json')));
            return seed(body, result, round);
        });
        pendingDesigns.set(key, task);
        try {return publish(await task, false);}
        finally {pendingDesigns.delete(key);}
    }
    async function compare(round, generate) {
        const ref = round.predictionCache;
        const entry = ref?.revision === revision ? load(ref.key) : null;
        if (!entry) return generate();
        if (compatible(round, entry.comparison)) return comparisonView(entry, round.searchId, true);
        let hit = true, task = pendingComparisons.get(entry.key);
        if (!task) {
            hit = false;
            task = Promise.resolve().then(generate).then(comparison => {
                const active = load(entry.key);
                if (active && compatible(round, comparison) && compatible(active.round, comparison)
                    && comparison.rows.every(row => row.label.status !== 'execution-error')) {
                    active.comparison = structuredClone(comparison);
                    active.comparisonComputedAt = new Date(now()).toISOString();
                    store(active);
                }
                return comparison;
            });
            pendingComparisons.set(entry.key, task);
        }
        try {
            const comparison = await task;
            const saved = load(entry.key);
            if (saved && compatible(round, saved.comparison)) return comparisonView(saved, round.searchId, hit);
            return {...structuredClone(comparison), searchId: round.searchId};
        } finally {
            if (!hit) pendingComparisons.delete(entry.key);
        }
    }
    return {design, compare, seed, keyFor, ttlSeconds};
}
