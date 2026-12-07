import { parentPort, workerData } from 'node:worker_threads';
import * as baseline from '../assets/vendor/wemove-numerics/v1/marble-sim.mjs';
import * as bullet from '../../../packages/marble-physics/bullet.mjs';
const engine=process.env.WEMOVE_LIVE_BULLET==='1'?bullet:baseline;
import { measureNaturalDrop } from './lib/two-layer-natural-drop-physics.mjs';

parentPort.postMessage(await measureNaturalDrop(workerData, engine));

