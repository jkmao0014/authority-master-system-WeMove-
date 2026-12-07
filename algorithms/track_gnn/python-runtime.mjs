import childProcess from 'node:child_process';
import {syncBuiltinESMExports} from 'node:module';
import {dirname, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const root = dirname(fileURLToPath(import.meta.url));
const previous = new Set(['Scripts/python.exe', 'bin/python'].map(name =>
    resolve(root, '.venv-p98', name).toLowerCase()));
const interpreter = resolve(root, '../../.venv-gnn',
    process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const spawn = childProcess.spawn;
childProcess.spawn = function(command, ...args) {
    return spawn.call(this, previous.has(resolve(command).toLowerCase()) ? interpreter : command, ...args);
};
syncBuiltinESMExports();
