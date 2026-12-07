import {designPose3dLive} from './lib/rendered-pose3d-live-v9.mjs';

let text = '';
for await (const chunk of process.stdin) text += chunk;
const {input, directory} = JSON.parse(text);
try {
    const result = await designPose3dLive(input, {directory, progress: row => process.stderr.write(JSON.stringify(row) + '\n')});
    process.stdout.write(JSON.stringify(result));
} catch (error) {
    process.stderr.write(error.stack + '\n');
    process.exitCode = 1;
}
