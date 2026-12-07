import {designPose3dLive} from './lib/rendered-pose3d-live-v11.mjs';
let text = '';
for await (const chunk of process.stdin) text += chunk;
const {input, directory} = JSON.parse(text);
try {
    const value = await designPose3dLive(input, {directory, progress: row => process.stderr.write(JSON.stringify(row) + '\n')});
    process.stdout.write(JSON.stringify(value));
} catch (error) {
    process.stderr.write(error.stack + '\n');
    process.exitCode = 1;
}
