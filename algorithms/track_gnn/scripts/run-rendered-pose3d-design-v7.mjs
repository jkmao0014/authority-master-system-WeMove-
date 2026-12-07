import {designPose3dLive} from './lib/rendered-pose3d-live-v7.mjs';
let text='';for await(const b of process.stdin)text+=b;
const {input,directory}=JSON.parse(text);
try{const result=await designPose3dLive(input,{directory,progress:e=>process.stderr.write(JSON.stringify(e)+'\n')});process.stdout.write(JSON.stringify(result));}
catch(e){process.stderr.write(e.stack+'\n');process.exitCode=1;}
