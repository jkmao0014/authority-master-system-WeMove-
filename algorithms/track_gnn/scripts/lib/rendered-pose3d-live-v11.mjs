import {designPose3dLive as designCoverage} from './rendered-pose3d-live-v9.mjs';
import {searchPose3dWeb} from './rendered-pose3d-web-search-v11.mjs';
import {pose3dModel} from './rendered-pose3d-model-v11.mjs';
export {pose3dEnvironment, COMPLETION_VERSION} from './rendered-pose3d-live-v9.mjs';

export async function designPose3dLive(input, options) {
    return designCoverage(input, {...options, search: searchPose3dWeb, metadata: pose3dModel});
}
