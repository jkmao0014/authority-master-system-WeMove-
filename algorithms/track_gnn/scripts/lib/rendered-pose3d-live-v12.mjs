import {designPose3dLive as designPrevious} from './rendered-pose3d-live-v8.mjs';
import {searchPose3dWeb} from './rendered-pose3d-web-search-v12.mjs';
import {pose3dModel} from './rendered-pose3d-model-v12.mjs';
export {pose3dEnvironment, COMPLETION_VERSION} from './rendered-pose3d-live-v8.mjs';

export function designPose3dLive(input, options) {
    return designPrevious(input, {...options, search: searchPose3dWeb, modelProvider: pose3dModel});
}
