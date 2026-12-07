import {searchPose3dWeb as searchPrevious} from './rendered-pose3d-web-search-v8.mjs';
export {validatePose3dInput, MAXIMUM_CANDIDATES_PER_LAYER, BASELINE_BUDGET} from './rendered-pose3d-web-search-v8.mjs';

export const VERSION = 'all-aligned-actions-pose3d-search-v12';

export function searchPose3dWeb(input, options) {
    return searchPrevious(input, {...options, actionSelection: 'all-aligned', version: VERSION});
}
