// Exact memoization with a smaller memory cap. No rounding, distance approximation or geometry change.
import assert from 'node:assert/strict';
import {exactMemo} from '../../algorithms/track_gnn/scripts/lib/rendered-exact-query-cache-v1.mjs';
import {modelQuery} from '../../algorithms/track_gnn/scripts/lib/rendered-two-layer-plans-v1.mjs';
import {renderedCatalog} from '../../algorithms/track_gnn/scripts/lib/rendered-catalog-v1.mjs';
let installed;
export function installBoundedPlanningCache(){
    if(installed)return installed;const rows=[];
    for(const model of renderedCatalog().catalog.models){const query=modelQuery(model.name).query;
        for(const name of ['distance','inside']){const original=query[name],memo=exactMemo(original,name==='distance'?50000:5000);
            query[name]=memo.wrapped;rows.push({query,name,original,memo});}}
    installed={distanceLimit:50000,insideLimit:5000,verify(points){for(const row of rows)for(const point of points)assert.equal(row.query[row.name](point),row.original(point));return true;}};
    installed.verify([[0,0,0],[0,0,24],[-24,24,24],[-0,0,24]]);return installed;
}
