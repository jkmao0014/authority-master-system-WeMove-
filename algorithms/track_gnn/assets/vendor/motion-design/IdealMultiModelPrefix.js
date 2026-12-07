import {createHash} from 'node:crypto';
import {createStandardModuleCatalog} from './ModuleCatalog.js';
import {createFreeDurationPlacement,buildFreeDurationConnection,insideFreeDurationWorkspace} from './FreeDurationPlanner.js';
import {buildIdealTrackPath} from './IdealTrackPath.js';
import {moveCell,cellKey} from './Math.js';

export const MULTI_PREFIX_VERSION='6.3.9-C-multimodel-prefix-v1';
export const PREFIX_MODELS=Object.freeze(['2.glb','3.glb','4.glb','5.glb','6.glb','7.glb','8.glb','9.glb','10.glb','MK.glb']);
export const prefixHash=value=>createHash('sha256').update(JSON.stringify(value)).digest('hex');
const catalog=createStandardModuleCatalog();
export const prefixModes=Object.fromEntries(PREFIX_MODELS.map(model=>[model,catalog.modesFor(model,m=>m.geometryStatus==='verified'&&
    (model==='MK.glb'?m.terminal===true:['straight','curve'].includes(m.ability)&&m.transferType==='contact'&&m.entryLane==='top'&&m.exitLane==='top'))
    .sort((a,b)=>a.id.localeCompare(b.id))]));

export function validateMultiPrefix(task,nodes) {
    if(!nodes.length||nodes.length>task.routeLength)throw Error('invalid-prefix-length');
    const occupied=new Set(),used={};
    for(let i=0;i<nodes.length;i++) {
        const node=nodes[i],mode=prefixModes[node.modelName]?.find(m=>m.id===node.mode?.id);
        if(!mode||JSON.stringify(mode)!==JSON.stringify(node.mode))throw Error('unverified-prefix-mode');
        if(node.rotation!==mode.rotation)throw Error('prefix-rotation-mismatch');
        if(!insideFreeDurationWorkspace(node,task.workspace))throw Error('prefix-out-of-bounds');
        if(occupied.has(cellKey(node)))throw Error('prefix-overlap');occupied.add(cellKey(node));
        used[node.modelName]=(used[node.modelName]||0)+1;
        if(used[node.modelName]>(task.inventory[node.modelName]||0))throw Error('prefix-stock-exceeded');
        if(node.modelName==='MK.glb'&&i!==task.routeLength-1)throw Error('early-terminal');
        if(i&&!buildFreeDurationConnection(nodes[i-1],node,node.modelName==='MK.glb'?'capture':'contact').geometry.hardConstraintPassed)throw Error('prefix-port-invalid');
    }
    return true;
}
export function expandMultiPrefix(task,nodes,charge=()=>true) {
    if(nodes.length>=task.routeLength||nodes.at(-1).modelName==='MK.glb')return [];
    const previous=nodes.at(-1),position=moveCell(previous,previous.mode.outputDir),children=[];
    if(!insideFreeDurationWorkspace(position,task.workspace)||nodes.some(n=>cellKey(n)===cellKey(position)))return children;
    const final=nodes.length+1===task.routeLength;
    for(const model of final?['MK.glb']:PREFIX_MODELS.slice(0,-1))for(const mode of prefixModes[model]) {
        if(mode.inputTravelDir!==previous.mode.outputDir)continue;
        if(!charge())return children;
        if(nodes.filter(n=>n.modelName===model).length>=(task.inventory[model]||0))continue;
        const next=createFreeDurationPlacement(model,mode,position,nodes.length);
        if(buildFreeDurationConnection(previous,next,final?'capture':'contact').geometry.hardConstraintPassed)children.push([...nodes,next]);
    }
    return children;
}
export function proveMultiCompletion(task,prefix,budget=200) {
    if(!Number.isInteger(budget)||budget<1)throw Error('invalid-proof-budget');
    validateMultiPrefix(task,prefix);
    let nodesExpanded=0,budgetHit=false;const stack=[prefix];
    while(stack.length) {
        const nodes=stack.pop();
        if(nodes.length===task.routeLength&&nodes.at(-1).modelName==='MK.glb') {
            const path=buildIdealTrackPath({functionalSequence:nodes});
            if(path.status!=='available'||path.failures.length)throw Error('invalid-proof-centerline');
            return {completionStatus:'feasible-witness',feasibilityLabel:1,feasibilityMask:true,nodesExpanded,
                exhaustiveEnumerationCompleted:false,witness:nodes,labelSource:'verified-multimodel-static-DFS-witness'};
        }
        const children=expandMultiPrefix(task,nodes,()=>{if(nodesExpanded>=budget){budgetHit=true;return false;}nodesExpanded++;return true;});
        if(budgetHit)break;stack.push(...children.reverse());
    }
    return {completionStatus:budgetHit?'unknown-budget':'infeasible-exhaustive',feasibilityLabel:budgetHit?null:0,
        feasibilityMask:!budgetHit,nodesExpanded,exhaustiveEnumerationCompleted:!budgetHit,witness:null,
        labelSource:budgetHit?'bounded-search-unresolved':'verified-multimodel-static-exhaustive-DFS'};
}
export function multiPrefixStateId(task,nodes) {
    return prefixHash({taskFamilyId:task.taskFamilyId,inventory:task.inventory,workspace:task.workspace,target:task.routeLength,
        nodes:nodes.map(n=>[n.modelName,n.mode.id,n.col,n.row,n.layer,n.rotation])});
}
