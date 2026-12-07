import {readFile} from 'node:fs/promises';import {createHash,randomUUID} from 'node:crypto';
import {validateDemoInput,searchDemo} from './p57-demo-search.mjs';
import {searchHybrid as cachedHybrid,fingerprintCacheStats as hybridCacheStats} from './p66-cached-hybrid.mjs';
import {searchDemo as cachedDemo,fingerprintCacheStats as demoCacheStats} from './p66-cached-demo.mjs';
export const SEARCH_NAMES={gnn:'纯GNN引导', 'hybrid12-4':'混合搜索（12 GNN＋4探索）',plain:'普通搜索（不使用GNN）'};
export function validateSelectableInput(body){
  const method=body?.searchMethod??'gnn';if(!Object.hasOwn(SEARCH_NAMES,method))throw Error('非法搜索方法');
  const config=validateDemoInput(body);
  if(method==='hybrid12-4'&&config.beamWidth!==16)throw Error('混合12＋4要求总束宽16');
  if(method==='plain'&&config.rankingMode!=='ideal-duration')throw Error('普通搜索必须使用理想时长排序，不能假装GNN排序');
  return {method,config};
}
export async function searchSelectableWeb(root,body,signal){
  const {method,config}=validateSelectableInput(body);if(signal?.aborted)throw Error('已取消');
  let bundle=null,model=null;
  if(method!=='plain'){
    const bytes=await readFile(`${root}/assets/data/motion-design/p57_gnn_demo_v1.json`),manifest=JSON.parse(await readFile(`${root}/assets/data/motion-design/p57_gnn_demo_manifest_v1.json`));
    if(createHash('sha256').update(bytes).digest('hex')!==manifest.bundleSHA256)throw Error('冻结模型哈希不匹配');bundle=JSON.parse(bytes);
    model={variant:bundle.variant,bestEpoch:bundle.bestEpoch,checkpointSHA256:bundle.checkpointSHA256,bundleSHA256:manifest.bundleSHA256};
  }
  const start=performance.now(),result=method==='hybrid12-4'?cachedHybrid(config,bundle):method==='plain'?cachedDemo({...config,comparisonMethod:method},null):searchDemo({...config,comparisonMethod:method},bundle),milliseconds=performance.now()-start;
  const fingerprintCache=method==='hybrid12-4'?hybridCacheStats():method==='plain'?demoCacheStats():null;
  if(signal?.aborted)throw Error('已取消');
  // The frozen benchmark engines remain unchanged; adapt their output for the new UI.
  result.objective={version:'ideal-constant-speed-v1',speedCellsPerSecond:config.idealSpeed,rankingMode:config.rankingMode,scope:'best-found-within-selected-beam-budget'};
  if(result.durationSummary){result.durationSummary.allEqual=Math.abs(result.durationSummary.max-result.durationSummary.min)<1e-9;}
  result.rankingMeaning=config.rankingMode==='ideal-duration'?'完整路线按理想时长降序；仅当前预算内最佳已发现候选':'原GNN可完成性排序（对照），不是时长优化';
  return {version:'p63-selectable-demo-v1',searchId:'p63-'+randomUUID(),searchMethod:method,methodName:SEARCH_NAMES[method],input:body,
    task:config.task,result,model,milliseconds,fingerprintCache,gnnUsed:method!=='plain',formalTrainingEligible:false,
    warning:'开发演示，不是独立实验或最优性证明。理想时长不是Rapier/现实时间；GNN分数不是物理捕获概率。'};
}
