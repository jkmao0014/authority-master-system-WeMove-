export const IDEAL_DURATION_VERSION='ideal-constant-speed-v1';
export const DEFAULT_IDEAL_SPEED=1; // cell/s, ideal-only; never a Rapier initialization parameter.
export function validateIdealSpeed(speed){
  if(typeof speed!=='number'||!Number.isFinite(speed)||speed<0.05||speed>5)throw Error('理想恒速须为0.05～5 cell/s');
  return speed;
}
export function idealDuration(length,speed=DEFAULT_IDEAL_SPEED){
  validateIdealSpeed(speed);
  if(!Number.isFinite(length)||length<=0)throw Error('中心线长度须为正有限值');
  return length/speed;
}
export function rankIdealRoutes(routes,speed=DEFAULT_IDEAL_SPEED,rankingMode='ideal-duration'){
  validateIdealSpeed(speed);
  if(!['ideal-duration','gnn-completion'].includes(rankingMode))throw Error('非法完整路线排序目标');
  const result=routes.map(r=>({...r,idealDurationSeconds:idealDuration(r.centerlineLength,speed),idealSpeedCellsPerSecond:speed,
    objectiveVersion:IDEAL_DURATION_VERSION,durationSource:'analytic-centerline-over-constant-speed',formalTrainingEligible:false}));
  result.sort((a,b)=>(rankingMode==='ideal-duration'?b.idealDurationSeconds-a.idealDurationSeconds:b.prefixProbability-a.prefixProbability)
    ||(rankingMode==='ideal-duration'?b.prefixProbability-a.prefixProbability:b.idealDurationSeconds-a.idealDurationSeconds)
    ||a.candidateId.localeCompare(b.candidateId));
  return result;
}
// prepareComparison samples equal arc-length intervals. Keep positions, change only ideal timestamps.
export function constantSpeedTrajectory(prepared,speed){
  const duration=idealDuration(prepared.path.totalLengthCells,speed),count=prepared.trajectory.length;
  if(count<2)throw Error('理想轨迹采样不足');
  return prepared.trajectory.map((p,i)=>({...p,time:duration*i/(count-1)}));
}
