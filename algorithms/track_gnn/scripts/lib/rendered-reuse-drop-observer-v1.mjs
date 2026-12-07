import {simulatePose3dCandidate} from './rendered-pose3d-live-physics-v1.mjs';
import {worldPort} from './rendered-two-layer-plans-v1.mjs';
import {gate} from './rendered-multilayer-batch-physics-v1.mjs';

const frequency = 3840;

function leavesThroughOutlet(event, expected, outletVisit, plan, trace) {
    if (event.from_instance === expected.from) return true;
    const source = plan.entities.find(entity => entity.id === expected.from);
    const contact = plan.entities.find(entity => entity.id === event.from_instance);
    // A return through the lower channel can roll off the exposed block
    // immediately under the outlet. Require the same column and an observed
    // contact immediately beside the verified outlet before the drop.
    if (!contact || contact.center_mm.some((coord,i) =>
        Math.abs(coord-source.center_mm[i]+(i===2 ? 48 : 0)) > 1e-4)) return false;
    if (event.start_s < outletVisit.exit.time_s) return false;
    const outlet = worldPort(source,outletVisit.output);
    const delta = event.start_position_m.map((coord,i) => coord*1000-outlet.position_mm[i]);
    const along = delta.reduce((sum,coord,i) => sum + coord*outlet.normal[i],0);
    const lateral = Math.hypot(...delta.slice(0,2).map((coord,i) => coord-along*outlet.normal[i]));
    return along >= -4 && along <= 12 && lateral <= 4 && delta[2] >= -16 && delta[2] <= 0
        && trace.some(frame => frame.t >= outletVisit.exit.time_s-1/240
            && frame.t <= event.start_s && frame.contacts.includes(contact.id));
}

export function observeReuseDrop(row, record) {
    const {plan, scheme, trace, solverTrace, simulation, observation} = record;
    const goal = simulation.goal_event;
    const reached = simulation.reached && observation.captureObserved
        && goal?.instance_id === scheme.finish.instance_id;
    const before = goal?.t ?? simulation.elapsed_s;
    const grounded = trace.some(frame => frame.ground && frame.t <= before);
    const visits = [];
    const drops = [];
    let previous = 0;
    let failureStage = null;

    for (const [index, visit] of plan.visits.slice(0,-1).entries()) {
        const prior = plan.visits[index-1];
        const expected = row.flights.find(drop => prior?.id === drop.from && visit.id === drop.to);
        let evidence;
        if (expected) {
            const event = observation.nativeFlights.find(event => event.to_instance === expected.to
                && event.drop_m >= .024 && event.end_s > previous && event.end_s <= before
                && leavesThroughOutlet(event, expected, visits.at(-1), plan, trace));
            drops.push(event ?? null);
            if (!event) {
                failureStage = 'missing-drop:' + index;
                break;
            }
            const exit = gate(plan,solverTrace,visit.id,visit.output,false,event.end_s);
            const samples = exit ? trace.filter(frame => frame.t >= event.end_s-1/240
                && frame.t <= exit.time_s+1/240 && frame.contacts.includes(visit.id)).length : 0;
            evidence = {id:visit.id,entry:{time_s:event.end_s,catchContact:true},exit,contactSamples:samples,
                passed:Boolean(exit && exit.time_s > event.end_s && samples)};
        } else {
            // The prefix has no gaps. Reuse its production observer's ordered
            // gate and bore evidence, including both visits to the same body.
            evidence = observation.visits[index];
            if (!evidence?.passed && drops.length) {
                const entry = gate(plan,solverTrace,visit.id,visit.input,true,previous-1/frequency);
                const exit = entry ? gate(plan,solverTrace,visit.id,visit.output,false,entry.time_s) : null;
                const samples = exit ? trace.filter(frame => frame.t >= entry.time_s-1/240
                    && frame.t <= exit.time_s+1/240 && frame.contacts.includes(visit.id)).length : 0;
                evidence = {id:visit.id,entry,exit,contactSamples:samples,passed:Boolean(
                    entry && exit && entry.time_s >= previous-1/frequency && exit.time_s > entry.time_s && samples)};
            }
        }
        const entity = plan.entities.find(e => e.id === visit.id);
        visits.push({...evidence,id:visit.id,input:visit.input,output:visit.output,
            inputHeight_mm:worldPort(entity,visit.input).position_mm[2],
            outputHeight_mm:worldPort(entity,visit.output).position_mm[2]});
        if (!evidence?.passed || evidence.exit.time_s >= before) {
            failureStage = 'visit:' + index;
            break;
        }
        previous = evidence.exit.time_s;
    }
    const passed = Boolean(reached && !grounded && !failureStage
        && visits.length === plan.visits.length-1 && drops.length === row.flights.length && drops.length === observation.nativeFlights.length
        && goal.t > previous);
    return {passed,reached,visits,drops,groundBeforeGoal:grounded,failureStage,
        nativeFlights:observation.nativeFlights,goal:goal??null,termination:simulation.termination.cause};
}


export async function measureReuseDrop(entry) {
    const {record}=await simulatePose3dCandidate(entry,{checkQuality:false});
    const observation=observeReuseDrop({flights:entry.static.flights},record);
    const passed=observation.passed;
    const censored=!passed&&observation.termination==='safety_limit';
    const seconds=passed?observation.goal.t:null;
    return {observation,label:{status:passed?'success':censored?'censored':'failure',
        reason:passed?'ordered-reuse-and-natural-drop-to-MK':
            observation.failureStage??observation.termination,
        classificationMask:!censored,captureLabel:passed?1:censored?null:0,
        timeRegressionMask:passed,successfulEffectiveMotionTime_s:seconds,captureTime_s:seconds}};
}
