
(function (WUI) {
    const clone = (v) => JSON.parse(JSON.stringify(v));
    const newId = () => typeof crypto.randomUUID === 'function' ? crypto.randomUUID() : Date.now().toString(36) + Math.random().toString(36).slice(2);
    const tempStorage = new Map();
    let storageTemporary = false;
    function storageRead(key, fallback) {
        try {
            return JSON.parse(localStorage.getItem(key) || tempStorage.get(key) || 'null') || fallback;
        }
        catch {
            storageTemporary = true;
            return JSON.parse(tempStorage.get(key) || 'null') || fallback;
        }
    }
    function storageWrite(key, value) {
        try {
            localStorage.setItem(key, JSON.stringify(value));
        }
        catch {
            storageTemporary = true;
            tempStorage.set(key, JSON.stringify(value));
        }
    }
    function trackWorkspace() {
        return Vue.defineComponent({
            props: { mode: { type: String, default: 'assembly' }, connected: { type: Boolean, default: false }, apiBase: { type: String, default: '' }, token: { type: String, default: '' }, projectId: { type: String, default: 'local-project' } },
            emits: ['navigate'],
            setup(props, context) {
                const scoped = (name) => 'sim2real-' + name + '@1:' + props.projectId;
                const storedDesign = storageRead(scoped('design'), { entry: null, spec: WSource.defaultSpec(), name: '表面直轨 · 编码设计', category: 'custom', description: '' });
                const draft = storageRead(scoped('draft'), { scheme: WTrack.example('flat-three'), selected: 'b1', recordId: '', recordVersion: 1 });
                const s = Vue.reactive({
                    scheme: WTrack.validate(draft.scheme), selected: draft.selected, recordId: draft.recordId, recordVersion: draft.recordVersion,
                    search: '', family: 'all', centerStatus: 'active', centerEntries: storageRead(scoped('center'), WTrack.centerDefaults()),
                    catalogId: storageRead(scoped('center-selection'), ''), centerLoading: false, centerEdit: null,
                    centerName: '', centerCategory: '', centerDescription: '', removeEntry: null,
                    centerTab:'models', kits:storageRead(scoped('kits'),WTrack.kitDefaults()), kitSelection:'', kitEdit:null, kitError:'', kitItemId:'', kitLoad:null, kitSearch:'', libraryPage:1, pending:null, pickMode:'place',
                    port: '', targetId: '', targetPort: '', angle: 90, direction: 'auto',
                    layer: 'all', library: [], libraryOpen: false, librarySearch: '',
                    json: '', jsonOpen: false, jsonError: '', message: '', error: false, saving: false, busy: false, progress: 0,
                    result: null, playing: false, frame: 0, playbackRate: 1, focusView: false, showAxes: true, fitKey: 0, history: [], future: [],
                    source: storedDesign.spec, sourceEntry: storedDesign.entry, sourceName: storedDesign.name, sourceCategory: storedDesign.category,
                    sourceDescription: storedDesign.description, sourceInput: '', sourceFirst: -1, sourceSecond: -1, sourceFace: 'all',
                    sourceHistory: [], sourceFuture: [], codeVisible: true, pointInfoOpen: false, pointInfoMode: 'edges',
                    aiPrompt: '搭建一个可让滚珠从高层释放、经过多层轨道到达终点的方案。积木平放，位置使用整数毫米，并为上层积木提供支撑。',
                    aiOpen: false, freeBuildOpen: false, gnnLoaded: null,
                    gnn: {open:false,busy:false,loading:false,error:'',message:'',model:null,verifiedIndex:null,round:null,comparison:null,lengthMode:'auto',selected:0,arm:'stepwise-paired',
                        inventory:{'2.glb':4,'3.glb':0,'4.glb':8,'5.glb':3,'6.glb':3,'7.glb':3,'8.glb':2,'9.glb':0,'10.glb':0,'11.glb':1,'MK.glb':1},
                        startModel:'4.glb',maxLayers:2,target:12,supportStock:72,budget:512,beamWidth:4,seed:20261110},
                    sixInput: '001010', sixRepresentation: 'binary', sixOutput: WSource.sixDecode('001010'),
                    plan: null
                });
                let timer = 0, disposed = false, lastHash = WCode.sha256(WCode.canonical(s.scheme));
                const notify = (message, error = false) => { s.message = message; s.error = error; };
                function guard(fn) {
                    try {
                        const result = fn();
                        if (result instanceof Promise)
                            void result.catch(e => notify(e.message, true));
                    }
                    catch (e) {
                        notify(e.message, true);
                    }
                }
                async function api(path, method = 'GET', body, signal) {
                    const response = await fetch(props.apiBase.replace(/\/$/, '') + path, {
                        method, signal, headers: { 'Content-Type': 'application/json', ...(props.token ? { Authorization: 'Bearer ' + props.token } : {}) },
                        body: body === undefined ? undefined : JSON.stringify(body)
                    });
                    const payload = await response.json();
                    if (!response.ok || payload.error)
                        throw Error((payload.error?.code || response.status) + ' · ' + (payload.error?.message || '请求失败'));
                    return payload.data;
                }
                let gnnRequest = null, gnnEpoch = 0;
                const gnnSelected = Vue.computed(()=>s.gnn.round?.entries[s.gnn.selected] || null);
                const gnnBest = Vue.computed(()=>{
                    const result=s.gnn.comparison,round=s.gnn.round;
                    if(!result||result.searchId!==round?.searchId)return null;
                    const row=result.rows.find(r=>r.candidateId===result.bestCandidateId);
                    if(row?.label.status!=='success'||row.label.timeRegressionMask!==true||!Number.isFinite(row.label.successfulEffectiveMotionTime_s))return null;
                    return round.entries.find(e=>e.candidateId===row.candidateId)||null;
                });
                const gnnStepwise = Vue.computed(()=>s.gnn.arm.startsWith('stepwise-'));
                const singleLongArm = 'stepwise-single-long';
                const twoDropArm = 'stepwise-two-drop';
                const gravityArm = 'stepwise-gravity-start';
                const gnnGravity = Vue.computed(()=>s.gnn.arm===gravityArm);
                const oneTwoArm = 'stepwise-one-two';
                const oneThreeArm = 'stepwise-one-three';
                const oneFourArm = 'stepwise-one-four-joint';
                const exactTwoLayers = -2;
                const upToThreeLayers = -3;
                const gravityCombinedLayers = -23;
                const gnnGravityCombined = Vue.computed(()=>gnnGravity.value&&s.gnn.maxLayers===gravityCombinedLayers);
                const gnnSearchModel = Vue.computed(()=>{
                    if(s.gnn.arm===singleLongArm)return s.gnn.model?.renderedSingleLayer;
                    if(s.gnn.arm===twoDropArm)return s.gnn.model?.renderedTwoLayer;
                    if(gnnGravity.value)return s.gnn.model?.renderedGravityStart;
                    if(s.gnn.arm===oneTwoArm)return s.gnn.model?.renderedCombinedLayers;
                    if(s.gnn.arm===oneThreeArm)return s.gnn.model?.renderedCombinedThreeLayers;
                    if(s.gnn.arm===oneFourArm)return s.gnn.model?.renderedJointFourLayers;
                    if(s.gnn.arm==='stepwise-all-actions')return s.gnn.model?.renderedAllActions;
                    return s.gnn.model?.rendered;
                });
                const gnnGravityMinBudget = Vue.computed(()=>gnnGravityCombined.value
                    ?gnnSearchModel.value?.combinedLayers?.minimumBudget??48
                    :gnnSearchModel.value?.minimumBudgets?.[s.gnn.maxLayers===exactTwoLayers?2:3]??12);
                const gnnGravityModelName = Vue.computed(()=>{
                    const model=gnnSearchModel.value,byLayer=model?.layerModels;
                    if(!byLayer)return model?.modelDisplayName;
                    if(gnnGravityCombined.value)return `零初速 · 两层 GCN ${byLayer[2].trainingSamples} 条版 · 三层 GCN ${byLayer[3].trainingSamples} 条版`;
                    const layer=s.gnn.maxLayers===exactTwoLayers?2:3;
                    return `零初速 · GCN ${byLayer[layer].trainingSamples} 条版`;
                });
                const gnnKit = Vue.computed(()=>s.scheme.kit || null);
                const gnnVerified = Vue.computed(()=>gnnGravity.value?null:WUI.verifiedKitResult(s.gnn.verifiedIndex,gnnKit.value,s.gnn.model,props.projectId));
                const gnnRendered = Vue.computed(()=>Boolean(gnnKit.value?.data.items.length&&gnnKit.value.data.items.every(item=>item.definition.model_id?.startsWith('rendered/'))));
                const gnnSingleAvailable = Vue.computed(()=>gnnRendered.value
                    &&gnnKit.value.data.capacity===16&&s.gnn.supportStock===1&&s.gnn.inventory['MK.glb']===1
                    &&s.gnn.model?.arms?.includes(singleLongArm));
                const gnnFullKit = Vue.computed(()=>gnnRendered.value
                    &&gnnKit.value.data.capacity===16&&s.gnn.supportStock===1&&s.gnn.inventory['MK.glb']===1
                    &&Array.from({length:11},(_,i)=>s.gnn.inventory[(i+2)+'.glb']>=1).every(Boolean)
                    &&Object.values(s.gnn.inventory).reduce((sum,count)=>sum+count,s.gnn.supportStock)===16);
                const gnnTwoAvailable = Vue.computed(()=>gnnFullKit.value&&s.gnn.model?.arms?.includes(twoDropArm));
                const gnnGravityAvailable = Vue.computed(()=>gnnFullKit.value
                    &&s.gnn.model?.renderedGravityStart?.online&&s.gnn.model?.arms?.includes(gravityArm));
                const gnnCombinedAvailable = Vue.computed(()=>gnnTwoAvailable.value&&gnnSingleAvailable.value
                    &&s.gnn.model?.arms?.includes(oneTwoArm));
                const gnnThreeCombinedAvailable = Vue.computed(()=>gnnCombinedAvailable.value
                    &&s.gnn.model?.arms?.includes(oneThreeArm));
                const gnnFourCombinedAvailable = Vue.computed(()=>gnnThreeCombinedAvailable.value
                    &&s.gnn.model?.arms?.includes(oneFourArm));
                function singleLayerSeed() {
                    const model=s.gnn.model.renderedSingleLayer;
                    const counts={...s.gnn.inventory,'1.glb':s.gnn.supportStock};
                    const key=Object.keys(counts).sort().map(name=>name+':'+counts[name]).join(',');
                    return model.defaultSeedsByStock?.[key]??model.defaultSeed;
                }
                const gnnKitIssue = Vue.computed(()=>{
                    if(!gnnKit.value)return '';
                    if(!gnnStepwise.value||s.gnn.lengthMode!=='auto')return '套装设计请使用逐步GNN和自动块数模式。';
                    if(!s.gnn.model)return '';
                    const unsupported=gnnKit.value.data.items.filter(item=>{
                        const model=kitGnnModel(item.definition);
                        const expected=item.definition.model_id?.startsWith('rendered/')?s.gnn.model.catalogModelHashes?.[item.definition.model_id]:s.gnn.model.assetHashes?.[model];
                        return !model||expected!==item.definition.model_sha256;
                    });
                    return unsupported.length?'当前生成器尚未接入该套装的实际模型：'+unsupported.map(item=>item.definition.model_id||item.name).join('、')+'。需完成模型接入后才能自动设计；不会替换版本或忽略型号。':'';
                });
                function kitGnnModel(definition){
                    if(definition.kind!=='catalog')return null;
                    if(/^rendered\/([1-9]|10|11|12|MK)$/.test(definition.model_id))return definition.model_id.slice(9)+'.glb';
                    if(['base/base','edited/1'].includes(definition.model_id))return '1.glb';
                    return /^edited\/([2-9]|10|11|MK)$/.test(definition.model_id)?definition.model_id.slice(7)+'.glb':null;
                }
                let freeGnnInput=null;
                function syncGnnKit(){
                    cancelGnn(true);
                    if(!gnnKit.value){if(freeGnnInput){Object.assign(s.gnn,freeGnnInput);freeGnnInput=null;}return;}
                    if(!freeGnnInput)freeGnnInput=clone({inventory:s.gnn.inventory,supportStock:s.gnn.supportStock,arm:s.gnn.arm,lengthMode:s.gnn.lengthMode,startModel:s.gnn.startModel,target:s.gnn.target});
                    const inventory=Object.fromEntries(Object.keys(s.gnn.inventory).map(model=>[model,0]));
                    let supports=0;
                    for(const item of gnnKit.value.data.items){const model=kitGnnModel(item.definition);if(model==='1.glb')supports+=item.quantity;else if(model)inventory[model]=(inventory[model]||0)+item.quantity;}
                    s.gnn.inventory=inventory;s.gnn.supportStock=supports;s.gnn.lengthMode='auto';
                    if(gnnGravityAvailable.value)s.gnn.arm=gravityArm;
                    else if(!gnnStepwise.value||gnnRendered.value||[singleLongArm,twoDropArm,oneTwoArm,oneThreeArm,oneFourArm,gravityArm].includes(s.gnn.arm)){
                        if(gnnFourCombinedAvailable.value&&s.gnn.maxLayers===0)s.gnn.arm=oneFourArm;
                        else if(gnnThreeCombinedAvailable.value&&s.gnn.maxLayers===upToThreeLayers)s.gnn.arm=oneThreeArm;
                        else if(gnnTwoAvailable.value&&s.gnn.maxLayers===exactTwoLayers)s.gnn.arm=twoDropArm;
                        else if(gnnCombinedAvailable.value&&s.gnn.maxLayers===2)s.gnn.arm=oneTwoArm;
                        else s.gnn.arm=gnnSingleAvailable.value&&s.gnn.maxLayers===1?singleLongArm:'stepwise-paired';
                    }
                    if(s.gnn.arm===singleLongArm)s.gnn.seed=singleLayerSeed();
                    if(s.gnn.startModel!=='auto'&&!inventory[s.gnn.startModel])s.gnn.startModel=inventory['4.glb']?'4.glb':'2.glb';
                    s.gnn.message='已绑定套装：'+gnnKit.value.name+'。使用整套库存重新设计，支撑也计入套装总数，允许有剩余。';
                }
                Vue.watch(()=>s.scheme.kit?.sha256||'',syncGnnKit,{immediate:true,flush:'sync'});
                function cancelGnn(clear = false) {
                    gnnEpoch++; gnnRequest?.abort(); gnnRequest=null;
                    if(s.gnn.busy||s.gnn.loading)s.gnn.message='操作已取消，可以重新生成。';
                    s.gnn.busy=false;s.gnn.loading=false;
                    if(clear){s.gnn.round=null;s.gnn.comparison=null;s.gnn.selected=0;s.gnn.error='';}
                }
                function closeGnn(){cancelGnn();s.gnn.open=false;}
                async function openGnn(){
                    s.gnn.open=true;s.gnn.error='';
                    if(!props.connected){s.gnn.error='请先在系统设置连接平台后台。';return;}
                    try{s.gnn.model=await api('/api/v1/gnn/model');
                        if(!s.gnn.model.arms?.includes(gravityArm)||!s.gnn.model.renderedGravityStart?.online)
                            throw Error('零初速 GCN 服务未就绪，请重启平台后刷新。');
                        if(gnnGravityAvailable.value)s.gnn.arm=gravityArm;
                    }
                    catch(e){s.gnn.model=null;s.gnn.error=e.message;}
                    try{
                        const response=await fetch('/gnn_inventory_refinement_v1.json',{cache:'no-store'});
                        s.gnn.verifiedIndex=response.ok?await response.json():null;
                    }catch{s.gnn.verifiedIndex=null;}
                }
                async function loadVerifiedGnn(){
                    const cached=WUI.verifiedKitResult(s.gnn.verifiedIndex,gnnKit.value,s.gnn.model,props.projectId);
                    if(!cached||s.busy||s.gnn.busy||s.gnn.loading)return;
                    const epoch=++gnnEpoch,controller=new AbortController();gnnRequest=controller;s.gnn.loading=true;s.gnn.error='';
                    const kitHash=gnnKit.value.sha256;
                    try{
                        const resource=await api('/api/v1/track-schemes/'+cached.resourceId,'GET',undefined,controller.signal);
                        if(epoch!==gnnEpoch||!s.gnn.open||gnnKit.value?.sha256!==kitHash)return;
                        if(!WUI.verifiedKitResult(s.gnn.verifiedIndex,gnnKit.value,s.gnn.model,props.projectId))throw Error('已复核方案缓存已到期。');
                        if(WCode.sha256(WCode.canonical(resource.data))!==cached.schemeSHA256||resource.data.kit?.sha256!==kitHash)throw Error('已保存方案发生变化，请重新复核。');
                        await openScheme(resource);
                        s.recordId='';s.recordVersion=1;persist();
                        s.gnn.open=false;
                        notify(`已载入套装已复核方案，实测${cached.time_s.toFixed(3)}秒。来源为多组GNN搜索和局部延长筛选，可运行滚珠仿真回放。`);
                        Vue.nextTick(()=>fitView());
                    }catch(e){if(epoch===gnnEpoch&&e.name!=='AbortError')s.gnn.error=e.message;}
                    finally{if(epoch===gnnEpoch){s.gnn.loading=false;gnnRequest=null;}}
                }
                function randomGnnInventory(){
                    if(gnnKit.value)return;
                    const models=Object.keys(s.gnn.inventory),values=crypto.getRandomValues(new Uint32Array(models.length));
                    for(let i=0;i<models.length;i++)s.gnn.inventory[models[i]]=models[i]==='MK.glb'?1:values[i]%7;
                    s.gnn.inventory[s.gnn.startModel]=Math.max(1,s.gnn.inventory[s.gnn.startModel]);
                    const total=Object.values(s.gnn.inventory).reduce((a,b)=>a+b,0);
                    const needed=gnnStepwise.value&&s.gnn.lengthMode==='auto'?2:s.gnn.target;
                    let missing=Math.max(0,needed-total);for(const model of ['4.glb',...models.filter(m=>m!=='4.glb'&&m!=='MK.glb')]){const add=Math.min(missing,100-s.gnn.inventory[model]);s.gnn.inventory[model]+=add;missing-=add;}
                    s.gnn.message='已随机填写库存；本次组合不保证找到完整候选。';
                }
                function presetGnnLayers(layers){
                    if(gnnKit.value)return;
                    const highest=layers===0?4:layers;
                    s.gnn.maxLayers=layers;s.gnn.target=layers===4?15:12;s.gnn.startModel='4.glb';
                    s.gnn.inventory={'2.glb':10,'3.glb':6,'4.glb':8,'5.glb':2,'6.glb':2,'7.glb':2,'8.glb':2,'9.glb':0,'10.glb':0,'11.glb':highest-1,'MK.glb':1};
                    if(gnnStepwise.value){s.gnn.budget=512;s.gnn.beamWidth=4;s.gnn.supportStock=72;}
                    else if(layers===0)s.gnn.budget=20000;
                    s.gnn.message=layers===0?`已填写1～4层综合示例库存、${gnnStepwise.value&&s.gnn.lengthMode==='auto'?'自动用量':'12功能块'}和总预算${s.gnn.budget}，可以继续修改；点击生成后才会运行GNN。`:`已填写${layers}层示例库存，可以继续修改；点击生成后才会运行GNN。`;
                }
                let updatingGnnScope=false;
                function setGnnScope(layers){
                    updatingGnnScope=true;
                    try{s.gnn.maxLayers=layers;}finally{updatingGnnScope=false;}
                }
                Vue.watch(()=>s.gnn.arm,(arm,previous)=>{
                    const single=s.gnn.model?.renderedSingleLayer;
                    const two=s.gnn.model?.renderedTwoLayer;
                    const mixed=arm===oneFourArm?s.gnn.model?.renderedJointFourLayers:
                        arm===oneThreeArm?s.gnn.model?.renderedCombinedThreeLayers:s.gnn.model?.renderedCombinedLayers;
                    if(arm===gravityArm&&s.gnn.model?.renderedGravityStart){
                        const gravity=s.gnn.model.renderedGravityStart;
                        setGnnScope(gravity.combinedLayers?gravityCombinedLayers:gravity.defaultMaxLayers===3?3:exactTwoLayers);
                        s.gnn.budget=gravity.combinedLayers?.defaultBudget??gravity.defaultBudget;s.gnn.lengthMode='auto';
                        s.gnn.beamWidth=gravity.defaultBeamWidth??4;s.gnn.startModel=gravity.defaultStartModel;s.gnn.seed=gravity.defaultSeed;
                    }else if([oneTwoArm,oneThreeArm,oneFourArm].includes(arm)&&mixed){
                        setGnnScope(arm===oneFourArm?0:arm===oneThreeArm?upToThreeLayers:mixed.defaultMaxLayers);s.gnn.budget=mixed.defaultBudget;
                        s.gnn.beamWidth=4;s.gnn.startModel=mixed.defaultStartModel;s.gnn.seed=mixed.defaultSeed;
                    }else if(arm===twoDropArm&&two){
                        setGnnScope(exactTwoLayers);s.gnn.budget=two.defaultBudget;
                        s.gnn.beamWidth=4;s.gnn.startModel=two.defaultStartModel;s.gnn.seed=two.defaultSeed;
                    }else if(arm===singleLongArm&&single){
                        setGnnScope(single.defaultMaxLayers);s.gnn.budget=single.defaultBudget;
                        s.gnn.beamWidth=4;s.gnn.startModel=single.defaultStartModel;s.gnn.seed=singleLayerSeed();
                    }else if(previous===singleLongArm&&single){
                        if(s.gnn.budget===single.defaultBudget)s.gnn.budget=s.gnn.model?.rendered?.defaultBudget??64;
                        if(s.gnn.seed===singleLayerSeed())s.gnn.seed=20261110;
                    }
                    if(previous===gravityArm&&arm!==gravityArm&&arm!==twoDropArm){
                        if(s.gnn.startModel==='12.glb')s.gnn.startModel='auto';
                        if(s.gnn.maxLayers===exactTwoLayers)setGnnScope(2);
                    }
                    if(previous===twoDropArm&&!gnnGravity.value&&arm!==twoDropArm&&s.gnn.maxLayers===exactTwoLayers)setGnnScope(2);
                    if(previous===oneThreeArm&&arm!==oneThreeArm&&s.gnn.maxLayers===upToThreeLayers)setGnnScope(3);
                    if(previous===oneFourArm&&arm!==oneFourArm&&s.gnn.maxLayers===0)setGnnScope(4);
                    if(gnnStepwise.value){if(s.gnn.budget<32||s.gnn.budget>2048)s.gnn.budget=512;if(s.gnn.beamWidth<1||s.gnn.beamWidth>8)s.gnn.beamWidth=4;}
                    else{if(s.gnn.budget<100)s.gnn.budget=5000;if(s.gnn.beamWidth<8)s.gnn.beamWidth=32;}
                },{flush:'sync'});
                Vue.watch(()=>s.gnn.maxLayers,(layers,previous)=>{
                    if(updatingGnnScope)return;
                    if(gnnGravity.value&&[3,exactTwoLayers,gravityCombinedLayers].includes(layers)){
                        const model=gnnSearchModel.value,combinedBudget=model?.combinedLayers?.defaultBudget;
                        if(layers===gravityCombinedLayers&&s.gnn.budget===model?.defaultBudget)s.gnn.budget=combinedBudget;
                        if(previous===gravityCombinedLayers&&s.gnn.budget===combinedBudget)s.gnn.budget=model.defaultBudget;
                        s.gnn.budget=Math.max(gnnGravityMinBudget.value,s.gnn.budget);
                        if(layers!==exactTwoLayers)s.gnn.beamWidth=Math.max(4,s.gnn.beamWidth);
                        return;
                    }
                    if(layers===0&&gnnFourCombinedAvailable.value){s.gnn.arm=oneFourArm;return;}
                    if(layers===upToThreeLayers&&gnnThreeCombinedAvailable.value){s.gnn.arm=oneThreeArm;return;}
                    if(layers===2&&gnnCombinedAvailable.value){s.gnn.arm=oneTwoArm;return;}
                    if(layers===exactTwoLayers&&gnnTwoAvailable.value){s.gnn.arm=twoDropArm;return;}
                    if(layers===1&&gnnSingleAvailable.value){s.gnn.arm=singleLongArm;return;}
                    if([singleLongArm,twoDropArm,oneTwoArm,oneThreeArm,oneFourArm].includes(s.gnn.arm))s.gnn.arm='stepwise-paired';
                },{flush:'sync'});
                Vue.watch(()=>[s.gnn.inventory,s.gnn.arm,s.gnn.startModel,s.gnn.maxLayers,s.gnn.lengthMode,s.gnn.target,s.gnn.supportStock,s.gnn.budget,s.gnn.beamWidth,s.gnn.seed],()=>cancelGnn(true),{deep:true,flush:'sync'});
                async function generateGnn(){
                    if(!gnnGravityAvailable.value||!gnnGravity.value)return;
                    if(gnnKitIssue.value){s.gnn.error=gnnKitIssue.value;return;}
                    cancelGnn(true);s.gnn.message=gnnGravity.value?'正在用 GCN 搜索并用 Bullet 验证零初速轨道…':gnnStepwise.value?'正在查询缓存；新配置将运行逐步GNN搜索…':'正在生成候选并使用旧整轨GNN排序…';
                    const epoch=gnnEpoch,controller=new AbortController();gnnRequest=controller;s.gnn.busy=true;
                    const combined=s.gnn.maxLayers===0,two=s.gnn.maxLayers===exactTwoLayers,three=s.gnn.maxLayers===upToThreeLayers;
                    const autoCompare=[gravityArm,oneTwoArm,oneThreeArm,oneFourArm].includes(s.gnn.arm);
                    const maxLayers=combined?4:three||gnnGravityCombined.value?3:two?2:s.gnn.maxLayers;
                    const body={inventory:clone(s.gnn.inventory),startModel:s.gnn.startModel,maxLayers,minimumLayers:two||gnnGravityCombined.value?2:combined||three?1:maxLayers>=3?maxLayers:1,target:s.gnn.target,
                        budget:s.gnn.budget,beamWidth:s.gnn.beamWidth,seed:s.gnn.seed,arm:s.gnn.arm,cols:12,rows:12,
                        lengthMode:'exact',structureMode:'auto',allowReuse:true,experimentalConsent:true};
                    if(gnnStepwise.value){body.inventory['1.glb']=s.gnn.supportStock;if(s.gnn.lengthMode==='auto'){body.lengthMode='auto';delete body.target;}}
                    if(gnnKit.value){body.kit={id:gnnKit.value.id,version:gnnKit.value.version,project_id:props.projectId};delete body.inventory;delete body.target;body.lengthMode='auto';}
                    try{
                        const round=await api('/api/v1/gnn/design','POST',body,controller.signal);
                        if(epoch!==gnnEpoch||!s.gnn.open)return;
                        s.gnn.round=round;s.gnn.selected=0;
                        s.gnn.message=round.entries.length?`${round.cache?.hit?'已读取缓存，':'找到'}${round.entries.length}条候选；${gnnStepwise.value?'由逐步GNN引导搭建，展示顺序不是时长排名':'已按旧整轨模型排序'}；尚未物理验证。`:'本次预算内没有找到完整候选，可调整库存、块数或预算；不代表无解。';
                        if(gnnGravity.value)s.gnn.message='已验证 '+round.diagnostics.physicsRuns+' 条路线，'+round.diagnostics.successfulCandidates+' 条按序到达 MK。'+(round.diagnostics.recoveryUsed?'本轮使用了落点补搜。':'')+(round.entries.length?'正在复核展示候选。':'可调整预算后再试。');
                        if(round.cachedComparison?.searchId===round.searchId){
                            s.gnn.comparison=round.cachedComparison;
                            const index=round.entries.findIndex(e=>e.candidateId===round.cachedComparison.bestCandidateId);
                            if(index>=0)s.gnn.selected=index;
                            s.gnn.message=round.cachedComparison.bestCandidateId?`已读取缓存，恢复${round.entries.length}条候选及已有仿真比较；已选中实测最长的${round.cachedComparison.bestSuccessfulTime_s.toFixed(3)}秒方案。`:'已读取缓存及已有仿真比较；本轮没有完整通过的候选。';
                        }
                    }catch(e){if(epoch===gnnEpoch&&e.name!=='AbortError')s.gnn.error=e.message;}
                    finally{if(epoch===gnnEpoch){s.gnn.busy=false;gnnRequest=null;}}
                    if(autoCompare&&epoch===gnnEpoch&&s.gnn.open&&s.gnn.round?.entries.length&&!s.gnn.comparison){
                        await compareGnn();
                    }
                }
                function gnnCandidateLabel(entry,n){
                    if(entry.prediction.kind!=='prefix-search')return `第${n+1}名 · ${entry.prediction.layers}层 · 分数${entry.prediction.captureProbability.toFixed(3)} · 预测${entry.prediction.predictedSuccessfulTime_s.toFixed(3)} s`;
                    const row=s.gnn.comparison?.rows.find(r=>r.candidateId===entry.candidateId);
                    const separated=entry.prediction.searchMethod==='separated-natural-drops';
                    const result=!row?(separated?'已通过初次仿真':'待物理验证'):row.label.status==='success'?'完整通过 · '+row.label.successfulEffectiveMotionTime_s.toFixed(3)+'秒':row.label.status==='failure'?'未通过':'未判定或执行错误';
                    const parts=entry.prediction.totalEntities??entry.prediction.functionalEntities;
                    const stock=entry.prediction.fullPose3d?`通行${entry.prediction.functionalEntities}块＋支撑${entry.prediction.supportEntities}块（共${parts}/16块）`:`${parts}块`;
                    const compared=row?.label.status==='success' && Number.isFinite(s.gnn.comparison?.bestSuccessfulTime_s);
                    const gap=compared?Math.max(0,s.gnn.comparison.bestSuccessfulTime_s-row.label.successfulEffectiveMotionTime_s):null;
                    const detail=separated&&gap!==null?(gap<0.0005?' · 本轮实测最长':' · 比本轮最长短 '+gap.toFixed(3)+' 秒'):'';
                    return `候选${n+1} · ${entry.prediction.actualLayers}层${separated?' · 两次下降':''} · ${stock} · ${result}${detail}`;
                }
                async function compareGnn(){
                    if(!s.gnn.round?.entries.length||s.gnn.busy||!gnnStepwise.value)return;
                    const epoch=++gnnEpoch,controller=new AbortController(),searchId=s.gnn.round.searchId;gnnRequest=controller;s.gnn.busy=true;s.gnn.error='';
                    s.gnn.comparison=null;
                    s.gnn.message='正在逐条仿真本轮候选，比较完整通过方案的真实运动时间…';
                    try{const result=await api('/api/v1/gnn/compare','POST',{searchId},controller.signal);
                        if(epoch!==gnnEpoch||!s.gnn.open||s.gnn.round?.searchId!==searchId)return;
                        s.gnn.comparison=result;
                        if(result.bestCandidateId)s.gnn.selected=s.gnn.round.entries.findIndex(e=>e.candidateId===result.bestCandidateId);
                        s.gnn.message=result.bestCandidateId?`${result.cache?.hit?'已读取缓存仿真':'已仿真'}${result.physicsRuns}条，${result.successfulCandidates}条完整通过；已选中本轮实测最长的${result.bestSuccessfulTime_s.toFixed(3)}秒方案，可载入场景。`:'本轮没有完整通过的候选；失败和未判定轨道不参与最长时间比较。';
                    }catch(e){if(epoch===gnnEpoch&&e.name!=='AbortError')s.gnn.error=e.message;}
                    finally{if(epoch===gnnEpoch){s.gnn.busy=false;gnnRequest=null;}}
                }
                async function loadBestGnn(){
                    if(!gnnBest.value||s.busy||s.gnn.busy||s.gnn.loading)return;
                    s.gnn.selected=s.gnn.round.entries.findIndex(e=>e.candidateId===gnnBest.value.candidateId);
                    await loadGnn();
                }
                async function loadGnn(){
                    const entry=gnnSelected.value;if(!entry||s.busy||s.gnn.busy||s.gnn.loading)return;
                    const epoch=++gnnEpoch,controller=new AbortController();gnnRequest=controller;s.gnn.loading=true;s.gnn.error='';
                    try{
                        const scheme=await api('/api/v1/gnn/scheme','POST',{searchId:s.gnn.round.searchId,candidateId:entry.candidateId},controller.signal);
                        if(epoch!==gnnEpoch||!s.gnn.open)return;
                        if(gnnKit.value&&scheme.kit?.sha256!==gnnKit.value.sha256)throw Error('GNN结果没有保留当前套装，已拒绝载入。');
                        const valid=WTrack.validate(scheme);valid.name=(gnnGravity.value?'零初速重力轨道 · ':entry.prediction.kind==='prefix-search'?'GNN逐步搭建 · ':'GNN推荐 · ')+entry.candidateId;
                        mark();s.scheme=valid;s.pending=null;s.recordId='';s.recordVersion=1;
                        s.selected=valid.start?.instance_id||valid.instances[0]?.id||'';s.layer='all';s.focusView=false;
                        const comparison=s.gnn.comparison?.searchId===s.gnn.round.searchId?s.gnn.comparison:null;
                        const label=comparison?.rows.find(r=>r.candidateId===entry.candidateId)?.label;
                        const physical=label?.status==='success'&&label.timeRegressionMask===true&&Number.isFinite(label.successfulEffectiveMotionTime_s)?{
                            searchId:comparison.searchId,comparisonId:comparison.comparisonId,effectiveTime_s:label.successfulEffectiveMotionTime_s,
                            isBest:comparison.bestCandidateId===entry.candidateId}:null;
                        s.gnnLoaded={candidateId:entry.candidateId,rank:s.gnn.selected+1,prediction:clone(entry.prediction),physical,schemeHash:WCode.sha256(WCode.canonical(valid))};
                        persist();s.gnn.open=false;
                        notify(gnnGravity.value?'零初速路线已载入，支撑已计入库存。可运行滚珠仿真。':valid.kit?'GNN路线已载入，保留套装库存限制，支撑也已扣减。可运行滚珠仿真或保存方案。':'GNN推荐路线已载入。点击“运行滚珠仿真”验证；点击“保存方案”存入方案库。');
                        Vue.nextTick(()=>{fitView();document.querySelector('.track-run-dock')?.scrollIntoView({behavior:'smooth',block:'start'});});
                    }catch(e){if(epoch===gnnEpoch&&e.name!=='AbortError')s.gnn.error=e.message;}
                    finally{if(epoch===gnnEpoch){s.gnn.loading=false;gnnRequest=null;}}
                }
                const activeCenter = Vue.computed(() => s.centerEntries.filter(e => e.status === 'active'));
                const stock = Vue.computed(() => { try { return WTrack.inventory(s.scheme); } catch { return null; } });
                const catalog = Vue.computed(() => {
                    const entries = props.mode === 'assembly' && s.scheme.kit ? s.scheme.kit.data.items.map(item => ({
                        id:'stock-'+WTrack.definitionKey(item.definition),name:item.name,status:'active',version:s.scheme.kit.version,
                        data:{definition:item.definition,category:'collection',description:'',thumbnail:item.thumbnail}
                    })) : s.centerEntries;
                    return entries.filter(e => (props.mode === 'center' ? e.status === s.centerStatus : e.status === 'active') &&
                        (s.family === 'all' || e.data.category === s.family) &&
                        (!s.search || (e.name+' '+(e.data.definition.model_id||'')+' '+(e.data.definition.geometry_code||'')).toLowerCase().includes(s.search.toLowerCase())));
                });
                const libraryPageCount = Vue.computed(() => Math.max(1,Math.ceil(catalog.value.length/12)));
                const pageCatalog = Vue.computed(() => catalog.value.slice((s.libraryPage-1)*12,s.libraryPage*12));
                const orderedKits = Vue.computed(() => {
                    const isFullSet = r => /^全型号16块套装 · 随机\d+（渲染版）$/.test(r.name);
                    const fullSets = s.kits.filter(isFullSet).sort((a,b)=>a.name.localeCompare(b.name,'zh-CN',{numeric:true}));
                    const others = s.kits.filter(r=>!isFullSet(r));
                    // Keep full-model sets after the example and before Standard 01.
                    const standardIndex = others.findIndex(r=>/^标准类型\s*01$/.test(r.name));
                    const exampleIndex = others.findIndex(r=>r.name==='直轨与转弯 · 16块组合示例');
                    const insertIndex = standardIndex>=0 ? standardIndex : exampleIndex+1;
                    others.splice(insertIndex,0,...fullSets);
                    return others;
                });
                const activeKits = Vue.computed(() => orderedKits.value.filter(r=>r.status==='active'));
                const visibleKits = Vue.computed(() => orderedKits.value.filter(r=>!s.kitSearch||r.name.includes(s.kitSearch)));
                const currentBlock = Vue.computed(() => s.result?.trajectory[s.frame]?.active_instance_id || null);
                function remainingFor(entry) { return stock.value ? stock.value.rows.find(row=>row.key===WTrack.definitionKey(entry.data.definition))?.remaining || 0 : null; }
                Vue.watch(()=>[s.search,s.family,s.scheme.kit],()=>{s.libraryPage=1;s.pending=null});
                const selectedEntry = Vue.computed(() => s.centerEntries.find(e => e.id === s.catalogId) || catalog.value[0] || null);
                const selected = Vue.computed(() => s.scheme.instances.find(i => i.id === s.selected));
                const selectedDefinition = Vue.computed(() => selected.value ? s.scheme.definitions[selected.value.definition_ref] : null);
                const selectedPorts = Vue.computed(() => selectedDefinition.value ? WTrack.ports(selectedDefinition.value) : []);
                const targetPorts = Vue.computed(() => {
                    const target = s.scheme.instances.find(i => i.id === s.targetId);
                    return target ? WTrack.ports(s.scheme.definitions[target.definition_ref]) : [];
                });
                const check = Vue.computed(() => {
                    try {
                        return WTrack.check(s.scheme);
                    }
                    catch (e) {
                        return { status: 'failed', connected: false, issues: [e.message], connections: [], route: [], scope: '输入检查', scheme_hash: '', physics: 'not_run' };
                    }
                });
                const readiness = Vue.computed(() => WTrack.simulationReady(s.scheme));
                const layers = Vue.computed(() => WTrack.layers(s.scheme));
                const totalHeight = Vue.computed(() => Math.max(0, ...layers.value.map(l => l.top_mm)));
                const currentLayer = Vue.computed(() => selected.value ? Math.round(WTrack.boxOf(s.scheme, selected.value).min[2] * 1000) : 0);
                const sourceNumeric = Vue.computed(() => { try {
                    return WSource.numeric(s.source);
                }
                catch {
                    return '';
                } });
                const sourceLegacy = Vue.computed(() => { try {
                    return WSource.legacy(s.source);
                }
                catch {
                    return '';
                } });
                const sourceBits = Vue.computed(() => WSource.sixInfo(s.source));
                const sourcePoints = Vue.computed(() => WSource.DATA.bodies[s.source.body].points);
                const pointStats = Vue.computed(() => WSource.pointStatistics(s.source.body));
                const facePoints = Vue.computed(() => sourcePoints.value.filter(p => s.sourceFace === 'all' || WSource.pointFace(p) === s.sourceFace));
                const pointIndices = Vue.computed(() => WSource.designPointIndices(s.source.body));
                const selectedSourcePoint = Vue.computed(() => sourcePoints.value.find(p => p.index === s.sourceFirst));
                const coincidentPoints = Vue.computed(() => WSource.coincidentPoints(s.source.body, s.sourceFirst));
                const availablePoints = Vue.computed(() => s.sourceFirst < 0 ? sourcePoints.value : sourcePoints.value.filter(p => p.index === s.sourceFirst || WSource.DATA.bodies[s.source.body].allowed_next[s.sourceFirst].includes(p.index) ||
                    WSource.DATA.bodies[s.source.body].allowed_next[p.index].includes(s.sourceFirst)));
                const sourceItems = Vue.computed(() => sourceNumeric.value ? [{ id: 'source-preview', code: sourceNumeric.value,
                        position: [0, 0, WSource.DATA.bodies[s.source.body].height_mm / 2000],
                        quaternion: WTrack.identity(), color: WUI.colors.oak }] : []);
                const previewItems = Vue.computed(() => selectedEntry.value ? entryPreview(selectedEntry.value) : []);
                const sceneItems = Vue.computed(() => {
                    const ids = s.layer === 'all' ? null : new Set(layers.value.find(l => String(l.bottom_mm) === s.layer)?.ids || []);
                    const items = WUI.trackItems(s.scheme).map(i => ({ ...i, color:i.id===currentBlock.value?'#41bbae':i.color, hidden: i.hidden || Boolean(ids && !ids.has(i.id)) }));
                    const f = s.result?.trajectory[s.frame];
                    if (f)
                        items.push({ id: 'marble', code: 'ball:' + s.scheme.ball.radius_m, position: f.p, quaternion: f.q, color: '#596e95', hidden: false });
                    return items;
                });
                const sceneMarkers = Vue.computed(() => {
                    if (!selected.value || s.busy || s.playing) return [];
                    if (s.pickMode !== 'place') return selectedPorts.value.map((port,index) => {
                        const e=WTrack.endpoint(s.scheme,{instance_id:s.selected,port_id:port.id});
                        return {id:'port:'+port.id,kind:'port',position:e.position_m,label:String(index+1),selected:s.port===port.id,
                            title:(s.pickMode==='start'?'从此开口放球：':'将此开口设为终点：')+WTrack.directionLabel(e.normal)+'，高度 '+Math.round(e.position_m[2]*1000)+' mm'};
                    });
                    const i=selected.value,box=WTrack.boxOf(s.scheme,i),d=s.pending?.data.definition||selectedDefinition.value;
                    return ['x+','x-','y+','y-','z+','z-'].map(direction=>{
                        const k='xyz'.indexOf(direction[0]),sign=direction[1]==='+'?1:-1,p=[...i.position_m];
                        p[k]=(sign>0?box.max[k]:box.min[k])+sign*.022;
                        let reason='';try{WTrack.placement(s.scheme,d,i.id,direction);if(s.pending)WTrack.assertStock(s.scheme,d)}catch(e){reason=e.message}
                        const label=(sign>0?'+':'−')+direction[0].toUpperCase();
                        return {id:'place:'+direction,kind:'arrow',origin:[...i.position_m],position:p,label,selected:s.direction===direction,
                            disabled:Boolean(reason),title:reason||('在选中积木的 '+label+' 方向'+(s.pending?'放置 '+s.pending.name:'新增积木'))};
                    });
                });
                function portLabel(port) {
                    if (!selected.value) return port.id;
                    const e=WTrack.endpoint(s.scheme,{instance_id:s.selected,port_id:port.id});
                    return WTrack.directionLabel(e.normal)+' · 高 '+Math.round(e.position_m[2]*1000)+' mm';
                }
                function selectMarker(id) {
                    if(id.startsWith('place:')){
                        s.direction=id.slice(6);s.pickMode='place';
                        if(s.pending){const entry=clone(s.pending);addDefinition(entry.data.definition);s.pending=null}
                        else notify('方向已选为 '+WTrack.placementLabels[s.direction]+'；从左侧选择积木，再点击箭头放置');
                    } else if(id.startsWith('port:')){
                        s.port=id.slice(5);endpoint(s.pickMode==='finish'?'finish':'start');s.pickMode='place';
                    }
                }
                function queueEntry(entry) {
                    WTrack.assertStock(s.scheme,entry.data.definition);
                    if(!selected.value){addDefinition(entry.data.definition);return}
                    s.pending=clone(entry);s.pickMode='place';
                    notify('已选择 '+entry.name+'；点击画面中参照积木周围的方向箭头放置');
                }
                const libraryRows = Vue.computed(() => s.library.filter(r => !s.librarySearch || (r.name + ' ' + (r.data.description || '')).includes(s.librarySearch)));
                const mm = (n) => Math.round(n * 1000);
                const preciseMM = (n) => Number((n * 1000).toFixed(3));
                const categoryName = (name) => WTrack.centerCategories[name] || { straight: '直轨', curve: '转弯', multilevel: '多层', diagnostic: '观察实验' }[name] || name;
                function entryPreview(e) {
                    const d = e.data.definition;
                    return [{ id: e.id, code: WTrack.centerGeometryKey(d),
                            position: [0, 0, WTrack.dimensions(d)[2] / 2], quaternion: WTrack.identity(), color: WUI.colors.oak }];
                }
                function persist() { storageWrite(scoped('draft'), { scheme: s.scheme, selected: s.selected, recordId: s.recordId, recordVersion: s.recordVersion }); }
                function persistDesign() { storageWrite(scoped('design'), { entry: s.sourceEntry, spec: s.source, name: s.sourceName, category: s.sourceCategory, description: s.sourceDescription }); }
                function invalidate() { s.result = null; s.plan = null; stopReplay(); }
                function mark() {
                    if (s.busy)
                        throw Error('仿真期间方案只读');
                    s.history.push(JSON.stringify(s.scheme));
                    if (s.history.length > 50)
                        s.history.shift();
                    s.future = [];
                    invalidate();
                }
                function editable() {
                    const i = selected.value;
                    if (!i)
                        throw Error('请先选择一块积木');
                    if (i.locked)
                        throw Error('该积木已锁定');
                    return i;
                }
                Vue.watch(() => s.scheme, () => {
                    const hash = WCode.sha256(WCode.canonical(s.scheme));
                    if (hash !== lastHash) {
                        lastHash = hash;
                        if(s.gnnLoaded&&s.gnnLoaded.schemeHash!==hash)s.gnnLoaded=null;
                        if (s.result && s.result.scheme_hash !== hash)
                            invalidate();
                        guard(persist);
                    }
                }, { deep: true });
                Vue.watch(() => [s.source, s.sourceName, s.sourceCategory, s.sourceDescription], persistDesign, { deep: true });
                Vue.watch(() => s.selected, () => { s.port = selectedPorts.value[0]?.id || ''; persist(); });
                Vue.watch(() => s.targetId, () => { s.targetPort = targetPorts.value[0]?.id || ''; });
                Vue.watch(() => s.catalogId, () => storageWrite(scoped('center-selection'), s.catalogId));
                async function loadKits() {
                    if(props.connected){
                        const rows=[];for(let page=1;page<=100;page++){const batch=await api('/api/v1/block-kits?project_id='+encodeURIComponent(props.projectId)+'&include_archived=true&page_size=500&page='+page);rows.push(...batch);if(batch.length<500)break}s.kits=rows;
                    }else s.kits=storageRead(scoped('kits'),WTrack.kitDefaults());
                    if(!s.kitSelection)s.kitSelection=s.scheme.kit?.id||s.kits.find(k=>WTrack.kitTotal(k.data)===k.data.capacity)?.id||'';
                }
                function editKit(record=null){
                    s.kitEdit=record?clone(record):{id:'',name:'新积木类型',version:0,status:'active',data:{schema_version:'block-kit@1',capacity:16,description:'',items:[]}};
                    s.kitError='';s.kitItemId='';
                }
                function kitAddItem(){
                    try{
                        const e=s.centerEntries.find(e=>e.id===s.kitItemId&&e.status==='active');if(!e)throw Error('请选择积木中心条目');
                        const next=clone(s.kitEdit.data),row=next.items.find(r=>WTrack.definitionKey(r.definition)===WTrack.definitionKey(e.data.definition));
                        if(row)row.quantity++;else next.items.push({definition:clone(e.data.definition),name:e.name,quantity:1,entry_id:e.id,thumbnail:e.data.thumbnail});
                        s.kitEdit.data=WTrack.validateKit(next);s.kitError='';
                    }catch(e){s.kitError=e.message}
                }
                async function saveKit(){
                    try{
                        const draft=s.kitEdit;if(!draft.name.trim())throw Error('请填写套装名称');
                        const data=WTrack.validateKit(draft.data);let record;
                        if(props.connected)record=draft.id?await api('/api/v1/block-kits/'+draft.id,'PATCH',{name:draft.name,data,expected_version:draft.version}):await api('/api/v1/block-kits','POST',{name:draft.name,data,project_id:props.projectId});
                        else{
                            const rows=storageRead(scoped('kits'),WTrack.kitDefaults()),at=rows.findIndex(r=>r.id===draft.id);
                            if(draft.id&&(at<0||rows[at].version!==draft.version))throw Error('VERSION_CONFLICT · 套装已被修改，请重新打开');
                            record={id:draft.id||newId(),name:draft.name.trim(),status:'active',version:draft.version+1,data};
                            const versions=storageRead(scoped('kit-versions'),[]);if(at>=0)versions.push(clone(rows[at]));versions.push(clone(record));storageWrite(scoped('kit-versions'),versions);
                            if(at>=0)rows[at]=record;else rows.unshift(record);storageWrite(scoped('kits'),rows);
                        }
                        s.kitEdit=null;await loadKits();s.kitSelection=record.id;notify('套装已保存；已加载的方案继续使用其冻结版本');
                    }catch(e){s.kitError=e.message}
                }
                async function archiveKit(record){
                    if(props.connected){if(record.status==='active')await api('/api/v1/block-kits/'+record.id+'?expected_version='+record.version,'DELETE');else await api('/api/v1/block-kits/'+record.id+'/restore','POST',{expected_version:record.version})}
                    else{const rows=storageRead(scoped('kits'),WTrack.kitDefaults()),row=rows.find(r=>r.id===record.id);if(!row||row.version!==record.version)throw Error('VERSION_CONFLICT · 套装已被修改');row.status=row.status==='active'?'archived':'active';row.version++;storageWrite(scoped('kits'),rows)}
                    await loadKits();
                }
                function prepareKit(record=null){
                    const row=record||s.kits.find(r=>r.id===s.kitSelection);if(!row)throw Error('请选择套装');
                    s.kitLoad=WTrack.freezeKit(row);
                }
                function applyKit(clear=false){
                    if(!s.kitLoad)throw Error('请选择套装');
                    const next=clear?WTrack.blank():clone(s.scheme);next.kit=clone(s.kitLoad);
                    const valid=WTrack.validate(next);mark();s.scheme=valid;s.history=[];s.future=[];s.pending=null;
                    if(clear){s.recordId='';s.selected='';s.scheme.name=s.kitLoad.name+' · 搭建方案'}
                    s.kitLoad=null;s.family='all';s.libraryPage=1;persist();
                    notify('套装已加载，新增与复制按明细数量扣减，删除后归还');
                    if(props.mode!=='assembly')context.emit('navigate','assembly');
                }
                function freeMaterials(){mark();s.scheme.kit=null;s.pending=null;s.kitLoad=null;s.family='all';persist();notify('已切换为自由选材')}
                function startFreeBuild(clear = false) {
                    const next = clear ? WTrack.blank() : clone(s.scheme);
                    next.kit = null;
                    if (clear) {
                        next.name = '自由搭建方案';
                        next.ball = clone(s.scheme.ball);
                    }
                    const valid = WTrack.validate(next);
                    mark();
                    s.scheme = valid;
                    s.recordId = '';
                    s.recordVersion = 1;
                    s.pending = null;
                    s.kitLoad = null;
                    s.freeBuildOpen = false;
                    s.gnnLoaded = null;
                    s.family = 'all';
                    s.search = '';
                    s.libraryPage = 1;
                    s.layer = 'all';
                    s.pickMode = 'place';
                    s.targetId = '';
                    if (clear) s.selected = '';
                    persist();
                    Vue.nextTick(fitView);
                    notify('已进入自由搭建，可从积木中心反复取用，设置起点和终点后运行滚珠仿真。保存时创建新方案。');
                }
                function exportKit(record){WUI.saveFile(record.name+'.json',JSON.stringify({schema_version:'block-kit-file@1',name:record.name,data:WTrack.validateKit(record.data)},null,2))}
                async function importKit(event){
                    const file=event.target.files?.[0];if(!file)return;if(file.size>1_000_000)throw Error('套装文件最大 1 MB');
                    const raw=JSON.parse(await file.text());if(raw.schema_version!=='block-kit-file@1')throw Error('INVALID_KIT_FILE · 套装格式不正确');
                    editKit();s.kitEdit.name=String(raw.name||'导入的套装');s.kitEdit.data=WTrack.validateKit(raw.data);event.target.value='';
                }
                async function registerImportedKit(scheme){
                    if(!props.connected||!scheme.kit)return;
                    const known=s.kits.find(k=>k.id===scheme.kit.id);
                    if(known)return;
                    const record=await api('/api/v1/block-kits','POST',{project_id:props.projectId,name:scheme.kit.name,data:scheme.kit.data});
                    scheme.kit=WTrack.freezeKit(record);await loadKits();
                }
                async function loadCenter() {
                    s.centerLoading = true;
                    try {
                        if (props.connected) {
                            const entries = [];
                            for (let page = 1; page <= 100; page++) {
                                const rows = await api('/api/v1/block-center?project_id=' + encodeURIComponent(props.projectId) + '&include_archived=true&page_size=500&page=' + page);
                                entries.push(...rows);
                                if (rows.length < 500)
                                    break;
                            }
                            s.centerEntries = entries;
                        }
                        else
                            s.centerEntries = storageRead(scoped('center'), WTrack.centerDefaults());
                        if (!s.centerEntries.some(e => e.id === s.catalogId))
                            s.catalogId = s.centerEntries.find(e => e.data.definition.model_id === 'edited/2' && e.status === 'active')?.id || s.centerEntries[0]?.id || '';
                    }
                    finally {
                        s.centerLoading = false;
                    }
                }
                async function saveCenter(entry, name, data) {
                    if (!name.trim() || name.length > 120)
                        throw Error('积木名称应为 1–120 个字符');
                    data = WTrack.validateCenterData(data);
                    let result;
                    if (props.connected) {
                        result = entry ? await api('/api/v1/block-center/' + entry.id, 'PATCH', { name, expected_version: entry.version, data }) :
                            await api('/api/v1/block-center', 'POST', { name, project_id: props.projectId, data });
                    }
                    else {
                        const entries = storageRead(scoped('center'), WTrack.centerDefaults());
                        const at = entry ? entries.findIndex(e => e.id === entry.id) : -1;
                        if (entry && (at < 0 || entries[at].version !== entry.version || entries[at].status !== 'active'))
                            throw Error('VERSION_CONFLICT · 积木状态已改变，请重新载入');
                        result = { id: entry?.id || newId(), name: name.trim(), status: 'active', version: entry ? entry.version + 1 : 1, data };
                        const versions = storageRead(scoped('center-versions'), []);
                        if (entry && !versions.some(v => v.id === entry.id && v.version === entry.version))
                            versions.push(clone(entry));
                        versions.push(clone(result));
                        storageWrite(scoped('center-versions'), versions);
                        if (at >= 0)
                            entries[at] = result;
                        else
                            entries.unshift(result);
                        storageWrite(scoped('center'), entries);
                    }
                    await loadCenter();
                    s.catalogId = result.id;
                    return result;
                }
                function editCenter(e) { s.centerEdit = clone(e); s.centerName = e.name; s.centerCategory = e.data.category; s.centerDescription = e.data.description; }
                async function saveCenterMetadata() {
                    if (!s.centerEdit)
                        return;
                    await saveCenter(s.centerEdit, s.centerName, { ...s.centerEdit.data, category: s.centerCategory, description: s.centerDescription });
                    s.centerEdit = null;
                    notify('积木信息已保存，方案中的几何引用保持不变');
                }
                async function setArchived(e, archived) {
                    if (props.connected) {
                        if (archived)
                            await api('/api/v1/block-center/' + e.id + '?expected_version=' + e.version, 'DELETE');
                        else
                            await api('/api/v1/block-center/' + e.id + '/restore', 'POST', { expected_version: e.version });
                    }
                    else {
                        const entries = storageRead(scoped('center'), WTrack.centerDefaults());
                        const current = entries.find(r => r.id === e.id);
                        if (!current || current.version !== e.version)
                            throw Error('VERSION_CONFLICT · 积木已被其他编辑修改');
                        current.status = archived ? 'archived' : 'active';
                        current.version++;
                        storageWrite(scoped('center'), entries);
                    }
                    s.removeEntry = null;
                    await loadCenter();
                    s.catalogId = catalog.value[0]?.id || '';
                    notify(archived ? '积木已移入已删除列表；已有方案保留原几何' : '积木已恢复到积木中心');
                }
                function startDesign(e = null) {
                    let spec = { body: 'full', pairs: [] };
                    if (e?.data.definition.kind === 'code')
                        spec = WSource.decode(e.data.definition.geometry_code);
                    else if (e) {
                        if (!window.confirm('此条目使用原始网格。将以相同基础尺寸创建可编辑的参数化几何草稿；保存后作为此条目的新版本，已有方案仍保留原网格。是否继续？'))
                            return;
                        const h = mm(WTrack.dimensions(e.data.definition)[2]);
                        spec.body = h === 24 ? 'half' : h === 36 ? 'threequater' : 'full';
                    }
                    const d = { entry: e ? clone(e) : null, spec, name: e?.name || '新建轨道积木', category: e?.data.category || 'custom', description: e?.data.description || '' };
                    storageWrite(scoped('design'), d);
                    context.emit('navigate', 'design');
                }
                async function saveSource() {
                    if (s.saving)
                        return;
                    s.saving = true;
                    try {
                        if (!sourceNumeric.value)
                            throw Error('请先完成合法的积木定义');
                        await WUI.getMesh(sourceNumeric.value, 'standard');
                        const data = { definition: { kind: 'code', geometry_code: sourceNumeric.value, rule_sha256: WSource.DATA.source_sha256 }, category: s.sourceCategory, description: s.sourceDescription };
                        if (s.sourceEntry?.data.source_model_id)
                            data.source_model_id = s.sourceEntry.data.source_model_id;
                        const saved = await saveCenter(s.sourceEntry, s.sourceName, data);
                        s.sourceEntry = saved;
                        persistDesign();
                        storageWrite(scoped('center-selection'), saved.id);
                        context.emit('navigate', 'assets');
                    }
                    finally {
                        s.saving = false;
                    }
                }
                async function downloadEntry() {
                    const e = selectedEntry.value;
                    if (!e)
                        return;
                    if (e.data.definition.kind === 'catalog' && !window.WEMOVE_RESOURCES) {
                        const m = WTrack.model(e.data.definition.model_id);
                        WUI.saveFile(e.name + '.glb', await WUI.resourceBytes(m.model_url), 'model/gltf-binary');
                    }
                    else
                        WUI.saveFile(e.name + '.glb', WGeo.glb(await WUI.getMesh(WTrack.centerGeometryKey(e.data.definition), 'standard')), 'model/gltf-binary');
                }
                function exportEntry() { const e = selectedEntry.value; if (e)
                    WUI.saveFile(e.name + '.json', JSON.stringify({ schema_version: 'block-center-entry@1', name: e.name, version: e.version, ...e.data }, null, 2)); }
                function undo() { if (s.busy || !s.history.length)
                    return; s.future.push(JSON.stringify(s.scheme)); s.scheme = WTrack.validate(JSON.parse(s.history.pop())); s.pending=null;invalidate();s.selected=s.scheme.instances.at(-1)?.id||''; }
                function redo() { if (s.busy || !s.future.length)
                    return; s.history.push(JSON.stringify(s.scheme)); s.scheme = WTrack.validate(JSON.parse(s.future.pop())); s.pending=null;invalidate();s.selected=s.scheme.instances.at(-1)?.id||''; }
                function addDefinition(d) {
                    WTrack.assertStock(s.scheme,d);
                    const placed = WTrack.placement(s.scheme, d, s.selected, s.direction);
                    mark();
                    const ref = WCode.sha256(WCode.canonical(d)).slice(0, 16), id = 'b_' + newId().slice(0, 8);
                    s.scheme.definitions[ref] = clone(d);
                    s.scheme.instances.push({ id, definition_ref: ref, ...placed });
                    s.scheme.build_order.push(id);
                    s.selected = id;
                    s.layer = 'all';
                    persist();
                    notify('积木已平放并贴合；可切换贴合方向继续搭建');
                    if (props.mode !== 'assembly')
                        context.emit('navigate', 'assembly');
                }
                function addEntry(e) { if (e.status !== 'active')
                    throw Error('请先恢复此积木'); addDefinition(e.data.definition); }
                function addModel(m) { addDefinition({ kind: 'catalog', model_id: m.id, model_sha256: m.sha256 }); }
                function rotateBlock(a, sign) { const i = editable(); mark(); WTrack.rotatePlaced(s.scheme, i, a, sign * Number(s.angle)); }
                function move(a, event) {
                    const i = editable(), input = event.target, n = Number(input.value);
                    if (!Number.isFinite(n) || Math.abs(n) > 10000)
                        throw Error('位置应在 ±10000 毫米内');
                    const value = Math.round(n);
                    mark();
                    i.position_m[a] = value / 1000;
                    input.value = String(value);
                }
                function duplicate() {
                    const i=editable();WTrack.assertStock(s.scheme,s.scheme.definitions[i.definition_ref]);
                    const placed = WTrack.placement(s.scheme, s.scheme.definitions[i.definition_ref], i.id, s.direction, i.quaternion_xyzw);
                    mark();
                    const next = { ...clone(i), id: 'b_' + newId().slice(0, 8), ...placed };
                    s.scheme.instances.push(next);
                    s.scheme.build_order.push(next.id);
                    s.selected = next.id;
                    s.layer = 'all';
                }
                function remove() {
                    const i = editable();
                    mark();
                    s.scheme.instances = s.scheme.instances.filter(x => x.id !== i.id);
                    s.scheme.build_order = s.scheme.build_order.filter(x => x !== i.id);
                    s.scheme.connections = s.scheme.connections.filter(c => c.source.instance_id !== i.id && c.target.instance_id !== i.id);
                    if (s.scheme.start?.instance_id === i.id)
                        s.scheme.start = null;
                    if (s.scheme.finish?.instance_id === i.id)
                        s.scheme.finish = null;
                    s.selected = s.scheme.instances[0]?.id || '';
                    s.layer = 'all';
                }
                function order(direction) {
                    const i = editable(), at = s.scheme.build_order.indexOf(i.id), to = at + direction;
                    if (to < 0 || to >= s.scheme.build_order.length)
                        return;
                    mark();
                    [s.scheme.build_order[at], s.scheme.build_order[to]] = [s.scheme.build_order[to], s.scheme.build_order[at]];
                }
                function resetRotation() { const i = editable(); mark(); WTrack.flattenPlaced(s.scheme, i); }
                function gridSnap() {
                    const i = editable();
                    mark();
                    WTrack.flattenPlaced(s.scheme, i);
                    i.position_m[0] = Math.round(i.position_m[0] / .048) * .048;
                    i.position_m[1] = Math.round(i.position_m[1] / .048) * .048;
                    i.position_m = WTrack.integerMillimeters(i.position_m);
                }
                function moveToLayer(bottomMM) {
                    const i = editable();
                    if (bottomMM < 0 || bottomMM > 9952)
                        throw Error('层底高应在 0–9952 mm 内');
                    const h = WTrack.halfExtents(s.scheme.definitions[i.definition_ref], i.quaternion_xyzw);
                    mark();
                    i.position_m[2] = Math.round(bottomMM) / 1000 + h[2];
                    i.position_m = WTrack.integerMillimeters(i.position_m);
                    s.layer = 'all';
                }
                function endpoint(which) { if (!selected.value || !s.port)
                    throw Error('请先选择积木和端口'); mark(); s.scheme[which] = { instance_id: s.selected, port_id: s.port }; notify(which === 'start' ? '滚珠释放端口已设置' : '终点已设置'); }
                function clearFinish() { mark(); s.scheme.finish = null; notify('观察模式：记录滚珠运动，不判定终点到达'); }
                function snap() {
                    const i = editable();
                    if (!s.port || !s.targetPort || !s.targetId)
                        throw Error('请选择两块积木的端口');
                    const p = WTrack.portSnap(s.scheme, i, s.port, { instance_id: s.targetId, port_id: s.targetPort });
                    mark();
                    Object.assign(i, p);
                    notify('已在平放姿态下对齐端口');
                }
                function preset(type) {
                    const previousKit=s.scheme.kit;
                    const aliases = { three: 'flat-three', curve: 'flat-curve', flat: 'stationary' };
                    const next=type==='empty'?WTrack.blank():type==='five'?WTrack.preset(5):WTrack.example(aliases[type]||type);
                    if(previousKit)next.kit=clone(previousKit);
                    const valid=WTrack.validate(next);mark();s.scheme=valid;s.pending=null;
                    s.recordId = '';
                    s.recordVersion = 1;
                    s.selected = s.scheme.start?.instance_id || s.scheme.instances[0]?.id || '';
                    s.layer = 'all';
                    persist();
                }
                async function loadLibrary() {
                    const templates = WTrack.EXAMPLES.map(e => ({ id: e.id, name: e.name, version: 1, status: 'example', data: WTrack.example(e.id), builtin: true }));
                    let saved = [];
                    if (props.connected) {
                        for (let page = 1; page <= 100; page++) {
                            const rows = await api('/api/v1/track-schemes?project_id=' + encodeURIComponent(props.projectId) + '&page_size=100&page=' + page);
                            saved.push(...rows);
                            if (rows.length < 100)
                                break;
                        }
                    }
                    else
                        saved = storageRead(scoped('library'), []);
                    s.library = [...templates, ...saved];
                }
                async function saveScheme(copy = false) {
                    const data = WTrack.validate(clone(s.scheme));
                    data.connections = check.value.connections;
                    let recordId = s.recordId;
                    if (copy) {
                        recordId = '';
                        data.scheme_id = newId();
                        data.name += ' · 副本';
                    }
                    let saved;
                    if (props.connected)
                        saved = recordId ? await api('/api/v1/track-schemes/' + recordId, 'PATCH', { expected_version: s.recordVersion, name: data.name, data }) :
                            await api('/api/v1/track-schemes', 'POST', { name: data.name, project_id: props.projectId, data });
                    else {
                        const rows = storageRead(scoped('library'), []), at = rows.findIndex(r => r.id === recordId);
                        if (at >= 0 && rows[at].version !== s.recordVersion)
                            throw Error('VERSION_CONFLICT · 方案已被其他编辑修改');
                        saved = { id: recordId || newId(), name: data.name, status: 'draft', version: at < 0 ? 1 : rows[at].version + 1, data };
                        if (at < 0)
                            rows.unshift(saved);
                        else
                            rows[at] = saved;
                        storageWrite(scoped('library'), rows);
                    }
                    s.recordId = saved.id;
                    s.recordVersion = saved.version;
                    s.scheme = saved.data;
                    persist();
                    await loadLibrary();
                    notify('方案已保存至' + (props.connected ? '项目方案库' : storageTemporary ? '临时方案库，请导出方案留存' : '当前浏览器方案库'));
                }
                async function openScheme(r) {
                    const next=clone(r.data);if(s.scheme.kit)next.kit=clone(s.scheme.kit);
                    const valid=WTrack.validate(next);await registerImportedKit(valid);
                    mark();s.scheme=valid;s.pending=null;
                    s.recordId = r.builtin ? '' : r.id;
                    s.recordVersion = r.version;
                    s.selected = s.scheme.start?.instance_id || s.scheme.instances[0]?.id || '';
                    s.libraryOpen = false;
                    s.layer = 'all';
                    persist();
                    notify(r.builtin ? '示例已作为可编辑草稿打开，保存时写入个人方案库' : '方案已载入');
                }
                function exportJSON() { const value = WTrack.validate(clone(s.scheme)); value.connections = check.value.connections; WUI.saveFile((value.name || '搭建方案') + '.json', JSON.stringify(value, null, 2)); }
                async function chooseJSON(event) {
                    const f = event.target.files?.[0];
                    if (!f)
                        return;
                    if (f.size > 2_000_000)
                        throw Error('方案 JSON 最大 2 MB');
                    s.json = await f.text();
                    s.jsonOpen = true;
                    s.jsonError = '';
                }
                async function importJSON() {
                    try {
                        const raw=JSON.parse(s.json);if(s.scheme.kit)raw.kit=clone(s.scheme.kit);
                        const data=WTrack.validate(raw);await registerImportedKit(data);
                        mark();
                        s.scheme = data;
                        s.recordId = '';
                        s.selected = data.instances[0]?.id || '';
                        s.jsonOpen = false;
                        s.layer = 'all';
                        persist();
                        notify('方案已通过引用与位姿校验，可继续编辑或运行滚珠');
                    }
                    catch (e) {
                        s.jsonError = e.message;
                    }
                }
                function stopReplay() { clearInterval(timer); s.playing = false; }
                function replay(fromCurrent = false) {
                    if (!s.result?.trajectory.length)
                        return;
                    stopReplay();
                    if (!fromCurrent || s.frame >= s.result.trajectory.length - 1) s.frame = 0;
                    s.playing = true;
                    const startTime = s.result.trajectory[s.frame].t;
                    const started = performance.now();
                    timer = window.setInterval(() => {
                        if (!s.result) {
                            stopReplay();
                            return;
                        }
                        const t = startTime + (performance.now() - started) / 1000 * s.playbackRate;
                        while (s.frame < s.result.trajectory.length - 1 && s.result.trajectory[s.frame + 1].t <= t)
                            s.frame++;
                        if (s.frame >= s.result.trajectory.length - 1)
                            stopReplay();
                    }, 20);
                }
                function togglePlayback() { if (s.playing) stopReplay(); else replay(true); }
                function fitView() { s.fitKey++; }
                function toggleFocus() { s.focusView = !s.focusView; Vue.nextTick(fitView); }
                const playbackTime = Vue.computed(() => s.result?.trajectory[s.frame]?.t || 0);
                const passedGoal = Vue.computed(() => s.result?.goal_event && playbackTime.value >= s.result.goal_event.t);
                Vue.watch(() => s.playbackRate, () => { if (s.playing) replay(true); });
                async function simulate() {
                    if (!readiness.value.ready)
                        throw Error(readiness.value.reason);
                    stopReplay();
                    s.result = null;
                    s.scheme.connections = check.value.connections;
                    s.scheme=WTrack.validate(clone(s.scheme));
                    const frozen=clone(s.scheme);
                    s.busy = true;
                    s.progress = 0;
                    s.layer = 'all';
                    s.frame = 0;
                    s.message = '';
                    Vue.nextTick(()=>{fitView();document.querySelector('.track-run-dock')?.scrollIntoView({behavior:'smooth',block:'start'})});
                    try {
                        if (props.connected) {
                            const job = await api('/api/v1/marble-simulation-jobs', 'POST', { project_id: props.projectId, scheme: frozen });
                            for (let n = 0; n < 240; n++) {
                                await new Promise(r => setTimeout(r, 500));
                                const state = await api('/api/v1/jobs/' + job.id);
                                if (disposed)
                                    return;
                                s.progress = state.progress;
                                if (state.status === 'failed')
                                    throw Error(state.error?.message || '仿真任务失败');
                                if (state.status === 'canceled')
                                    throw Error('仿真已取消');
                                if (state.status === 'succeeded') {
                                    const result = state.result.outputs.simulation;
                                    result.simulation_job_id = job.id;
                                    s.result = result;
                                    replay();
                                    return;
                                }
                            }
                            throw Error('请在任务中心查询长时间运行的仿真');
                        }
                        throw Error('请连接平台后端运行 Bullet 滚珠仿真');
                    }
                    finally {
                        s.busy = false;
                    }
                }
                function exportReport() { if (!s.result)
                    throw Error('请先运行滚珠仿真'); WUI.saveFile('marble-simulation.json', JSON.stringify({ scheme: s.scheme, geometry_check: check.value, simulation: s.result }, null, 2)); }
                async function buildPlan() {
                    if (!s.result?.reached)
                        throw Error('请先运行并完成滚珠到达验证');
                    const issues = WTrack.structuralIssues(s.scheme);
                    if (issues.length)
                        throw Error(issues.join('；'));
                    s.plan = WTrack.buildPlan(s.scheme);
                    if (props.connected)
                        await api('/api/v1/track-build-plans', 'POST', { project_id: props.projectId, scheme: s.scheme, simulation_job_id: s.result.simulation_job_id });
                    WUI.saveFile('build-plan.json', JSON.stringify(s.plan, null, 2));
                    notify('已导出搭建计划草稿；机器人执行需独立审核与验证');
                }
                function aiRequest() {
                    return { schema_version: 'assembly-ai-request@1', project_id: props.projectId, prompt: s.aiPrompt, seed: 42,
                        target: { start: s.scheme.start, finish: s.scheme.finish }, initial_scheme: clone(s.scheme),
                        inventory:s.scheme.kit?{kit:clone(s.scheme.kit),remaining:clone(stock.value.rows)}:null,
                        catalog: (s.scheme.kit?s.scheme.kit.data.items.map((item,n)=>({id:item.entry_id||('kit-item-'+n),version:s.scheme.kit.version,name:item.name,data:{definition:item.definition}})):activeCenter.value).map(e => ({ entry_id: e.id, entry_version: e.version, name: e.name, definition: e.data.definition,
                            dimensions_m: WTrack.dimensions(e.data.definition), ports: WTrack.ports(e.data.definition) })),
                        constraints: { footprint_m: [.048, .048], world_frame: 'world', unit: 'm', position_step_m: .001, rotation_step_degrees: 90,
                            max_instances: s.scheme.kit?s.scheme.kit.data.capacity:100, enforce_inventory:Boolean(s.scheme.kit), allow_multilevel: true, require_supports: true, allow_free_flight: true, require_marble_arrival: true },
                        output_schema: 'wemove-track-scheme@1' };
                }
                function exportAI() { WUI.saveFile('assembly-ai-request.json', JSON.stringify(aiRequest(), null, 2)); }
                async function callAI() {
                    if (!props.connected)
                        throw Error('请先连接平台后台；也可导出 AI 请求 JSON');
                    s.busy = true;
                    try {
                        const task = await api('/api/v1/assembly-ai-jobs', 'POST', aiRequest());
                        for (let n = 0; n < 180; n++) {
                            await new Promise(r => setTimeout(r, 1000));
                            const j = await api('/api/v1/jobs/' + task.id);
                            if (disposed)
                                return;
                            if (j.status === 'failed')
                                throw Error(j.error?.message || 'AI 搭建失败');
                            if (j.status === 'succeeded') {
                                s.busy = false;
                                mark();
                                s.scheme = WTrack.validate(j.result.outputs.scheme);
                                s.recordId = '';
                                s.layer = 'all';
                                notify('AI 草稿已载入，请检查支撑并运行滚珠仿真');
                                s.aiOpen = false;
                                return;
                            }
                            if (j.status === 'canceled')
                                throw Error('AI 任务已取消');
                        }
                        throw Error('请在任务中心查询 AI 任务状态');
                    }
                    finally {
                        s.busy = false;
                    }
                }
                function sourceMark() { s.sourceHistory.push(JSON.stringify(s.source)); if (s.sourceHistory.length > 50)
                    s.sourceHistory.shift(); s.sourceFuture = []; }
                function sourceUndo(redo = false) {
                    const from = redo ? s.sourceFuture : s.sourceHistory, to = redo ? s.sourceHistory : s.sourceFuture;
                    if (!from.length)
                        return;
                    to.push(JSON.stringify(s.source));
                    s.source = JSON.parse(from.pop());
                    s.sourceFirst = s.sourceSecond = -1;
                }
                function changeBody(event) {
                    const body = event.target.value;
                    if (s.source.pairs.length && !window.confirm('切换形状会清空当前轨道草稿，是否继续？')) {
                        event.target.value = s.source.body;
                        return;
                    }
                    sourceMark();
                    s.source = { body, pairs: [] };
                    s.sourceFirst = s.sourceSecond = -1;
                }
                function sourcePoint(index) {
                    if (s.sourceFirst < 0) {
                        s.sourceFirst = index;
                        s.sourceSecond = -1;
                    }
                    else if (index === s.sourceFirst)
                        s.sourceFirst = -1;
                    else {
                        s.sourceSecond = index;
                        addPair();
                    }
                }
                function addPair() {
                    const next = WSource.validate({ body: s.source.body, pairs: [...s.source.pairs, [Number(s.sourceFirst), Number(s.sourceSecond)]] });
                    sourceMark();
                    s.source = next;
                    s.sourceFirst = s.sourceSecond = -1;
                    notify('轨道已加入参数化几何草稿');
                }
                function removePair(index) { sourceMark(); s.source.pairs.splice(index, 1); }
                function decodeSource() { const spec = WSource.decode(s.sourceInput, s.source.body); sourceMark(); s.source = spec; s.sourceFirst = s.sourceSecond = -1; notify('已还原基础形状和全部轨道特征'); }
                async function copyText(text) {
                    try {
                        await navigator.clipboard.writeText(text);
                        notify('已复制');
                    }
                    catch {
                        s.sourceInput = text;
                        notify('编码已填入输入框，可选中复制');
                    }
                }
                async function exportSourceMesh() { WUI.saveFile((s.sourceName || 'block') + '.glb', WGeo.glb(await WUI.getMesh(sourceNumeric.value, 'standard')), 'model/gltf-binary'); }
                function parseSix() { s.sixOutput = WSource.sixDecode(s.sixInput, s.sixRepresentation); }
                function endpointText(e) { return e ? e.instance_id + ' / ' + e.port_id : '未设置'; }
                function flightCount() { return Array.isArray(s.result?.transitions) ? s.result.transitions.length : 0; }
                Vue.onMounted(() => { s.port = selectedPorts.value[0]?.id || ''; guard(loadCenter); guard(loadLibrary);guard(loadKits); });
                Vue.onBeforeUnmount(() => { disposed = true; cancelGnn(); stopReplay(); persist(); if (props.mode === 'design')
                    persistDesign(); });
                return { s, WTrack, WSource, stock, gnnKit, gnnRendered, gnnSingleAvailable, gnnTwoAvailable, gnnCombinedAvailable, gnnThreeCombinedAvailable, gnnFourCombinedAvailable, gnnGravity, gnnGravityAvailable, gnnGravityCombined, gnnGravityMinBudget, gnnGravityModelName, gravityCombinedLayers, exactTwoLayers, upToThreeLayers, gnnKitIssue, currentBlock, remainingFor, sceneMarkers, selectMarker, portLabel, queueEntry, pageCatalog, libraryPageCount, activeKits, visibleKits, loadKits,editKit,kitAddItem,saveKit,archiveKit,prepareKit,applyKit,freeMaterials,startFreeBuild,exportKit,importKit, activeCenter, catalog, selectedEntry, selected, selectedDefinition, selectedPorts, targetPorts,
                    check, readiness, layers, totalHeight, currentLayer, sourceNumeric, sourceLegacy, sourceBits, sourcePoints, pointStats,
                    facePoints, pointIndices, selectedSourcePoint, coincidentPoints, availablePoints, sourceItems, previewItems, sceneItems, libraryRows,
                    assetURL: WUI.assetURL, mm, preciseMM, categoryName, entryPreview, guard, notify, loadCenter, editCenter, saveCenterMetadata, setArchived, startDesign,
                    saveSource, downloadEntry, exportEntry, addEntry, addModel, rotateBlock, move, duplicate, remove, order, resetRotation, gridSnap, moveToLayer,
                    endpoint, clearFinish, snap, preset, undo, redo, saveScheme, openScheme, loadLibrary, exportJSON, chooseJSON, importJSON,
                    simulate, replay, stopReplay, togglePlayback, fitView, toggleFocus, playbackTime, passedGoal, exportReport, buildPlan, exportAI, callAI, sourceUndo, changeBody, sourcePoint, addPair, removePair,
                    decodeSource, copyText, exportSourceMesh, parseSix, endpointText, flightCount, aiRequest,
                    openGnn,closeGnn,cancelGnn,generateGnn, compareGnn, gnnCandidateLabel,loadGnn,loadBestGnn,loadVerifiedGnn,gnnVerified,randomGnnInventory,presetGnnLayers,gnnSelected,gnnBest,gnnStepwise,gnnSearchModel };
            },
            template: WUI.TRACK_TEMPLATE
        });
    }
    WUI.trackWorkspace = trackWorkspace;
})(WUI || (WUI = {}));
