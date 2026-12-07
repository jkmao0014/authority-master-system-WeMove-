namespace WUI {
  type Sample = {id:number;split:string;target:string;status:string;time:number|null;blocks:number|null;
    layers:number|null;step:number;model:string;path:string;complete:boolean;layout:string};
  type Block = {id:string;model:string;position:WCode.Vec3;rotation:[number,number,number,number]};
  type Visit = {id:string;input:string|null;output:string|null};
  type Catalogue = {version:string;counts:Record<string,number>;chunkSize:number;rows:Sample[]};
  type Detail = {id:number; route:{blocks:Block[];visits:Visit[];ball:WTrack.Scheme['ball']|null}|null;
    action:{blocks:Block[];selected:string|null;models:string[];inventory:number[]};
    through:number|null;budget:number|null;attempts:number|null;sourceLabel:string};
  export function trainingBrowser(){
    return Vue.defineComponent({
      setup(){
        const catalogue=Vue.ref<Catalogue|null>(null), detail=Vue.ref<Detail|null>(null);
        const selected=Vue.ref<Sample|null>(null), error=Vue.ref(''), previewError=Vue.ref('');
        const view=Vue.ref('route'), activeLayer=Vue.ref('all'), axes=Vue.ref(false), fit=Vue.ref(0), page=Vue.ref(1);
        const filters=Vue.reactive({query:'',split:'train',target:'all',status:'reached_mk',layers:'all',blocks:'15',unique:true,sort:'time'});
        const statusLabels:Record<string,string>={reached_mk:'完整跑通',failed_in_tested_layout:'仿真未通过',
          no_success_found_in_search_budget:'预算内未找到',outcome_unconfirmed:'结果待确认'};
        const splitLabels:Record<string,string>={train:'训练集',validation:'验证集',test:'测试集'};
        const targetLabels:Record<string,string>={direct:'直接接 MK',continuation:'继续搭建'};
        const modelIds=Array.from({length:12},(_,i)=>String(i+1)).concat('MK');
        const pageSize=18, chunks=new Map<number,Promise<Detail[]>>();
        const exit=new AbortController();
        let selectionRevision=0;
        const filtered=Vue.computed(()=>{
          const q=filters.query.trim().toLowerCase();
          const sequence=q.replace(/[→>\-、,\s]+/g,' → ');
          const matches=(catalogue.value?.rows??[]).filter(r=>
            (filters.split==='all'||r.split===filters.split)&&
            (filters.target==='all'||r.target===filters.target)&&
            (filters.status==='all'||r.status===filters.status)&&
            (filters.layers==='all'||r.layers===Number(filters.layers))&&
            (filters.blocks==='all'||(filters.blocks==='15'?(r.blocks??0)>=15:
              filters.blocks==='short'?(r.blocks??Infinity)<=3:filters.blocks==='4–8'?(r.blocks??0)>=4&&(r.blocks??0)<=8:
              filters.blocks==='9–14'?(r.blocks??0)>=9&&(r.blocks??0)<=14:r.blocks===Number(filters.blocks)))&&
            (!q||r.path.toLowerCase().includes(sequence)||r.layout.toLowerCase().startsWith(q)||String(r.id)===q));
          if(filters.sort==='time')matches.sort((a,b)=>(b.time??-1)-(a.time??-1)||a.id-b.id);
          if(filters.sort==='blocks')matches.sort((a,b)=>(b.blocks??-1)-(a.blocks??-1)||a.id-b.id);
          if(!filters.unique||q)return matches;
          const seen=new Set<string>();
          return matches.filter(row=>{
            if(!row.complete)return true;
            const key=row.split+':'+row.target+':'+row.layout;
            if(seen.has(key))return false;
            seen.add(key);
            return true;
          });
        });
        const pages=Vue.computed(()=>Math.max(1,Math.ceil(filtered.value.length/pageSize)));
        const visible=Vue.computed(()=>filtered.value.slice((page.value-1)*pageSize,page.value*pageSize));
        const preview=Vue.computed(()=>view.value==='route'&&detail.value?.route?detail.value.route.blocks:detail.value?.action.blocks??[]);
        const heights=Vue.computed(()=>[...new Set(preview.value.map(b=>b.position[2]))].sort((a,b)=>a-b));
        const inventory=Vue.computed(()=>modelIds.map((model,i)=>({model,count:detail.value?.action.inventory[i]}))
          .filter(row=>row.count!==undefined&&row.count>0));
        const items=Vue.computed<ViewItem[]>(()=>{
          const chosen=detail.value;
          if(!chosen)return [];
          const route=view.value==='route'?chosen.route:null;
          const offset=route||!heights.value.length?0:.024-heights.value[0];
          return preview.value.map(b=>({id:b.id,code:'catalog:rendered/'+b.model,
            position:[b.position[0],b.position[1],b.position[2]+offset],quaternion:b.rotation,
            hidden:activeLayer.value!=='all'&&b.position[2]!==Number(activeLayer.value),
            color:route?(b.id===route.visits[0]?.id?'#8465bc':b.id===route.visits.at(-1)?.id?'#3aa79c':colors.oak):
              b.id===chosen.action.selected?'#8465bc':colors.oak}));
        });
        async function select(row:Sample){
          selected.value=row;detail.value=null;previewError.value='';activeLayer.value='all';
          const seq=++selectionRevision, data=catalogue.value!;
          const chunk=Math.floor((row.id-1)/data.chunkSize);
          try{
            if(!chunks.has(chunk)){
              const job=fetch('training-data/'+encodeURIComponent(data.version)+'/samples-'+chunk+'.json',{signal:exit.signal})
                .then(async res=>{if(!res.ok)throw Error('样本文件无法读取');return await res.json() as Detail[];})
                .catch(err=>{chunks.delete(chunk);throw err;});
              chunks.set(chunk,job);
              if(chunks.size>12)chunks.delete(chunks.keys().next().value!);
            }
            const match=(await chunks.get(chunk)!).find(d=>d.id===row.id);
            if(seq!==selectionRevision||exit.signal.aborted)return;
            if(!match)throw Error('这条记录缺少预览数据');
            detail.value=match;view.value=match.route?'route':'action';fit.value++;
          }catch(err){if(seq===selectionRevision&&!exit.signal.aborted)previewError.value=(err as Error).message;}
        }
        function clearFilters(){
          Object.assign(filters,{query:'',split:'all',target:'all',status:'all',layers:'all',blocks:'all',unique:false,sort:'id'});
        }
        function changeView(mode:string){
          view.value=mode;activeLayer.value='all';fit.value++;
        }
        function saveScheme(){
          const route=detail.value?.route, row=selected.value;
          if(!route||!row)return;
          try{
            const definitions=Object.fromEntries([...new Set(route.blocks.map(b=>b.model))].map(m=>{
              const id='rendered/'+m;
              return [id,{kind:'catalog',model_id:id,model_sha256:WTrack.model(id).sha256}];
            }));
            const name='训练样本 '+row.id;
            const endpoint=(v:Visit)=>({instance_id:v.id,port_id:v.input});
            const scheme=WTrack.validate({schema_version:'wemove-track-scheme@1',scheme_id:'training-sample-'+row.id,
              name,category:'custom',revision:1,world_frame:'world',unit:'m',description:'训练集归档方案',
              definitions,instances:route.blocks.map(b=>({id:b.id,definition_ref:'rendered/'+b.model,
                position_m:b.position,quaternion_xyzw:b.rotation})),
              build_order:[...route.blocks].sort((a,b)=>a.position[2]-b.position[2]).map(b=>b.id),
              start:endpoint(route.visits[0]),finish:endpoint(route.visits.at(-1)!),
              connections:[],ball:route.ball??{radius_m:.008,initial_speed_mps:0,friction:.2,restitution:.05}});
            scheme.connections=WTrack.check(scheme).connections;
            saveFile(name+'.json',JSON.stringify(scheme,null,2));
          }catch(e){previewError.value=(e as Error).message;}
        }
        function saveLabel(){
          if(selected.value&&detail.value)saveFile('训练标签-'+selected.value.id+'.json',
            JSON.stringify({sample:selected.value,details:detail.value},null,2));
        }
        Vue.watch(()=>Object.values(filters),()=>{page.value=1;});
        Vue.watch(()=>visible.value,rows=>{
          if(!rows.length){selectionRevision++;selected.value=null;detail.value=null;return;}
          if(!rows.some(r=>r.id===selected.value?.id))void select(rows[0]);
        });
        Vue.onMounted(async ()=>{
          try{
            const res=await fetch('training-data/index.json',{cache:'no-cache',signal:exit.signal});
            if(!res.ok)throw Error('训练集索引暂不可用');
            catalogue.value=await res.json();
          }catch(e){if(!exit.signal.aborted)error.value=(e as Error).message;}
        });
        Vue.onBeforeUnmount(()=>exit.abort());
        return {catalogue,detail,selected,error,previewError,view,activeLayer,axes,fit,filters,page,pages,filtered,visible,
          splitLabels,targetLabels,statusLabels,heights,items,inventory,select,clearFilters,changeView,saveScheme,saveLabel};
      },
      template: `
        <div class="training-browser">
          <div v-if="error" class="notice error-notice" role="alert">{{error}}</div>
          <p v-else-if="!catalogue" role="status">正在读取训练集…</p>
          <template v-else>
            <section class="card training-filters">
              <div class="training-overview">
                <p><strong>{{catalogue.counts.train.toLocaleString('zh-CN')}}</strong> 个训练动作 <span>·</span> {{catalogue.counts.validation}} 个验证动作 <span>·</span> {{catalogue.counts.test}} 个测试动作</p>
                <button class="button secondary" @click="clearFilters">清除筛选</button>
              </div>
              <div class="training-filter-fields">
                <label class="training-search">搜索<input v-model="filters.query" type="search" placeholder="编号、方案 ID 或积木顺序"></label>
                <label>数据划分<select v-model="filters.split"><option value="all">全部划分</option><option v-for="(title,key) in splitLabels" :value="key">{{title}}</option></select></label>
                <label>标签<select v-model="filters.target"><option value="all">全部标签</option><option v-for="(title,key) in targetLabels" :value="key">{{title}}</option></select></label>
                <label>仿真结果<select v-model="filters.status"><option value="all">全部结果</option><option v-for="(title,key) in statusLabels" :value="key">{{title}}</option></select></label>
                <label>层数<select v-model="filters.layers"><option value="all">全部层数</option><option value="1">单层</option><option value="2">二层</option><option value="3">三层</option></select></label>
                <label>总块数<select v-model="filters.blocks"><option value="all">全部块数</option><option value="short">2～3 块</option><option value="4–8">4～8 块</option><option value="9–14">9～14 块</option><option value="15">15～16 块</option><option value="16">16 块</option></select></label>
                <label>排序<select v-model="filters.sort"><option value="time">用时从长到短</option><option value="blocks">块数从多到少</option><option value="id">按样本编号</option></select></label>
              </div>
              <label class="training-dedupe"><input type="checkbox" v-model="filters.unique">同一数据划分和标签下，合并相同完整方案</label>
            </section>
            <div class="training-layout" v-if="filtered.length">
              <section class="card training-list" aria-label="样本列表">
                <div class="training-list-heading" role="status">显示 {{filtered.length.toLocaleString('zh-CN')}} 项</div>
                <div class="training-results">
                <button v-for="row in visible" :key="row.id" class="training-sample" :class="{selected:row.id===selected?.id}" :aria-pressed="row.id===selected?.id" @click="select(row)">
                  <span><strong>样本 {{row.id}}</strong><b v-if="row.time!==null">{{row.time.toFixed(3)}} s</b></span>
                  <small>{{targetLabels[row.target]}} · {{statusLabels[row.status]}}</small>
                  <small>{{row.layers ? row.layers+' 层' : '层数未知'}} · {{row.blocks ? row.blocks+' 块' : '块数未知'}} <template v-if="row.complete">· 有完整方案</template></small>
                </button>
                </div>
                <div class="training-pagination"><button class="button secondary" :disabled="page<=1" @click="page--">上一页</button><span>{{page}} / {{pages}}</span><button class="button secondary" :disabled="page>=pages" @click="page++">下一页</button></div>
              </section>
              <section v-if="selected" class="card training-inspector" aria-label="样本详情">
                <div class="training-inspector-head">
                  <div><small>{{splitLabels[selected.split]}} · {{targetLabels[selected.target]}}</small><h2>样本 {{selected.id}}</h2></div>
                  <span class="badge" :class="selected.status==='reached_mk'?'green':'neutral'">{{statusLabels[selected.status]}}</span>
                </div>
                <p v-if="previewError" role="alert" class="notice error-notice">{{previewError}}</p>
                <p v-if="!detail&&!previewError" role="status">正在加载三维预览…</p>
                <template v-if="detail">
                  <div class="training-view-tools">
                    <button class="button secondary" v-if="detail.route" :aria-pressed="view==='route'" @click="changeView('route')">完整轨道</button>
                    <button class="button secondary" :aria-pressed="view==='action'" @click="changeView('action')">当前搭建动作</button>
                    <label>显示层<select v-model="activeLayer" @change="fit++"><option value="all">全部层</option><option v-for="(height,i) in heights" :value="String(height)">第 {{i+1}} 层</option></select></label>
                    <button class="button secondary" @click="fit++">恢复视图</button>
                  </div>
                  <div class="training-scene"><scene-view :items="items" :axes="axes" :fit-key="fit"></scene-view></div>
                  <p class="training-legend" v-if="view==='route'"><span class="dot purple-dot"></span>起点 <span class="dot training-green"></span>终点</p>
                  <p class="training-legend" v-else><span class="dot purple-dot"></span>本步所选积木<span v-if="!detail.route"> · 此记录可查看搭建动作</span></p>
                  <dl class="training-facts">
                    <div><dt>动作</dt><dd>第 {{selected.step}} 步 · {{selected.model}} 号</dd></div>
                    <div><dt>成功用时</dt><dd>{{selected.time===null?'—':selected.time.toFixed(3)+' 秒'}}</dd></div>
                    <div><dt>完整方案用量（含支撑）</dt><dd>{{selected.blocks===null?'—':selected.blocks+' 块'}}</dd></div>
                    <div><dt>通行标签</dt><dd>{{detail.through===null?'待确认':detail.through===1?'通过':'未通过'}}</dd></div>
                    <div v-if="detail.budget!==null"><dt>续搭预算</dt><dd>{{detail.budget}} 次</dd></div>
                  </dl>
                  <p class="training-path"><strong>{{view==='route'?'完整轨道通行顺序':'当前搭建顺序'}}</strong> {{view==='route'?selected.path:detail.action.models.join(' → ')}}</p>
                  <details class="training-stock"><summary>库存与样本标识</summary><p>{{inventory.map(r=>r.model+' × '+r.count).join(' · ')}}</p><code>{{selected.layout}}</code></details>
                  <div class="button-group">
                    <button v-if="detail.route" class="button primary" @click="saveScheme">下载方案 JSON</button>
                    <button class="button secondary" @click="saveLabel">下载标签 JSON</button>
                  </div>
                </template>
              </section>
            </div>
            <section v-else class="card training-empty"><h2>没有符合筛选条件的样本</h2><button class="button secondary" @click="clearFilters">清除筛选</button></section>
          </template>
        </div>`
    });
  }
}
