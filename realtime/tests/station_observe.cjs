const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

// Load the actual page logic, suppressing startup and drawing. No real HTTP calls.
const page = fs.readFileSync(path.join(__dirname, '../navigation/station.html'), 'utf8');
const app = page.split('<script>')[1].split('init().catch(')[0];

function viewer() {
  const ids = new Map();
  const node = id => {
    if (!ids.has(id)) ids.set(id, {dataset:{}, value:'', classList:{toggle(){}}, setAttribute(){}, getContext(){}});
    return ids.get(id);
  };
  const context = vm.createContext({
    document: {getElementById:node, querySelector:node, querySelectorAll:()=>[node('go')]},
    Image: class {}, setTimeout(){},
  });
  const run = code => vm.runInContext(code, context);
  run(app + "\n draw=fit=()=>{}; map={places:[], live:false, observe:true};");
  async function status(value) {
    context.api = async () => {
      if (value === 'offline') throw new Error('disconnected');
      return {ready:value, pose:value ? [0,0,0] : null};
    };
    await run('status()');
  }
  return {context, node, run, status};
}

for (const stale of [false, 'offline']) {
  test('Discard a late preview after a ' + (stale ? 'failed status request' : 'stale pose'), async () => {
    const {context, node, run, status} = viewer();
    await status(true);
    let finish;
    context.api = () => new Promise(resolve => { finish=resolve; });
    const pending = run("go('A')");
    await status(stale);
    assert.equal(node('go').disabled, true);
    assert.equal(run('plan'), null);
    await status(true);
    assert.equal(node('go').disabled, false);
    const preview = name => ({name,x:1,y:2,yaw:0,length:3,path:[],message:name});
    context.api = async () => preview('B');
    await run("go('B')");
    finish(preview('A'));
    await pending;
    assert.equal(run('plan.name'), 'B');
    assert.equal(node('feedback').textContent, 'B');
  });
}


test('Track one read-only target, hide a blocked route, recover and discard late updates', async () => {
  const {context, node, run, status} = viewer();
  run('map.tracking=true');
  await status(true);
  const route = {name:'A',x:1,y:2,yaw:0,length:3,path:[],message:'ok'};
  const ready = {ready:true,pose:[0,0,0]};
  let next;
  context.api = async (url,body) => {
    assert.equal(url, 'status');
    assert.equal(body.preview, 'A');
    return next;
  };
  await run("go('A')");
  next = {...ready,preview:route};
  await run('status()');
  assert.equal(run('plan.name'), 'A');
  next = {...ready,blocked:'blocked'};
  await run('status()');
  assert.equal(run('plan'), null);
  assert.equal(run('selected'), 'A');
  assert.equal(node('feedback').textContent, 'blocked');
  next = {...ready,preview:route};
  await run('status()');
  assert.equal(run('plan.name'), 'A');
  let finish;
  next = new Promise(resolve => { finish=resolve; });
  const pending=run('status()');
  await node('cancel').onclick();
  finish({...ready,preview:route});
  await pending;
  assert.equal(run('selected'), '');
  assert.equal(run('plan'), null);
  await run("go('A')");
  await status(false);
  await status(true);
  assert.equal(run('selected'), '');
  assert.equal(run('plan'), null);
});

test('A restarted server with a different saved frame cannot draw on the old map', async () => {
  const {run,context,node} = viewer();
  run("map.tracking=true;map.frame='one';ready=true;selected='A'");
  context.api = async () => ({ready:true,frame:'two',pose:[0,0,0]});
  await run('status()');
  assert.equal(run('ready'), false);
  assert.equal(run('pose'), null);
  assert.equal(run('selected'), '');
  assert.match(node('message').textContent,/刷新/);
});

function dispatch() {
  const {context, node, run}=viewer();
  run("map={live:true,frame:'office',places:[{name:'A',x:1,y:2}]};pageId='original'");
  const requests=[];
  const replies={
    status:{ready:true,frame:'office',pose:[0,0,0],revision:'first',stamp:7,mode:'待命'},
    goto:{name:'A',message:'已提交'},
    stop:{ok:true,control:true,mapping:true,message:'运动许可已关闭，已撤销目标'},
  };
  context.api=async (url,body)=>{
    requests.push([url,body?JSON.parse(JSON.stringify(body)):null]);
    const value=replies[url];
    if(value instanceof Error)throw value;
    return value;
  };
  return {node,run,requests,replies,poll:()=>run('status()'),go:()=>run("go('A')"),stop:()=>node('stop').onclick()};
}

test('One click submits the last server stamp and cannot be repeated before fresh status', async () => {
  const {requests,run,poll,go}=dispatch();
  await poll();
  await Promise.all([go(),go()]);
  await go();
  assert.deepEqual(requests,[
    ['status',{page:'original'}],
    ['goto',{name:'A',live:true,page:'original',revision:'first',stamp:7}],
  ]);
  assert.equal(run('ready'),false);
  await poll();
  assert.equal(run('ready'),true);
});

test('A new trip hides the old arrival while its receipt is in flight', async () => {
  const {node,run,replies,poll}=dispatch();
  run("map.places.push({name:'B',x:3,y:4})");
  Object.assign(replies.status,{name:'A',goal_id:7,mode:'已到达',length:0,path:[[1,2]],has_goal:true});
  await poll();
  assert.match(node('detail').textContent,/#7/);
  assert.match(node('feedback').textContent,/核对站位/);
  let accept;
  replies.goto=new Promise(resolve=>{accept=resolve});
  const pending=run("go('B')");
  await poll();
  assert.match(node('trip').textContent,/提交.*B/);
  assert.equal(run('plan'),null);
  assert.doesNotMatch(node('state').textContent,/已到达/);
  accept({name:'B',goal_id:8,message:'已提交'});
  await pending;
  Object.assign(replies.status,{name:'B',goal_id:8,mode:'正在同步',length:3});
  await poll();
  assert.match(node('detail').textContent,/#8/);
  assert.doesNotMatch(node('feedback').textContent,/核对站位/);
});

test('Lost pose and reconnection do not retain an old completion or connection alert', async () => {
  const {node,replies,poll}=dispatch();
  const arrived={...replies.status,name:'A',has_goal:true,goal_id:1,mode:'已到达',length:0,path:[[1,2]]};
  replies.status=arrived;
  await poll();
  assert.match(node('feedback').textContent,/核对站位/);
  const stale={...arrived,ready:false,pose:null,mode:'暂不可下发'};
  replies.status=stale;
  await poll();
  assert.doesNotMatch(node('feedback').textContent,/核对站位/);
  assert.equal(node('distance').textContent,'—');
  replies.status=new Error('offline');
  await poll();
  assert.match(node('feedback').textContent,/现场接管/);
  replies.status=stale;
  await poll();
  assert.doesNotMatch(node('feedback').textContent,/现场接管|核对站位/);
});

test('A changed map stays read-only and preserves the successful stop receipt until reload', async () => {
  const {node,requests,replies,poll,go,stop}=dispatch();
  await poll();
  const previous=replies.status;
  replies.status={...previous,frame:'other'};
  await poll();
  replies.status=previous;
  await poll();
  await go();
  assert.deepEqual(requests.at(-1),['status',null]);
  assert.match(node('stopNote').textContent,/地图已改变/);
  assert.equal(node('go').disabled,true);
  await stop();
  for(const frame of ['other','office']){
    replies.status={...previous,frame};
    await poll();
    await go();
    assert.deepEqual(requests.at(-1),['status',null]);
    assert.match(node('stopNote').textContent,/运动许可已关闭/);
    assert.match(node('feedback').textContent,/刷新/);
    assert.equal(node('go').disabled,true);
  }
});

test('Unknown text stays local but a configured alias may dispatch', async () => {
  const {node,requests,run,poll}=dispatch();
  await poll();
  run("map.aliases={lobby:'A'}");
  const input=node('name'),submit=()=>node('form').onsubmit({preventDefault(){}});
  input.setCustomValidity=s=>{input.error=s};
  input.reportValidity=()=>{};
  input.value='loby';
  submit();
  assert.match(input.error,/未找到/);
  await poll();
  assert.deepEqual(requests.map(([url])=>url),['status','status']);
  assert.deepEqual(requests.at(-1)[1],{page:'original'});
  input.value='lobby';
  input.oninput();
  submit();
  assert.equal(input.error,'');
  assert.equal(requests.at(-1)[0],'goto');
  assert.equal(requests.at(-1)[1].name,'lobby');
});

test('A pending goal is not renewed and its old status cannot re-enable a second click', async () => {
  const {node,requests,replies,poll,go}=dispatch();
  const fresh=replies.status;
  await poll();
  let submit,read;
  replies.goto=new Promise(resolve=>{submit=resolve});
  replies.status=new Promise(resolve=>{read=resolve});
  const pending=go(),beforeAck=poll();
  assert.deepEqual(requests.at(-1),['status',null]);
  submit({name:'A',message:'已提交'});
  await pending;
  read(fresh);
  await beforeAck;
  assert.equal(node('go').disabled,true);
  replies.status={...fresh,revision:'second'};
  await poll();
  assert.deepEqual(requests.at(-1),['status',{page:'original'}]);
  assert.equal(node('go').disabled,false);
});

test('A failed stop before map load keeps destinations locked when live status arrives', async () => {
  const {node,run,requests,replies,poll,stop}=dispatch();
  run('map=undefined');
  replies.stop=new TypeError('disconnected');
  await stop();
  assert.deepEqual(requests,[['stop',{live:true}]]);
  run("map={live:true,frame:'office',places:[]}");
  await poll();
  assert.deepEqual(requests.at(-1),['status',null]);
  assert.equal(node('go').disabled,true);
  assert.equal(node('stop').disabled,false);
  assert.match(node('stopNote').textContent,/遥控器/);
});

test('A failed stop stays read-only through recovery and retries until both replies arrive', async () => {
  const {node,requests,replies,poll,go,stop}=dispatch();
  const good=replies.stop, status=replies.status;
  await poll();
  await go();
  for(const failure of [new Error('未收到停控回执'),new TypeError('lost response'),
    {...good,control:false},{...good,mapping:false},{ok:true}]){
    replies.stop=failure;
    await stop();
    const alert=node('stopNote').textContent, detail=node('feedback').textContent;
    assert.match(alert,/停止未确认/);
    for(const state of [new Error('offline'),status]){
      replies.status=state;
      await poll();
      await go();
      assert.deepEqual(requests.at(-1),['status',null]);
      assert.equal(node('go').disabled,true);
      assert.equal(node('stop').disabled,false);
      assert.equal(node('stopNote').textContent,alert);
      assert.equal(node('feedback').textContent,detail);
    }
  }
  assert.equal(requests.filter(([url])=>url==='goto').length,1);
  replies.stop=good;
  await stop();
  assert.equal(node('go').disabled,true);
  replies.status={...status,ready:false};
  await poll();
  assert.equal(node('go').disabled,true);
  assert.match(node('stopNote').textContent,/运动许可已关闭/);
  replies.status=status;
  await poll();
  assert.equal(node('go').disabled,false);
});

test('A delayed goal response and an older poll cannot erase a stop alert', async () => {
  const {node,requests,replies,poll,go,stop}=dispatch();
  await poll();
  let answer,report,complete;
  const good=replies.status;
  replies.goto=new Promise(resolve=>{answer=resolve});
  const goal=go();
  replies.status=new Promise(resolve=>{report=resolve});
  const previous=poll();
  replies.stop=new Promise(resolve=>{complete=resolve});
  const pending=stop();
  await stop();
  replies.status=good;
  await poll();
  assert.deepEqual(requests.at(-1),['status',null]);
  complete({ok:false,control:false,mapping:false});
  await pending;
  answer({name:'A',message:'late receipt'});
  report(good);
  await Promise.all([goal,previous]);
  assert.equal(requests.filter(([url])=>url==='stop').length,1);
  assert.equal(node('go').disabled,true);
  assert.match(node('stopNote').textContent,/停止未确认/);
  assert.doesNotMatch(node('feedback').textContent,/late/);
});

for(const failure of ['rejected','lost response','status lost during submit']){
  test('Do not renew after a failed goal submission: '+failure,async ()=>{
    const {node,requests,replies,poll,go,stop}=dispatch();
    const good=replies.status;
    await poll();
    if(failure==='status lost during submit'){
      let finish;
      replies.goto=new Promise(resolve=>{finish=resolve});
      const pending=go();
      replies.status=new TypeError('connection closed');
      await poll();
      finish({message:'late success'});
      await pending;
    }else{
      replies.goto=failure==='rejected'?new Error('拒绝提交'):new TypeError('unknown');
      await go();
    }
    replies.status=good;
    await poll();
    await go();
    assert.deepEqual(requests.at(-1),['status',null]);
    assert.equal(node('go').disabled,true);
    assert.match(node('stopNote').textContent,/停止导航/);
    await stop();
    assert.deepEqual(requests.at(-1),['stop',{live:true}]);
  });
}

test('An exercise never advertises sensor frames, even if a fixture contains counters', () => {
  const {run,node} = viewer();
  run('map.leg_capture=true;map.exercise=true;renderCapture({legs:{state:"recording",low:{count:54,age:0}}})');
  assert.equal(node('legState').textContent, '演练 · 不采集');
  assert.equal(node('lowCount').textContent, '—');
  assert.equal(node('lfCount').textContent, '—');
  assert.equal(node('legSession').textContent, '');
});

test('Show only fresh leg streams, independently of motion permission', () => {
  const {run,node,context} = viewer();
  run('map.leg_capture=true;map.session_id="test-abc";');
  const legs = {state:'recording',events_ok:true,timeline:true,low:{count:12000,age:.03,hz:498.5},
    lf:{count:10,age:0,hz:49},elapsed:61.2,bytes:20_000_000};
  context.r={ready:false,legs,pose:[1.12,0,0],fsm_id:802,scan_age_s:.074,max_speed:.2};
  run('renderCapture(r)');
  assert.equal(node('legState').textContent, '双路记录中');
  assert.equal(node('lowHz').textContent, '498.5 Hz');
  assert.equal(node('lfCount').textContent, '10');
  assert.match(node('legSummary').textContent, /01:01.*20.0 MB/);
  assert.equal(node('legSession').textContent, 'test-abc');
  assert.match(node('frame').textContent,/802.*74 ms/);
  assert.match(node('caps').textContent, /0.20 m\/s/);
  legs.low.age=2;
  run('renderCapture(r)');
  assert.equal(node('legState').textContent, '单路记录中');
  assert.equal(node('lowHz').textContent, '已停更');
  assert.match(node('legNote').textContent, /仅低频/);
  legs.low.age=0;
  legs.lf.count=0;
  legs.events_ok=legs.timeline=false;
  run('renderCapture(r)');
  assert.equal(node('lfHz').textContent,'未收到');
  assert.match(node('legNote').textContent, /仅高频.*时间线未运行.*事件写入失败/);
});

test('Clear recording indicators on stale, failed or disconnected sessions', async () => {
  const {run,node,status} = viewer();
  run('map.leg_capture=true;renderCapture({legs:{state:"stale",low:{count:1,age:0}}})');
  assert.equal(node('legState').textContent, '数据停更');
  assert.equal(node('lowHz').textContent, '已停更');
  run('renderCapture({legs:{state:"error",message:"disk error"}})');
  assert.equal(node('legState').textContent,'采集异常');
  assert.equal(node('legNote').textContent,'disk error');
  await status('offline');
  assert.equal(node('legState').textContent,'连接中断');
  assert.equal(node('frame').textContent,'无实时反馈');
  assert.equal(node('lowCount').textContent,'—');
  assert.equal(node('caps').hidden,true);
});
