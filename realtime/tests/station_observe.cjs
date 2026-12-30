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
