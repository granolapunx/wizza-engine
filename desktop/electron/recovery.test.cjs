'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const vm=require('node:vm'),fs=require('node:fs/promises'),path=require('node:path'),os=require('node:os');
const {operate}=require('./project.cjs');
const source=require('node:fs').readFileSync(path.join(__dirname,'harness.js'),'utf8');
function fixture(disabled=[]){
  const invoked=[],msg={},payload={messages:[{role:'user',content:'Check files'}],qwen4_native:true};
  const window={WizzaTools:{select:tools=>tools.filter(t=>!disabled.includes(t.function.name)),label:id=>id},
    wizzaHost:{project:async(name,id,args)=>{
      invoked.push([name,args]);
      if(name==='list_files')return {items:['story.html']};
      if(name==='create_file')return {saved:args.path};
      if(name==='publish_artifact')return {file:{name:args.path,content:'<main>Ready</main>',project:true}};
      if(name==='check_diagnostics')return {checks:[{file:args.paths[0],ok:true,scripts:1}]};
      return {};
    }}};
  vm.runInNewContext(source,{window,performance,crypto:require('node:crypto')});
  const agent=window.WizzaHarness.start({messages:[msg],project:{id:'qa'}},msg,true,true,()=>{},()=>32768,new AbortController().signal,()=>false);
  agent.prepare(payload);
  const next=(think='',answer='',reason='stop')=>agent.advance(payload,null,reason,{think,answer});
  return {agent,invoked,next,msg,payload};
}
const xml='<tool_call>\n<function=list_files>\n<parameter=path>\n.\n</parameter>\n<parameter=recursive>\nfalse\n</parameter>\n</function>\n</tool_call>';
test('Qwen standalone XML reasoning becomes one typed, enabled read',async()=>{
  const {agent,invoked,next,msg,payload}=fixture();
  assert.equal(agent.visible({think:'Checking\n'+xml.slice(0,40),answer:''}).think,'Checking');
  assert.equal(await next(xml),true);
  assert.equal(invoked[0][1].recursive,false);
  assert.equal(invoked[0][1].path,'.');
  assert.equal(payload.messages.at(-1).name,'list_files');
  assert.equal(JSON.stringify(msg.run.events).includes('<tool_call>'),false);
  assert.equal(await next('','Finished'),false);
});
test('Native calls take precedence and valid JSON text works without double execution',async()=>{
  const {agent,invoked,next}=fixture();
  const fn={name:'list_files',arguments:{path:'.',recursive:false}};
  agent.collect([{index:0,function:fn}]);
  await next(xml,'','tool_calls');
  assert.equal(invoked.length,1);
  const block='<tool_call>'+JSON.stringify(fn)+'</tool_call>';
  await next('',block+block);
  assert.equal(invoked.length,3);
});
test('Never run quoted examples, malformed, disabled, extra, mixed or side-effecting text calls',async()=>{
  const call=(name,args)=>'<tool_call>'+JSON.stringify({name,arguments:args})+'</tool_call>';
  const cmd=call('run_command',{command:'Write-Output 1'});
  for(const text of ['example '+xml,xml.slice(0,-2),xml.replace('false','n/a'),xml.replace('false','"false"'),
    xml+cmd,cmd,call('create_file',{path:'x',content:'y'}),call('mcp_example',{}),call('list_files',{path:'.',recursive:true,extra:1})]){
    const {invoked,next}=fixture();
    await next(text);
    assert.equal(invoked.length,0);
  }
  const disabled=fixture(['list_files']);
  await disabled.next(xml);
  assert.equal(disabled.invoked.length,0);
  const truncated=fixture();
  await truncated.next(xml,'','length');
  assert.equal(truncated.invoked.length,0);
});
test('Missing answer with confirmed results uses a bounded text-only round, never more calls',async()=>{
  const {agent,invoked,next,payload,msg}=fixture();
  agent.collect([{function:{name:'create_file',arguments:{path:'story.html',content:'<main>Ready</main>'}}}]);
  await next();
  assert.equal(msg.run.files[0].name,'story.html');
  await next();
  await next();
  assert.equal(payload.tools,undefined);
  assert.equal(payload.qwen4_native,undefined);
  assert.equal(payload.reasoning_effort,'none');
  assert.match(payload.messages.at(-1).content,/story\.html/);
  agent.collect([{function:{name:'run_command',arguments:{command:'Write-Output 1'}}}]);
  assert.equal(await next(xml),false);
  assert.match(agent.summary(),/story.html/);
  assert.equal(invoked.some(([name])=>name==='run_command'),false);
});
test('Final delivered answer wins over fallback and does not repeat tools',async()=>{
  const {agent,invoked,next}=fixture();
  await next(xml);
  await next();await next();
  assert.equal(await next('','One file.'),false);
  assert.equal(agent.summary(),undefined);
  assert.equal(invoked.length,1);
});
test('HTML checks parse SVG, classic and module JS without running scripts or following URLs',async t=>{
  const root=await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(),'wizza-html-')));
  t.after(()=>fs.rm(root,{recursive:true,force:true}));
  const files={
    'good.html':'<!doctype html><svg><circle r="1"/></svg><script>throw Error("do not run")</script><script type="module">import "./missing.js";await 1</script><script type="application/json">{"ok":1}</script><script src="missing.js"></script>',
    'bad.htm':'<html>\n<script>\nconst = 1;\n</script></html>',
    'open.html':'<main>oops',
    'unclosed.html':'<script>ok()',
    'bad.js':'const = 1',
    'ok.json':'{}'
  };
  for(const [name,data] of Object.entries(files))await fs.writeFile(path.join(root,name),data);
  const {checks}=await operate(root,'check_diagnostics',{paths:Object.keys(files)});
  assert.deepEqual(checks.map(c=>c.ok),[true,false,false,false,false,true]);
  assert.equal(checks[0].scripts,2);
  assert.equal(checks[0].externalScriptsSkipped,1);
  assert.match(checks[1].error,/Line 3/);
  assert.match(checks[2].error,/Missing <\/main>/);
  await assert.rejects(operate(root,'check_diagnostics',{paths:['../x.html']}));
});
test('Qwen plan and existing preview can be recovered, never arbitrary file publishing',async()=>{
  const {agent,next,msg,invoked}=fixture();
  const call=(name,args)=>'<tool_call>'+JSON.stringify({name,arguments:args})+'</tool_call>';
  await next(call('publish_artifact',{path:'other.html'}));
  assert.equal(invoked.length,0);
  agent.collect([{function:{name:'create_file',arguments:{path:'story.html',content:'<main>Ready</main>'}}}]);
  await next();
  await next(call('publish_artifact',{path:'story.html'})+call('update_plan',{steps:[{title:'Publish',status:'completed'}]}));
  assert.equal(msg.run.files.length,1);
  assert.equal(msg.run.steps[0].status,'completed');
  assert.equal(msg.run.events.filter(e=>e.tool==='publish_artifact').length,1);
});
test('New confirmed progress earns a continuation when the plan still has work',async()=>{
  const {agent,next,payload,invoked}=fixture();
  agent.collect([{function:{name:'update_plan',arguments:{steps:[{title:'Publish',status:'pending'}]}}}]);
  await next();
  await next();
  agent.collect([{function:{name:'create_file',arguments:{path:'story.html',content:'<main>Ready</main>'}}}]);
  await next();
  await next();
  assert.ok(payload.tools.length);
  assert.match(payload.messages.at(-1).content,/publish_artifact/);
  await next();
  assert.ok(payload.tools.length);
  assert.match(payload.messages.at(-1).content,/Resume the original/);
  await next();
  assert.equal(payload.tools,undefined);
  assert.equal(invoked.filter(([n])=>n==='create_file').length,1);
});

test('Live Qwen drafts are inert, typed and separate from completed tool arguments',async()=>{
  const {agent,invoked,next,payload}=fixture();
  agent.previewDelta('<tool_call>\n<function=create_file>\n<parameter=path>\npage.html\n</parameter>\n<parameter=content>\n<main>เ');
  assert.equal(agent.writing().content,'<main>เ');
  agent.previewDelta('ริ่ม</main>\n</parameter>\n</function>\n</tool_call>');
  assert.equal(agent.writing().name,'page.html');
  assert.equal(agent.writing().content.trim(),'<main>เริ่ม</main>');
  assert.equal(invoked.length,0);
  agent.collect([{function:{name:'create_file',arguments:{path:'page.html',content:'final'}}}]);
  await next();
  assert.equal(invoked.filter(([name])=>name==='create_file').length,1);
  assert.equal(invoked[0][1].content,'final');
  assert.equal(agent.writing(),undefined);
  assert.equal(JSON.stringify(payload).includes('เริ่ม'),false);
});
test('Partial JSON, edits and tool restrictions',()=>{
  const {agent}=fixture();
  agent.collect([{index:0,function:{name:'apply_patch',arguments:'{"path":"index.js","edits":[{"before":"x","after":"one\\n\\"a'} }]);
  assert.equal(agent.writing().content,'one\n"a');
  const {agent:b}=fixture(['create_file']);
  b.previewDelta('<tool_call>{"name":"create_file","arguments":{"path":"a.html","content":"test');
  assert.equal(b.writing(),undefined);
  const {agent:c}=fixture();
  c.previewDelta('<tool_call><function=run_command><parameter=content>hidden');
  assert.equal(c.writing(),undefined);
});
test('Final decode rate is weighted by decode time including tool rounds',async()=>{
  const {agent,payload}=fixture();
  agent.collect([{function:{name:'list_files',arguments:{path:'.',recursive:false}}}]);
  await agent.advance(payload,{completion_tokens:220,wizza_decode:{tokens:220,ms:2000}},'tool_calls',{answer:''});
  await agent.advance(payload,{completion_tokens:5,wizza_decode:{tokens:5,ms:250}},'stop',{answer:'Done.'});
  assert.equal(agent.speed(),'100.0');
  assert.equal(agent.totals.decodeTokens,225);
  assert.equal(agent.totals.answerTps,'20.0');
});
