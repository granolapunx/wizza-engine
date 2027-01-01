'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {EventEmitter}=require('node:events');
const {parseResults,searchWeb,register}=require('./web-search.cjs');
const item=link=>'<item><title>News &amp; docs</title><link>'+link+'</link><description>Read this</description></item>';
const rss='<rss><channel>'+item('https://docs.python.org/3/')+item('https://other.example/')+'</channel></rss>';

test('DuckDuckGo excludes ads, unwraps links and deduplicates titles by URL',()=>{
  const hit='<div class="result"><a href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F%23a" class="result__a">Python &amp; <b>docs</b></a><div class="result__snippet">คู่มือ<script>ignored()</script></div></div>';
  assert.deepEqual(parseResults(hit.replace('class="result"','class="result result--ad"'),'DuckDuckGo'),[]);
  assert.deepEqual(parseResults(hit+hit,'DuckDuckGo'),[{title:'Python & docs',url:'https://docs.python.org/',description:'คู่มือ'}]);
});
test('Bing rejects unsafe links and bounds the number of sources',()=>{
  const invalid=['javascript:void(0)','file:///private','http://127.0.0.1','https://example.com:9000','https://x:y@foo.test/','http://device.local/'];
  assert.deepEqual(parseResults(invalid.map(item).join(''),'Bing'),[]);
  assert.equal(parseResults(Array.from({length:20},(_,i)=>item('https://example.com/'+i)).join(''),'Bing').length,8);
});
test('Unavailable provider falls back and respects site scope',async()=>{
  const calls=[];
  const response=await searchWeb('เอกสาร site:https://python.org/path',undefined,async(url,options)=>{
    calls.push(url.hostname);
    assert.equal(url.searchParams.get('q'),'เอกสาร site:python.org');
    assert.equal(options.redirect,'error');
    return calls.length===1?new Response('',{status:202}):new Response(rss);
  });
  assert.deepEqual(calls,['html.duckduckgo.com','www.bing.com']);
  assert.equal(response.engine,'Bing');
  assert.deepEqual(response.results,[{title:'News & docs',url:'https://docs.python.org/3/',description:'Read this'}]);
});
test('Empty and oversized searches fail explicitly and abort stops fallback',async()=>{
  for(const input of ['',null,'a'.repeat(401),'one\ntwo'])await assert.rejects(searchWeb(input),/single-line/);
  await assert.rejects(searchWeb('python',undefined,async()=>new Response('x'.repeat(1048577))),/response too large/);
  await assert.rejects(searchWeb('python',undefined,async()=>new Response('')),/no matching sources/);
  const controller=new AbortController();
  let calls=0;
  await assert.rejects(searchWeb('python',controller.signal,async()=>{
    calls++;controller.abort();throw Error('interrupted');
  }),{name:'AbortError'});
  assert.equal(calls,1);
});
function setup(mode,allow,search){
  const win=new EventEmitter(),prompts=[];
  win.webContents=new EventEmitter();
  let run;
  register({ipcMain:{handle:(name,fn)=>{assert.equal(name,'web-search');run=fn;}},win,trusted:e=>e===win,
    dialog:{mode:async()=>mode,showMessageBox:async(_w,options)=>{prompts.push(options.detail);return {response:+allow};}}},search);
  const call=(action='search',key='id',sender=win)=>run(sender,action,{key,query:'python'});
  return {call,prompts,win};
}
test('Ask, Smart Auto and Auto show the query before sharing. Only Full Access skips review',async()=>{
  for(const mode of ['ask','smart-auto','auto','full-access']){
    const {call,prompts}=setup(mode,false,async query=>({query}));
    assert.ok((await call('search','id',{})).error);
    const result=await call();
    if(mode==='full-access'){assert.equal(result.query,'python');assert.deepEqual(prompts,[]);}
    else {assert.equal(result.declined,true);assert.deepEqual(prompts,['python']);}
  }
});
test('Cancel only affects the active search and window closure cancels pending network I/O',async()=>{
  const {call,win}=setup('ask',true,async(_query,signal)=>new Promise((resolve,reject)=>signal.addEventListener('abort',()=>reject(signal.reason))));
  for(const action of ['abort','closed']){
    const pending=call();
    await new Promise(resolve=>setImmediate(resolve));
    await call('abort','unrelated');
    assert.match((await call()).error,/already running/);
    if(action==='closed')win.emit('closed');else await call('abort');
    assert.equal((await pending).error,'Search cancelled.');
  }
});
