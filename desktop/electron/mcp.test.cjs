'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {config,registry}=require('./mcp.cjs');
function reply({id,method,params}) {
  if(id==null)return null;
  const result=method==='initialize'?
    {protocolVersion:params.protocolVersion,capabilities:{tools:{}},serverInfo:{name:'fixture',version:'1'}}:
    method==='tools/list'?{tools:[{name:'echo.value',inputSchema:{type:'object',properties:{value:{type:'string'}}}}]}:
    method==='tools/call'?{content:[{type:'text',text:params.arguments.value}]}:{};
  return {jsonrpc:'2.0',id,result};
}
const stdio='const reply='+reply.toString()+';require("node:readline").createInterface({input:process.stdin}).on("line",line=>{const r=reply(JSON.parse(line)); if(r)console.log(JSON.stringify(r));});';
for(const transport of ['stdio','HTTP'])test('MCP '+transport+' initialize, list, invoke, disconnect',async t=>{
  const clients=registry();
  let spec={command:process.execPath,args:['-e',stdio]};
  if(transport==='HTTP'){
    const server=require('node:http').createServer(async(req,res)=>{
      if(req.method!=='POST'){res.writeHead(405);res.end();return;}
      let body='';
      for await(const chunk of req)body+=chunk;
      const result=reply(JSON.parse(body));
      res.writeHead(result?200:202,{'Content-Type':'application/json'});
      res.end(result?JSON.stringify(result):'');
    });
    await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
    t.after(()=>server.close());
    spec={url:'http://127.0.0.1:'+server.address().port+'/mcp'};
  }
  t.after(()=>clients.close());
  await clients.connect(config('local',spec));
  const [id]=clients.sessions.get('local').tools.keys();
  assert.match(id,/^mcp_local_echo_value_/);
  assert.equal((await clients.call(id,{value:'ทดสอบ'},AbortSignal.timeout(5000))).text,'ทดสอบ');
  await clients.disconnect('local');
  assert.throws(()=>clients.resolve(id),/disconnected/);
});
test('MCP rejects invalid config',()=>{
  assert.throws(()=>config('bad',{url:'http://example.org'}));
  assert.throws(()=>config('bad',{command:'node',args:'bad'}));
});

test('Desktop MCP service requires approval before connecting and for each invocation',async t=>{
  const fs=require('node:fs/promises'),path=require('node:path');
  const root=await fs.mkdtemp(path.join(require('node:os').tmpdir(),'wizza-mcp-'));
  t.after(()=>fs.rm(root,{recursive:true,force:true}));
  let handle,allow=false;
  const close=require('./mcp.cjs').register({app:{getPath:()=>root},win:{},trusted:e=>e.main,
    ipcMain:{handle:(_,fn)=>{handle=fn;}},dialog:{showMessageBox:async()=>({response:Number(allow)})},
    safeStorage:{encryptStringAsync:async text=>Buffer.from(text)}});
  t.after(close);
  const invoke=(action,data)=>handle({main:true},action,data);
  const server={command:process.execPath,args:['-e',stdio],env:{PRIVATE_TEST:'hidden'}};
  assert.equal(await handle({},'list'),undefined);
  const saved=await invoke('save',{mcpServers:{local:server}});
  assert.equal(saved.servers[0].connected,false);
  assert.equal(JSON.stringify(saved).includes('hidden'),false);
  assert.equal((await invoke('connect',{name:'local'})).servers[0].connected,false);
  allow=true;
  const state=await invoke('connect',{name:'local'});
  const id=state.servers[0].tools[0].spec.function.name;
  const request={key:'fixture',id,args:{value:'checked'}};
  allow=false;
  assert.match((await invoke('call',request)).error,/declined/);
  allow=true;
  assert.equal((await invoke('call',request)).result.text,'checked');
  assert.deepEqual((await invoke('remove',{name:'local'})).servers,[]);
});

