'use strict';
const path=require('node:path'),fs=require('node:fs/promises');
const {randomUUID}=require('node:crypto');
const {policy}=require('./approvals.cjs');

function config(name, value) {
  if(!/^[\w.-]{1,48}$/.test(name) || !value || typeof value!=='object')throw Error('Use a short server name with letters, numbers, dots, hyphens or underscores.');
  const map=obj=>{
    if(!obj)return {};
    if(typeof obj!=='object'||Array.isArray(obj)||Object.entries(obj).some(([k,v])=>!/^[\w.-]+$/.test(k)||typeof v!=='string'||/[\r\n\0]/.test(v)))throw Error('Expected a map of string values.');
    return obj;
  };
  if(value.url) {
    const url=new URL(value.url);
    if(url.username||url.password||url.hash||!(url.protocol==='https:'||url.protocol==='http:'&&['127.0.0.1','localhost','[::1]'].includes(url.hostname)))throw Error('Use HTTPS or local HTTP without embedded credentials.');
    return {name,url:url.href,headers:map(value.headers)};
  }
  const {command,args=[]}=value;
  if(typeof command!=='string'||!command.trim()||/[\r\n\0]/.test(command)||!Array.isArray(args)||args.some(a=>typeof a!=='string'||a.includes('\0')))throw Error('Enter a command and a JSON array of arguments.');
  return {name,command:command.trim(),args,env:map(value.env)};
}
function registry() {
  const sessions=new Map();
  async function disconnect(name) {
    const state=sessions.get(name);
    sessions.delete(name);
    if(!state)return;
    if(state.transport.terminateSession)await state.transport.terminateSession().catch(()=>{});
    await state.client.close().catch(()=>{});
  }
  async function connect(c) {
    const {Client,StdioClientTransport,StreamableHTTPClientTransport}=require('./mcp-sdk.cjs');
    await disconnect(c.name);
    const transport=c.url?new StreamableHTTPClientTransport(new URL(c.url),{requestInit:{headers:c.headers,redirect:'error'}}):
      new StdioClientTransport({command:c.command,args:c.args,env:c.env,stderr:'ignore'});
    const client=new Client({name:'wizza-desktop',version:require('./package.json').version},{capabilities:{}});
    const state={client,transport,tools:new Map()};
    sessions.set(c.name,state);
    client.onclose=()=>{if(sessions.get(c.name)===state)sessions.delete(c.name);};
    try {
      const signal=AbortSignal.timeout(20000);
      await client.connect(transport,{timeout:20000,signal});
      let cursor;
      for(let page=0;page<8;page++){
        const result=await client.listTools(cursor?{cursor}:{},{timeout:20000,signal});
        for(const t of result.tools) {
          const slug=(c.name+'_'+t.name).replace(/[^a-z0-9_-]/gi,'_').slice(0,47);
          const suffix=require('node:crypto').createHash('sha256').update(c.name+'\0'+t.name).digest('hex').slice(0,8);
          const id='mcp_'+slug+'_'+suffix;
          const schema=t.inputSchema||{type:'object',properties:{}};
          if(JSON.stringify(schema).length>64000)continue;
          state.tools.set(id,{name:t.name,spec:{type:'function',function:{name:id,description:(t.description||t.name).slice(0,900),parameters:schema}}});
          if(state.tools.size>=100)break;
        }
        cursor=result.nextCursor;
        if(!cursor||state.tools.size>=100)break;
      }
    } catch(error) {await disconnect(c.name);throw error;}
  }
  function resolve(id) {
    for(const [server,s] of sessions)if(s.tools.has(id))return {server,client:s.client,...s.tools.get(id)};
    throw Error('MCP server disconnected. Reconnect in Tools.');
  }
  async function call(id,args,signal) {
    const {client,name}=resolve(id);
    const result=await client.callTool({name,arguments:args},undefined,{signal,timeout:60000});
    const value=result.structuredContent??result.content?.map(c=>c.type==='text'?c.text:'['+c.type+']').join('\n')??'';
    const text=typeof value==='string'?value:JSON.stringify(value);
    if(result.isError)throw Error(text.slice(0,900)||'MCP tool failed.');
    return {text:text.slice(0,20000),truncated:text.length>20000};
  }
  return {connect,disconnect,resolve,call,sessions,close:()=>Promise.all([...sessions.keys()].map(disconnect))};
}
function register({app,win,ipcMain,trusted,safeStorage,dialog}) {
  const file=path.join(app.getPath('userData'),'mcp-config.bin');
  const clients=registry(), running=new Map();
  let servers=[],busy=false,loadError='';
  const ready=fs.readFile(file).then(async bytes=>{
    servers=JSON.parse((await safeStorage.decryptStringAsync(bytes)).result).map(s=>config(s.name,s));
  }).catch(e=>{if(e.code!=='ENOENT')loadError='Cannot read the encrypted MCP settings.';});
  async function save(next) {
    if(loadError)throw Error(loadError);
    const temp=file+'.'+randomUUID();
    await fs.writeFile(temp,await safeStorage.encryptStringAsync(JSON.stringify(next)));
    await fs.rename(temp,file);
    servers=next;
  }
  function snapshot(){
    return servers.map(s=>{
      const session=clients.sessions.get(s.name);
      return {name:s.name,kind:s.url?'HTTP':'stdio',target:s.url?new URL(s.url).origin:s.command,
        connected:!!session,tools:session?[...session.tools.values()].map(({name,spec})=>({name,spec})):[]};
    });
  }
  ipcMain.handle('mcp',async(e,action,data={})=>{
    if(!trusted(e))return;
    await ready;
    if(action==='abort'){running.get(data.key)?.abort();return;}
    if(action==='list')return {servers:snapshot(),error:loadError};
    if(action==='edit'){
      const item=servers.find(s=>s.name===data.name);
      if(!item)return {error:'Server not found.'};
      const {name,env,headers,...fields}=item;
      return {fields,hasSecrets:!!Object.keys(env||headers||{}).length};
    }
    if(busy)return {error:'Another MCP operation is running.'};
    busy=true;
    try {
      if(action==='save'){
        const pairs=Object.entries(data.mcpServers||{});
        if(!pairs.length||pairs.length>24)throw Error('Provide 1–24 server definitions in mcpServers.');
        const updates=pairs.map(([name,v])=>{
          const old=servers.find(s=>s.name===name);
          if(old && data.preserve===name){
            if(old.url && v.url && new URL(old.url).origin===new URL(v.url).origin)v.headers=old.headers;
            else if(old.command && old.command===v.command && !v.url)v.env=old.env;
            else throw Error('Re-enter credentials when changing the server target.');
          }
          return config(name,v);
        });
        for(const s of updates)await clients.disconnect(s.name);
        await save([...servers.filter(s=>!updates.some(c=>c.name===s.name)),...updates]);
      }else if(action==='call'){
        const {server,name}=clients.resolve(data.id);
        const ctrl=new AbortController();
        running.set(data.key,ctrl);
        try{
          const automatic=policy(await dialog.mode?.(),'mcp_call');
          if(!automatic){
            const detail=JSON.stringify(data.args,null,2);
            if(detail.length>10000)throw Error('Arguments too long to review. Split this request.');
            const answer=await dialog.showMessageBox(win,{type:'question',buttons:['Decline','Allow once'],defaultId:0,cancelId:0,
              title:'MCP tool',message:'Allow '+name+'?',context:server,detail,signal:ctrl.signal,
              warning:'Only approve if you trust this server with the arguments above.'});
            if(answer.response!==1)throw Error('User declined the MCP call. Do not repeat.');
          }
          ctrl.signal.throwIfAborted();
          return {result:await clients.call(data.id,data.args,ctrl.signal),automatic};
        }finally{running.delete(data.key);}
      }else {
        const item=servers.find(s=>s.name===data.name);
        if(!item)throw Error('Choose an MCP server.');
        if(action==='connect'){
          // Connecting still requires an explicit click on a saved server.
          let connect=policy(await dialog.mode?.(),'mcp_connect');
          if(!connect){
            const detail=item.url?new URL(item.url).origin:[item.command,...item.args].map(a=>JSON.stringify(a)).join(' ');
            const answer=await dialog.showMessageBox(win,{type:'question',title:'Connect MCP server',buttons:['Cancel','Connect'],defaultId:0,cancelId:0,
              message:'Connect to '+item.name+'?',context:item.url?'Streamable HTTP':'Local program · stdio',detail,
              warning:item.url?'The server receives requests you approve.':'This program runs with your Windows account permissions.'});
            connect=answer.response===1;
          }
          if(connect)await clients.connect(item);
        }else if(action==='disconnect'||action==='remove'){
          await clients.disconnect(item.name);
          if(action==='remove')await save(servers.filter(s=>s!==item));
        }else throw Error('Unknown MCP request.');
      }
      return {servers:snapshot()};
    } catch(err) {
      return {error:String(err.message||err).slice(0,600),servers:snapshot()};
    } finally {busy=false;}
  });
  return ()=>{for(const ctrl of running.values())ctrl.abort();void clients.close();};
}
module.exports={register,config,registry};
