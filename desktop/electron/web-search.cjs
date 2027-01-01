'use strict';
const {policy}=require('./approvals.cjs');
const {isIP}=require('node:net');
const providers=[
  ['DuckDuckGo','https://html.duckduckgo.com/html/'],
  ['Bing','https://www.bing.com/search?format=rss']
];

function queryText(input){
  if(typeof input!=='string'||!input.trim()||input.length>400||/[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]/.test(input))
    throw Error('Enter a single-line search query up to 400 characters.');
  return input.trim();
}

function scope(input){
  const sites=[];
  const query=queryText(input).replace(/(^|\s)site:(\S+)/gi,(all,space,value)=>{
    try{
      const host=new URL(/^https?:\/\//i.test(value)?value:'https://'+value).hostname;
      sites.push(host);
      return space+'site:'+host;
    }catch{return all;}
  });
  return {query,sites};
}

function sourceUrl(raw,sites){
  try{
    let url=new URL(raw.startsWith('//')?'https:'+raw:raw);
    if(url.hostname==='duckduckgo.com'&&url.pathname==='/l/')url=new URL(url.searchParams.get('uddg'));
    if(!/^https?:$/.test(url.protocol)||url.username||url.password||url.port||url.href.length>1400)return;
    const host=url.hostname.replace(/\.$/,'');
    if(!host.includes('.')||isIP(host)||host.startsWith('[')||/\.(localhost|local|internal|lan)$/.test(host))return;
    if(sites.length&&!sites.some(s=>host===s||host.endsWith('.'+s)))return;
    url.hash='';
    return url.href;
  }catch{return;}
}

// Parse inert provider responses. No result page, image or script is fetched.
function* walk(root){
  const stack=[root];
  while(stack.length){
    const node=stack.pop();
    if(['script','style','template'].includes(node.tagName))continue;
    yield node;
    const children=node.childNodes||[];
    for(let i=children.length-1;i>=0;i--)stack.push(children[i]);
  }
}
const attr=(node,key)=>node?.attrs?.find(a=>a.name===key)?.value||'';
const hasClass=(node,key)=>attr(node,'class').split(/\s+/).includes(key);
function plain(node){
  if(!node)return '';
  let text='';
  for(const n of walk(node))if(n.nodeName==='#text')text+=n.value;
  return text.replace(/\s+/g,' ').trim();
}
function parseResults(body,engine,sites=[]){
  const rss=engine==='Bing';
  // In HTML, link is void and title uses RCDATA. Keep RSS fields as normal elements.
  if(rss)body=body.replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g,'$1').replace(/<(\/?)(link|title)\b/gi,'<$1rss-$2');
  const root=require('./html-check.cjs').parse(body);
  const results=[];
  for(const node of walk(root)){
    if(rss?node.tagName!=='item':!hasClass(node,'result')||hasClass(node,'result--ad'))continue;
    const nodes=[...walk(node)];
    const field=(tag,cls)=>nodes.find(n=>rss?n.tagName===tag:hasClass(n,cls));
    const link=field('rss-title','result__a');
    const title=plain(link).slice(0,250);
    const url=sourceUrl(rss?plain(field('rss-link')):attr(link,'href'),sites);
    if(!url||!title||results.some(row=>row.url===url))continue;
    results.push({title,url,description:plain(field('description','result__snippet')).slice(0,650)});
    if(results.length===8)break;
  }
  return results;
}

async function readBody(response){
  const chunks=[];
  let size=0;
  for await(const chunk of response.body){
    size+=chunk.length;
    if(size>1048576)throw Error('response too large');
    chunks.push(chunk);
  }
  return Buffer.concat(chunks).toString('utf8');
}

async function searchWeb(input,signal=new AbortController().signal,request=fetch){
  const {query,sites}=scope(input),failures=[];
  for(const [engine,endpoint] of providers){
    signal.throwIfAborted();
    const target=new URL(endpoint);
    target.searchParams.set('q',query);
    try{
      const res=await request(target,{signal:AbortSignal.any([signal,AbortSignal.timeout(8000)]),
        redirect:'error',credentials:'omit',headers:{'User-Agent':'WizzaDesktop/1.0',Accept:'text/html,application/rss+xml,application/xml'}});
      if(res.status!==200){await res.body?.cancel();throw Error('HTTP '+res.status);}
      const results=parseResults(await readBody(res),engine,sites);
      signal.throwIfAborted();
      if(results.length)return {engine,query,results};
      failures.push(engine+' returned no matching sources');
    }catch(e){
      signal.throwIfAborted();
      failures.push(engine+' '+(e.name==='TimeoutError'?'timed out':e.message));
    }
  }
  throw Error('Web search unavailable. '+failures.join('. ')+'.');
}

function register({ipcMain,win,trusted,dialog},search=searchWeb){
  let active;
  const stop=()=>active?.controller.abort();
  win.on('closed',stop);
  win.webContents.on('render-process-gone',stop);
  win.webContents.on('did-start-navigation',(_e,_url,same,main)=>{if(main&&!same)stop();});
  ipcMain.handle('web-search',async(e,action,data)=>{
    if(!trusted(e)||typeof data?.key!=='string'||!data.key)return {error:'Invalid request.'};
    if(action==='abort'){
      if(active?.key===data.key)stop();
      return;
    }
    if(action!=='search'||active)return {error:'Search unavailable or already running.'};
    const controller=new AbortController(),{signal}=controller;
    active={key:data.key,controller};
    try{
      const {query}=scope(data.query);
      const automatic=policy(await dialog.mode(),'search_web');
      if(!automatic){
        const answer=await dialog.showMessageBox(win,{title:'Web search',message:'Search the public web?',
          context:'DuckDuckGo · Bing fallback',detail:query,buttons:['Decline','Search once'],
          warning:'The query above will be sent to a search provider. Check for private information before sharing.',signal});
        if(answer.response!==1)return {declined:true,error:'Web search declined. Do not retry.'};
      }
      signal.throwIfAborted();
      return await search(query,signal);
    }catch(error){return {error:signal.aborted?'Search cancelled.':error.message};}
    finally{active=null;}
  });
}
module.exports={register,searchWeb,parseResults};
