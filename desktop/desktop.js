(() => {
  const $=id=>document.getElementById(id), bridge=window.chrome.webview;
  let info, current, waiting=null, switching=null, sent=false;
  // Use GGUF metadata, including renamed and linked files. Never infer from quant names.
  // Base model cards: Qwen/Qwen4-35B-A3B, Qwen/Qwen3.8-Flash-Next,
  // meta-models/Muse-Glimmer-1.5-30B and mistralai/NemoChonk-Nano-95B-A7B-Preview.
  function samplingPreset(model,thinking){
    const neutral={min_p:0,repetition_penalty:1,presence_penalty:0,frequency_penalty:0};
    if(model?.arch==='qwen4exp' && [40,48].includes(model.blockCount)){
      const direct=thinking==='off', family=model.blockCount===48?'Flash Next':'Qwen4';
      return {label:family+(direct?' · Direct':' · Thinking'),temp:direct?0.7:1,topP:direct?0.80:0.95,topK:20,
        desktopSampling:{...neutral,presence_penalty:direct?1.5:0}};
    }
    if(model?.arch==='muse-glimmer'){
      return {label:'Muse Glimmer',temp:1,topP:0.95,topK:64,desktopSampling:neutral};
    }
    if(model?.arch==='nemochonk'){
      // No top-k cutoff in Mistral's recipe. Nemo's sampler treats zero as disabled.
      return {label:'NemoChonk Nano',temp:1,topP:1,topK:0,desktopSampling:{...neutral,min_p:0.005}};
    }
    return null;
  }
  // Session-only edits never leak into saved Studio settings or another local engine.
  let samplingModel=null, samplingState=null;
  function modelSampling(thinking){
    const preset=samplingPreset(samplingModel,thinking);
    if(!preset)return null;
    if(samplingState?.label!==preset.label)samplingState=preset;
    return samplingState;
  }
  function setSamplingModel(model){
    samplingModel=model;
    samplingState=null;
    window.wizzaUI.syncSampling();
  }
  const post=(action,extras={})=>bridge.postMessage({action,...extras});
  function request(action){
    if(!current || sent)return;
    sent=true;
    localStorage.setItem('desktopChoice',JSON.stringify({key:current.key}));
    const contextCap=action==='start'?window.wizzaUI.contextCap?.(current):undefined;
    post(action,{index:info.models.indexOf(current),key:current.key,contextCap});
    draw();
  }
  function start(){
    if(!current) return $('library').showPopover();
    if(!window.wizzaUI.local()) window.wizzaUI.localBase();
    request('start');
  }
  const preparing=new Set();
  window.desktopFiles=async files=>{
    if(!files.some(f=>/^image\//i.test(f.type)||/\.(png|jpe?g|webp|gif|bmp|pdf|docx|pptx|xlsx)$/i.test(f.name)))return true;
    if(info?.status==='online')return true;
    if(!current||!['offline','loading'].includes(info.status)){
      window.wizzaUI.toast('Start a local model before attaching this file.');return false;
    }
    const session=window.wizzaUI.session();
    const done=new Promise(resolve=>preparing.add(resolve));
    if(info.status==='offline'&&!sent)start();
    const ok=await done;
    if(!ok || session!==window.wizzaUI.session() || !window.wizzaUI.local()){
      window.wizzaUI.toast('Please attach the file again when ready.');return false;
    }
    return true;
  };
  window.desktopGate=(override,send)=>{
    if(!info || sent || info.status!=='offline'){
      if(info?.status==='online'&&!sent)return true;
      window.wizzaUI.toast('Wait for the engine to be ready.');
      return false;
    }
    if(!$('chatInput').value.trim() && !override && !$('fileTray').childElementCount)return false;
    if(!current){$('library').showPopover();return false;}
    const originalFiles=Array.from($('fileTray').children);
    const session=window.wizzaUI.session(), input=$('chatInput').value;
    waiting=()=>{if(window.wizzaUI.local() && window.wizzaUI.session()===session && input===$('chatInput').value && originalFiles.length===$('fileTray').childElementCount && originalFiles.every(n=>n.parentNode===$('fileTray')))
      send(override);else window.wizzaUI.toast('Engine ready. Check your message and send again.');};
    start();return false;
  };
  const title=m=>m.label.replace('Qwen4-35B-A3B','Qwen4 35B A3B').replace('·  Q3_K_XL','·  '+(m.file.includes('UD-Q3_K_XL')?'UD-Q3_K_XL':'Q3_K_XL'))+(m.key.endsWith('iq4-xs-atomic')?' · Atomic':m.file.includes('trunk40')?' · Strata':'');
  function change(m) {
    if(!info||sent||!['online','offline'].includes(info.status))return;
    if(info.status==='online'){
      if(!info.owned)return;
      if(window.wizzaUI.streaming())return window.wizzaUI.toast('Stop generation before changing models.');
      if(!confirm('Stop the running engine and start '+title(m)+'?'))return;
      switching={key:m.key};sent=true;post('stop');
    }else{
      current=m;window.wizzaUI.localBase();request('select');
    }
    $('library').hidePopover();
  }
  function draw(){
    if(!info)return;
    const live=info.status==='online', external=live&&!info.owned;
    const busy=sent||!['online','offline'].includes(info.status);
    $('localName').textContent=current?title(current):info.live||'Choose a model';
    $('localName').title=current?.file||info.live||'Select a GGUF';
    $('deskPower').setAttribute('aria-busy',String(sent||info.status==='loading'||info.status==='stopping'));
    $('deskPower').disabled=busy||external||(!current&&!live);
    $('deskPower').dataset.state=external?'external':live?'on':'off';
    $('powerText').textContent=sent?'Please wait…':external?'Connected':live?'Stop engine':
      ({loading:'Starting…',stopping:'Stopping…',busy:'Port busy'})[info.status]||'Start engine';
    $('deskPower').title=external?'Managed by another Wizza session':live?'Unload the model and release GPU memory':'Start on 127.0.0.1:8090';
    $('localInfo').textContent=external?'This engine is managed outside Wizza Desktop.':info.status==='loading'?
       (waiting?'Loading the model. Your message will send when ready.':'Loading the model and tuning for your hardware…'):
       info.status==='stopping'?'Releasing model memory…':info.error||'';
    $('desktopNotice').hidden=!$('localInfo').textContent;
    $('cancelQueue').hidden=!waiting;
    $('rescan').disabled=busy||live;
    $('listLocal').replaceChildren();
    for(const m of info.models){
      const b=document.createElement('button');
      b.disabled=external||busy;
      b.className='entry'; b.setAttribute('aria-pressed',String(current===m));
      const name=document.createElement('b'), size=document.createElement('small'), sub=document.createElement('span');
      name.textContent=title(m);size.textContent=m.size.toFixed(1)+' GiB';
      sub.textContent=m.file; b.title=m.file;
      b.append(name,size,sub);
      b.onclick=()=>{if(current===m){$('library').hidePopover();if(!window.wizzaUI.local())window.wizzaUI.localBase();}else change(m);};
      $('listLocal').append(b);
    }
    if(!info.models.length)$('listLocal').textContent='Add a GGUF to the models folder, then refresh.';
    document.body.classList.toggle('engineLive',live);
    window.wizzaUI.updateQuickSettings?.(current,info.status,external);
    document.dispatchEvent(new CustomEvent('wizza:about',{detail:{
      hardware:info.hardware, model:current, title:current && title(current), status:info.status, live:info.live
    }}));
  }
  document.addEventListener('DOMContentLoaded',()=>{
    $('selectModel').insertAdjacentHTML('beforebegin',
      '<button id="localLibrary" popovertarget="library" title="Local models"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5m-9 5v10M7.5 4.5l9 5"/></svg><span id="localName">Finding models…</span><svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6"><path d="m3 6 5 5 5-5"/></svg></button>'+
      '<div id="library" popover><div class="dpRow"><strong>Local models</strong><button id="rescan">Refresh</button></div><div id="listLocal"></div></div>');
    $('options').insertAdjacentHTML('beforebegin','<button disabled id="deskPower"><svg viewBox="0 0 20 20" height="15" width="15" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M10 2v7M5.4 5.2a7 7 0 1 0 9.2 0"/></svg><span id="powerText">Checking…</span></button>');
    document.querySelector('.composer').insertAdjacentHTML('beforebegin','<div hidden id="desktopNotice" role="status"><span id="localInfo"></span><button id="cancelQueue" hidden>Cancel send</button></div>');
    $('cancelQueue').onclick=()=>{waiting=null;draw();};
    $('library').ontoggle=()=>{
      const rect=$('localLibrary').getBoundingClientRect();
      $('library').style.left=Math.max(10,Math.min(innerWidth-485,rect.left))+'px';
      $('library').style.top=rect.bottom+7+'px';
    };
    $('rescan').onclick=()=>post('scan');
    $('deskPower').onclick=()=>{
      if(info.status==='offline')start();
      else if(info.owned){
        if(window.wizzaUI.streaming())return window.wizzaUI.toast('Stop generation first.');
        if(!confirm('Stop the engine and unload the model? Active API requests will end.'))return;
        waiting=null; sent=true;post('stop');draw();
      }
    };
    window.wizzaUI.modelSampling=modelSampling;
    window.wizzaUI.resetModelSampling=()=>setSamplingModel(samplingModel);
    bridge.addEventListener('message',async({data})=>{
      const prev=info?.status;
      info=data; sent=false; current=info.models[info.index];
      if(!prev && info.status==='offline'){
        let saved;
        try {saved=JSON.parse(localStorage.getItem('desktopChoice'));}catch{}
        const model=info.models.find(m=>m.key===saved?.key);
        if(model && model!==current){
          current=model;request('select');return;
        }
      }
      // Install the active preset before releasing attachment and queued-send gates.
      // Repeated health updates must not overwrite manual edits.
      const active=info.status==='online'||info.status==='loading';
      if(active && (!samplingModel || current?.key!==samplingModel.key || current?.file!==samplingModel.file)){
        setSamplingModel(current||null);
      }else if(!active && samplingModel){
        setSamplingModel(null);
      }
      if(info.status!=='loading'){
        for(const done of preparing)done(info.status==='online');
        preparing.clear();
      }
      if(info.error || info.status==='busy'){waiting=null;switching=null;}
      if(switching && info.status==='offline'){
        current=info.models.find(m=>m.key===switching.key);switching=null;start();
      }
      draw();
      if(info.status==='online' && prev!=='online'){
        await window.wizzaUI.poll();
        if(info.status==='online'&&waiting){
          const send=waiting;waiting=null;draw();send();
        }
      }
    });
    post('init');
  });
})();