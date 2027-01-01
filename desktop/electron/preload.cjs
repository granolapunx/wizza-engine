const {contextBridge,ipcRenderer}=require('electron');
contextBridge.exposeInMainWorld('wizzaHost',{
  addEventListener:(name,fn)=>{
    if(name==='approval-request'||name==='approval-dismiss')ipcRenderer.on(name,(_event,data)=>fn(data));
    if(name==='message') ipcRenderer.on('state',(_event,data)=>fn({data}));
    if(name==='model-progress') ipcRenderer.on('model-progress',(_event,data)=>fn(data));
    if(name==='styles') ipcRenderer.on('styles',()=>fn());
  },
  approvalMode:value=>ipcRenderer.invoke('approval-mode',value),
  decide:(id,allow)=>ipcRenderer.send('approval-decision',id,allow),
  webSearch:(action,data)=>ipcRenderer.invoke('web-search',action,data),
  mcp:(action,data)=>ipcRenderer.invoke('mcp',action,data),
  project:(action,id,args)=>ipcRenderer.invoke('project',action,id,args),
  library:(action,id)=>ipcRenderer.invoke("model-library",action,id),
  postMessage:msg=>ipcRenderer.send('control',msg),
  lan:(action,ip,key)=>ipcRenderer.invoke("lan",action,ip,key),
  theme:key=>ipcRenderer.send('theme',key)
});