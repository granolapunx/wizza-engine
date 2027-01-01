'use strict';
const path=require('node:path'), fs=require('node:fs');
const {install,freeSpace,filename,total}=require('./model-store.cjs');
const catalog=require('./models.json');
const variants=catalog.map(row=>({
  id:row.id,family:row.family,repo:row.repo,edition:row.edition,quant:row.quant,
  bits:row.bits,bytes:total(row),parts:row.files.length,file:filename(row.files[0]),firstBytes:row.files[0].bytes
}));
function modelLibrary({win,root,app,dialog,net,ipcMain,trusted,scan,current}){
  const prefs=path.join(app.getPath('userData'),'model-folder.json');
  const standard=path.join(root,'models');
  let folder=standard, task=null,operation=null,choosing=false;
  try{
    const saved=JSON.parse(fs.readFileSync(prefs,'utf8'));
    if(typeof saved.folder==='string'&&path.isAbsolute(saved.folder))folder=saved.folder;
  }catch{}
  const linked=()=>folder===standard?'':folder;
  const publish=next=>{
    task=next;
    if(!win.isDestroyed())win.webContents.send('model-progress',task);
  };
  async function snapshot(){
    let free=null;
    try{free=await freeSpace(folder);}catch{}
    return {folder,custom:!!linked(),variants,free,task};
  }
  function download(row){
    const controller=new AbortController();
    operation=controller;
    const update=progress=>publish({id:row.id,...progress});
    update({phase:'Preparing',done:0,bytes:total(row)});
    install(row,folder,(url,opts)=>net.fetch(url,opts),controller.signal,update).then(()=>{
      scan();
    }).catch(e=>{
      const detail=e.code==='ENOSPC'?'Disk full. Choose another folder.':
        e.code==='EACCES'||e.code==='EPERM'?'Write access denied. Choose another folder.':e.message;
      update({...task,phase:controller.signal.aborted?'Paused':'Failed',
        error:controller.signal.aborted?'':detail});
    }).finally(()=>{operation=null;});
  }
  ipcMain.handle('model-library',async(e,action,id)=>{
    if(!trusted(e))throw Error('Invalid window');
    if(action==='state')return snapshot();
    if(action==='pause'){operation?.abort();return snapshot();}
    if(operation||choosing)throw Error('Pause the current download before changing the library.');
    if(action==='dismiss'){publish(null);return snapshot();}
    if(action==='choose'||action==='reset'){
      choosing=true;
      try{
        let target=standard;
        if(action==='choose'){
          const result=await dialog.showOpenDialog(win,{title:'Choose a GGUF folder',defaultPath:folder,
            properties:['openDirectory','createDirectory','dontAddToRecent']});
          if(result.canceled||!result.filePaths[0])return snapshot();
          target=path.resolve(result.filePaths[0]);
          if(target===path.parse(target).root)throw Error('Choose a model folder, not an entire drive.');
          await fs.promises.access(target,fs.constants.R_OK);
        }
        await fs.promises.writeFile(prefs,JSON.stringify({folder:target}),'utf8');
        folder=target;publish(null);scan();
      }finally{choosing=false;}
    }else if(action==='install'){
      const row=catalog.find(x=>x.id===id);
      if(!row)throw Error('Unknown model.');
      if(current()?.models.some(m=>m.file===filename(row.files[0])&&m.fileBytes===row.files[0].bytes&&
        (m.packageId?m.packageId===row.id:!row.quant.includes(' PLE'))))throw Error('This model is already installed.');
      download(row);
    }else throw Error('Unknown library action.');
    return snapshot();
  });
  return {linked,close:()=>operation?.abort()};
}
module.exports={modelLibrary};
