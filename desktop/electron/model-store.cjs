'use strict';
const fs=require('node:fs'), path=require('node:path'), crypto=require('node:crypto');
const io=fs.promises;
const {pipeline}=require('node:stream/promises');
const {Readable}=require('node:stream');
const format=n=>(n/1e9).toFixed(2)+' GB';
const total=row=>row.files.reduce((s,x)=>s+x.bytes,0);
function directory(row){
  return [row.family,row.repo.split('/')[0],row.quant,row.id].join('-').toLowerCase().replace(/[^a-z0-9_-]+/g,'-');
}
function filename(file){return file.name||path.posix.basename(file.path);}
function url(row,file){
  const repo=file.repo||row.repo, rev=file.revision||row.revision;
  if(!/^(AtomicChat|unsloth|SC117|ISTA-DASLab)\/[\w.-]+$/.test(repo)||!/^[a-f0-9]{40}$/.test(rev)||
     !/^[\w./-]+\.gguf$/i.test(file.path)||file.path.includes('..')||!/^[\w.-]+\.gguf$/i.test(filename(file))||
     !Number.isSafeInteger(file.bytes)||file.bytes<=0||!/^[0-9a-f]{64}$/.test(file.sha))throw Error('Invalid catalog entry.');
  return 'https://huggingface.co/'+repo+'/resolve/'+rev+'/'+file.path;
}
async function stat(file){
  try{
    const st=await io.lstat(file);
    if(st.isSymbolicLink())throw Error('Choose a folder without linked download files.');
    return st;
  }catch(e){if(e.code!=='ENOENT')throw e;}
}
async function freeSpace(folder){
  const st=await io.statfs(folder);
  return st.bavail*st.bsize;
}
async function hashFile(file,hash,signal){
  for await(const buf of fs.createReadStream(file,{signal,highWaterMark:1024*1024}))hash.update(buf);
}
// Only accept the pinned, complete byte range. Partial data never has a GGUF extension.
async function transfer(row,file,dest,fetcher,signal,progress){
  const hash=crypto.createHash('sha256');
  const partial=await stat(dest);
  if(partial&&(!partial.isFile()||partial.nlink>1))throw Error('Choose a folder without linked download files.');
  let offset=partial?.size||0;
  if(offset>file.bytes)throw Error('Unexpected partial file size.');
  if(offset)await hashFile(dest,hash,signal);
  signal.throwIfAborted();
  if(offset<file.bytes){
    const res=await fetcher(url(row,file),{signal,cache:'no-store',credentials:'omit',headers:offset?{Range:'bytes='+offset+'-'}:{}});
    const size=res.headers.get('content-length');
    if((offset?res.status!==206:res.status!==200)||
       (offset && res.headers.get('content-range')!=='bytes '+offset+'-'+(file.bytes-1)+'/'+file.bytes)||
       (size!==null&&Number(size)!==file.bytes-offset)){
      await res.body?.cancel();
      throw Error('Download refused or unexpected range (HTTP '+res.status+'). Retry from Models.');
    }
    signal.throwIfAborted();
    await pipeline(Readable.fromWeb(res.body),async function*(source){
      for await(const chunk of source){
        if(offset+chunk.length>file.bytes)throw Error('Unexpected response size.');
        offset+=chunk.length;hash.update(chunk);progress(chunk.length);yield chunk;
      }
    },fs.createWriteStream(dest,{flags:partial?'a':'wx'}),{signal});
  }
  if(offset!==file.bytes)throw Error('Download interrupted. Select Install to resume.');
  if(hash.digest('hex')!==file.sha){
    await io.unlink(dest);
    throw Error('SHA-256 mismatch. The damaged part was discarded. Retry to download it again.');
  }
}
async function install(row,folder,fetcher,signal,notify){
  const dir=path.join(folder,directory(row));
  row.files.forEach(file=>url(row,file));
  await io.mkdir(folder,{recursive:true});
  const exists=await stat(dir);
  const files=row.files.map(f=>path.join(dir,filename(f)));
  let done=0,last=0;
  const existing=[];
  for(const [i,file] of files.entries()){
    const full=await stat(file);
    if(full&&full.size!==row.files[i].bytes)throw Error('Existing file differs. Choose another folder.');
    existing[i]=!!full;
    done+=full?.size||(await stat(file+'.part'))?.size||0;
  }
  const bytes=total(row);
  if(bytes-done>await freeSpace(folder))throw Error('Requires '+format(bytes-done)+' free. Choose another folder.');
  if(!exists)await io.mkdir(dir);
  const tick=(phase,part,delta=0)=>{
    done+=delta;
    if(!delta||Date.now()-last>250){notify({phase,part,done,bytes});last=Date.now();}
  };
  for(const [i,file] of files.entries()){
    signal.throwIfAborted();
    tick('Checking',i+1);
    if(existing[i]){
      const hash=crypto.createHash('sha256');
      await hashFile(file,hash,signal);
      if(hash.digest('hex')!==row.files[i].sha)throw Error('Existing file failed SHA-256. Choose another folder.');
    }else await transfer(row,row.files[i],file+'.part',fetcher,signal,delta=>tick('Downloading',i+1,delta));
  }
  signal.throwIfAborted();
  // Publish the primary file last so a simultaneous library scan sees a complete set.
  for(let i=files.length-1;i>=0;i--){
    if(existing[i])continue;
    if(await stat(files[i]))throw Error('A model appeared during installation. Refresh the library.');
    await io.rename(files[i]+'.part',files[i]);
  }
  tick('Installed',files.length);
}
module.exports={install,freeSpace,filename,total,directory,url};
