'use strict';
const test=require('node:test'), assert=require('node:assert/strict');
const fs=require('node:fs'),os=require('node:os'),path=require('node:path'),crypto=require('node:crypto');
const {directory,filename,install,url}=require('./model-store.cjs');
const rows=require('./models.json');
const contents=[Buffer.from('GGUF-part-one'),Buffer.from('GGUF-part-two')];
const row={...rows.find(r=>r.files.length===2),files:contents.map((data,i)=>({
  bytes:data.length,sha:crypto.createHash('sha256').update(data).digest('hex'),
  path:'IQ2/test-0000'+(i+1)+'-of-00002.gguf'
}))};
function tmp(t){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'wizza-test-'));
  t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  const dir=path.join(root,directory(row));
  return {root,dir,files:row.files.map(f=>path.join(dir,filename(f)))};
}
const complete=async u=>new Response(contents[Number(u.includes('00002-of'))]);
test('pinned GGUF catalog contains whole sets and no helper models',()=>{
  const dirs=new Set();
  for(const r of rows){
    assert(!dirs.has(directory(r)));dirs.add(directory(r));
    assert(r.bits>=2);
    assert(!/^(mtp-|mmproj|ngram|dflash)|lora/i.test(filename(r.files[0])));
    for(const [index,f] of r.files.entries()){
      assert(url(r,f).startsWith('https://huggingface.co/'));
      if(r.files.length>1)assert.equal(filename(f),filename(r.files[0]).replace('00001-of','0000'+(index+1)+'-of'));
    }
  }
  for(const family of ['qwen4','flash','muse','nano'])assert(rows.some(r=>r.family===family&&r.bits===2));
});
test('resume interrupted transfer and expose primary last',async t=>{
  const {root,files,dir}=tmp(t);
  fs.mkdirSync(dir);fs.writeFileSync(files[1]+'.part','');fs.writeFileSync(files[0]+'.part',contents[0].subarray(0,4));
  const fetcher=async(u,opts)=>{
    if(u.includes('00001-of')){
      assert.equal(opts.headers.Range,'bytes=4-');
      return new Response(contents[0].subarray(4),{status:206,headers:{'Content-Range':'bytes 4-12/13'}});
    }
    assert(!fs.existsSync(files[0]));
    return complete(u);
  };
  await install(row,root,fetcher,new AbortController().signal,()=>{});
  files.forEach((p,i)=>assert.deepEqual(fs.readFileSync(p),contents[i]));
  await install(row,root,()=>assert.fail('duplicate download'),new AbortController().signal,()=>{});
});
test('corrupted part, existing user file and ignored range',async t=>{
  const {root,files}=tmp(t);
  const run=fn=>install(row,root,fn,new AbortController().signal,()=>{});
  await assert.rejects(run(async()=>new Response(Buffer.alloc(13))),/SHA-256/);
  assert(!fs.existsSync(files[0]+'.part'));
  fs.writeFileSync(files[0]+'.part','GGUF');
  await assert.rejects(run(complete),/range/);
  assert.equal(fs.readFileSync(files[0]+'.part','utf8'),'GGUF');
  fs.writeFileSync(files[1],'old');
  await assert.rejects(run(complete),/Existing/);
  assert.equal(fs.readFileSync(files[1],'utf8'),'old');
});
test('pause keeps verified part and skips it on retry',async t=>{
  const {root,files}=tmp(t),controller=new AbortController();
  await assert.rejects(install(row,root,async u=>{
    if(u.includes('00002-of'))controller.abort();
    return complete(u);
  },controller.signal,()=>{}),{name:'AbortError'});
  assert(!fs.existsSync(files[0]));
  assert.deepEqual(fs.readFileSync(files[0]+'.part'),contents[0]);
  await install(row,root,async u=>{assert(u.includes('00002-of'));return complete(u);},new AbortController().signal,()=>{});
  assert.deepEqual(fs.readFileSync(files[1]),contents[1]);
});
test('folder picker persists, resets, scans and installs only by catalog ID',async t=>{
  const {modelLibrary}=require('./model-library.cjs');
  const {root}=tmp(t),linked=path.join(root,'shared');
  fs.mkdirSync(linked);
  let callback,scans=0;
  const mock={root,app:{getPath:()=>root},win:{isDestroyed:()=>false,webContents:{send(){}}},
    ipcMain:{handle:(_,fn)=>{callback=fn;}},trusted:e=>e===1,
    dialog:{showOpenDialog:async()=>({filePaths:[linked]})},scan:()=>scans++,current:()=>null};
  modelLibrary(mock);
  await assert.rejects(callback(0,'choose'),/Invalid window/);
  await assert.rejects(callback(1,'install','https://example.org/file'),/Unknown model/);
  assert.equal((await callback(1,'choose')).folder,linked);
  assert.equal(modelLibrary(mock).linked(),linked);
  assert.equal((await callback(1,'reset')).custom,false);
  assert.equal(modelLibrary(mock).linked(),'');
  assert.equal(scans,2);assert(fs.existsSync(linked));
});
