'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const path=require('node:path'), fs=require('node:fs/promises'), os=require('node:os');
const {operate,commit}=require('./project.cjs');

test('Project operations are scoped and changes require a reviewed version',async t=>{
  const tmp=await fs.mkdtemp(path.join(os.tmpdir(),'wizza-workspace-'));
  t.after(()=>fs.rm(tmp,{recursive:true,force:true}));
  const root=await fs.realpath(tmp);
  const read=name=>operate(root,'read_file',{path:name});
  const propose=(name,content)=>operate(root,'create_file',{path:name,content});
  const filename='sample/app.html';
  const data='<main>ทดสอบ</main>';
  const {proposal}=await propose(filename,data);
  await assert.rejects(read(filename));
  await commit(root,proposal);
  assert.equal((await read(filename)).files[0].text,data);
  await assert.rejects(commit(root,proposal));
  assert.equal((await operate(root,'publish_artifact',{path:filename})).file.content,data);
  assert.equal((await operate(root,'search_files',{query:'ทดสอบ'})).matches.length,1);
  const patch=await operate(root,'apply_patch',{path:filename,edits:[{before:'ทดสอบ',after:'Test'}]});
  await fs.writeFile(path.join(root,filename),'Changed');
  await assert.rejects(commit(root,patch.proposal),/changed/);
  assert.equal((await read(filename)).files[0].text,'Changed');
  await assert.rejects(operate(root,'apply_patch',{path:filename,edits:[{before:'absent',after:'X'}]}));
  for(const name of ['../outside.md','C:/test.md','test.md:stream.txt','.env','.git/config.txt','secret.json','file.exe','/etc/example.md']) {
    await assert.rejects(propose(name,'test'));
    await assert.rejects(read(name));
  }
  await fs.symlink(path.join(root,'sample'),path.join(root,'alias'),'junction');
  await assert.rejects(read('alias/app.html'));
  await assert.rejects(commit(root,(await propose('alias/fake.md','x')).proposal));
  await fs.link(path.join(root,filename),path.join(root,'hard.md'));
  await assert.rejects(read('hard.md'));
});

test('Glob, code outline, symbol search and Git use the connected project',async t=>{
  const root=await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(),'wizza-tools-')));
  t.after(()=>fs.rm(root,{recursive:true,force:true}));
  await fs.mkdir(path.join(root,'src'));
  await fs.writeFile(path.join(root,'src','example.js'),'export async function greet() {}\n');
  await fs.writeFile(path.join(root,'.env'),'PRIVATE');
  assert.deepEqual((await operate(root,'glob_files',{pattern:'**/*.js'})).items,['src/example.js']);
  assert.equal((await operate(root,'code_outline',{path:'src/example.js'})).matches[0].name,'greet');
  assert.equal((await operate(root,'find_symbol',{name:'greet'})).matches[0].line,1);
  await assert.rejects(operate(root,'run_command',{command:'Get-Date'}),/Unsupported/);
  const git=(...args)=>require('node:child_process').execFileSync('git',args,{cwd:root,windowsHide:true});
  git('init','-q');
  const status=(await operate(root,'git_status',{})).text;
  assert.match(status,/example\.js/);
  assert.doesNotMatch(status,/\.env/);
  git('add','src/example.js');
  await fs.appendFile(path.join(root,'src','example.js'),'const changed = true;\n');
  assert.match((await operate(root,'git_diff',{})).text,/changed/);
});
test('PowerShell requires explicit approval for each command',async t=>{
  const root=await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(),'wizza-ps-')));
  t.after(()=>fs.rm(root,{recursive:true,force:true}));
  let project,approved=false;
  require('./project.cjs').register({qaFolder:root,trusted:()=>true,win:new (require('node:events').EventEmitter)(),
    app:{getPath:()=>root},dialog:{showMessageBox:async()=>({response:Number(approved)})},
    ipcMain:{handle:(_,fn)=>{project=fn;}}});
  const {project:{id}}=await project({},'choose');
  const args={key:'test',command:"Write-Output 'ok-wizza'"};
  assert.match((await project({},'run_command',id,args)).error,/declined/);
  approved=true;
  assert.equal((await project({},'run_command',id,args)).text.trim(),'ok-wizza');
});

