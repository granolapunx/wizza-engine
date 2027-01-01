'use strict';
// Parse only. Never visit URLs, import modules or evaluate page code.
const {parse}=require('parse5');
// Share the inert parser with the desktop search provider adapters.
const acorn=require('acorn');
const requiredEnd=new Set(['script','style','title','textarea','svg','canvas','template','div','section','main','article','span','button','form','a','table']);
module.exports=function checkHTML(file,text){
  const issues=[];
  let scripts=0,external=0;
  function issue(line,message){
    if(issues.length<6)issues.push('Line '+(line||1)+' · '+message.slice(0,240));
  }
  if(!text.trim())issue(1,'Empty HTML');
  const tree=parse(text,{sourceCodeLocationInfo:true,onParseError:e=>{
    if(e.code!=='missing-doctype')issue(e.startLine,e.code);
  }});
  const stack=[tree];
  while(stack.length){
    const node=stack.pop(),tag=node.tagName,loc=node.sourceCodeLocation;
    if(node.content)stack.push(node.content);
    const children=node.childNodes||[];
    for(let i=children.length-1;i>=0;i--)stack.push(children[i]);
    if(!loc?.startTag)continue;
    if(requiredEnd.has(tag)&&!loc.endTag &&
      !(node.namespaceURI!=='http://www.w3.org/1999/xhtml' && text.slice(loc.startOffset,loc.startTag.endOffset).endsWith('/>')))
      issue(loc.startLine,'Missing </'+tag+'>');
    if(tag!=='script')continue;
    const attrs=Object.fromEntries(node.attrs.map(a=>[a.name,a.value]));
    if(Object.hasOwn(attrs,'src')){external++;continue;}
    const type=(attrs.type||'').toLowerCase().split(';')[0].trim();
    if(type && type!=='module' && !/^(application|text)\/(x-)?(java|ecma)script$/.test(type))continue;
    const body=children.map(n=>n.value||'').join('');
    scripts++;
    try{acorn.parse(body,{ecmaVersion:'latest',sourceType:type==='module'?'module':'script'});}
    catch(e){issue(loc.startTag.endLine+(e.loc?.line||1)-1,'Inline JS · '+e.message.replace(/ \(\d+:\d+\)$/,''));}
  }
  return {file,ok:!issues.length,scripts,externalScriptsSkipped:external,...(issues.length?{error:issues.join('\n')}:{})};
};
module.exports.parse=parse;
