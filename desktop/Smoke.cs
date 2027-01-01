using System;
using System.IO;
using System.Threading.Tasks;
using Microsoft.Web.WebView2.Core;

sealed partial class Desktop {
    async Task<string> JS(string code){return await browser.CoreWebView2.ExecuteScriptAsync(code);}
    async Task Until(string expr,int seconds) {
        for(int i=0;i<seconds*4;i++){
            if(await JS("Boolean("+expr+")")=="true")return;
            await Task.Delay(250);
        }
        throw new Exception(expr+" failed. "+await JS("document.body.innerText.substring(0,1300)"));
    }
    async Task Shot(string name){
        await Task.Delay(450);
        using(var f=File.Create(Path.Combine(Dir,"build",name+".png")))
            await browser.CoreWebView2.CapturePreviewAsync(CoreWebView2CapturePreviewImageFormat.Png,f);
    }
    async Task Smoke(){
        string log=Path.Combine(Dir,"build","qa.txt");
        File.WriteAllText(log,"Starting\n");
        await Until("document.getElementById('localLibrary')",12);
        await Until("document.querySelector('#deskPower').dataset.state",14);
        File.AppendAllText(log,await JS("document.querySelector('#localName').innerText+' '+document.querySelector('#powerText').innerText")+"\n");
        await Shot("home");
        await JS("document.querySelector('#localLibrary').click()");
        await Shot("models");
        if(online||Environment.GetEnvironmentVariable("WIZZA_CHECK_UI")=="1"){owned=false;Close();return;}
        await JS("Array.from(document.querySelectorAll('.entry')).find(x=>x.title.includes('AD-IQ4_XS')).click()");
        await Until("document.querySelector('#localName').innerText.includes('Atomic') && !document.querySelector('#deskPower').disabled",8);
        await JS("document.querySelector('#localLibrary').click()");
        await JS("Array.from(document.querySelectorAll('.entry')).find(x=>x.title.includes('UD-Q3_K_XL')).click()");
        await Until("document.querySelector('#localName').innerText.includes('UD-Q3_K_XL') && !document.querySelector('#deskPower').disabled",8);
        await JS("document.querySelector('#btnNewChat').click();let dt=new DataTransfer();dt.items.add(new File(['17 x 23'], 'question.txt',{type:'text/plain'}));let f=document.getElementById('filePicker');f.files=dt.files;f.dispatchEvent(new Event('change'))");
        await Until("document.getElementById('fileTray').innerText.includes('question.txt')",5);
        await Task.Delay(350);
        await JS("let t=document.querySelector('#chatInput');t.value='Calculate the multiplication in the attached document. Reply with only the number.';t.dispatchEvent(new Event('input'));document.querySelector('#btnSend').click()");
        await Until("document.querySelector('#deskPower').dataset.state==='on'",155);
        await Until("document.querySelector('#messageList').innerText.includes('391')&&!window.wizzaUI.streaming()",70);
        File.AppendAllText(log,await JS("document.getElementById('messageList').innerText.slice(-210)")+"\n");
        await Shot("chat");
        if(await JS("document.getElementById('messageList').innerText.includes('question.txt')")!="true") throw new Exception("Missing attachment");
        if(!owned)throw new Exception("not owned");
        await JS("window.confirm=()=>true;document.getElementById('deskPower').click()");
        await Until("document.getElementById('powerText').innerText==='Start engine'",45);
        File.AppendAllText(log,"PASS\n");
        owned=false;Close();
    }
}