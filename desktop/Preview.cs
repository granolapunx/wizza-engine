using System;
using System.IO;
using System.Linq;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;

sealed partial class Desktop {
    const string PreviewTitle="Wizza Dev Preview  |  F5 Reload   ·   F12 DevTools";
    readonly Timer previewTimer=new Timer { Interval=450 };
    int previewRevision;
    void EnablePreview(CoreWebView2 core) {
        Text="Wizza Dev Preview  |  Loading...";
        core.Settings.AreDevToolsEnabled=true;
        string[] styles={ Path.Combine(Dir,"desktop.css"),Path.Combine(Root,"web","styles.css") };
        string[] scripts={"index.html","app.js","chat-render.js","attachments.js","scene.js","wizza.svg","favicon.svg","flux.png","ascii_art.js","inter-latin.woff2"};
        scripts=scripts.Select(f=>Path.Combine(Root,"web",f)).Concat(new[]{Path.Combine(Dir,"desktop.js")}).ToArray();
        Func<string[],string> stamp=paths=>String.Join("|",paths.Select(p=>File.GetLastWriteTimeUtc(p).Ticks.ToString()));
        string css=stamp(styles),js=stamp(scripts);
        bool loaded=false,checking=false;
        core.NavigationStarting+=(s,e)=>{
            if(e.Cancel || e.Uri!=Home)return;
            try {
                Bundle();
                css=stamp(styles);js=stamp(scripts);
                loaded=false;ready=false;
            }catch(Exception ex){
                e.Cancel=true; Text="Wizza Dev Preview  |  "+ex.Message;
            }
        };
        core.NavigationCompleted+=async(s,e)=>{
            if(closing || !e.IsSuccess)return;
            try {
                var mounted=await core.ExecuteScriptAsync("!!(window.wizzaUI && document.getElementById('localLibrary') && document.getElementById('chatInput'))");
                loaded=true;
                Text=mounted=="true"?PreviewTitle+"  |  UI #"+(++previewRevision):"Wizza Dev Preview  |  Check console (F12)";
            }catch(Exception ex){if(!closing)Text="Wizza Dev Preview  |  "+ex.Message;}
        };
        previewTimer.Tick+=async(s,e)=>{
            if(closing || checking || !loaded)return;
            checking=true;
            try {
                string nextCss=stamp(styles), nextJs=stamp(scripts);
                if(nextCss!=css){
                    assets["/desktop.css"]=File.ReadAllBytes(styles[0]);
                    assets["/wizza-assets/styles.css"]=File.ReadAllBytes(styles[1]);
                    string updated=await core.ExecuteScriptAsync(@"(()=>{
                        const sheets=Array.from(document.querySelectorAll('link[rel=stylesheet]'));
                        for(const link of sheets){
                            const url=new URL(link.href);
                            url.searchParams.set('preview',Date.now());
                            link.href=url.href;
                        }
                        return sheets.length;
                    })()");
                    css=nextCss;
                    Text=PreviewTitle+"  |  CSS #"+(++previewRevision)+" ("+updated+" sheets)";
                }
                if(nextJs!=js){
                    string safe=await core.ExecuteScriptAsync(@"!window.wizzaUI?.streaming()
                        && !document.getElementById('chatInput')?.value
                        && !document.getElementById('fileTray')?.childElementCount
                        && !document.querySelector('dialog[open],:popover-open')
                        && !document.querySelector('#deskPower:disabled:not([data-state=external])')");
                    if(safe=="true")core.Reload();
                    else Text="Wizza Dev Preview  |  Reload pending  ·  F5 to force";
                }
            }catch(Exception ex){if(!closing)Text="Wizza Dev Preview  |  "+ex.Message;}
            finally {checking=false;}
        };
        FormClosed+=(s,e)=>previewTimer.Dispose();
        previewTimer.Start();
    }
}