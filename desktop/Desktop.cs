using System;
using System.IO;
using System.Text;
using System.Windows.Forms;
using System.Threading;
using System.Diagnostics;
using System.Web.Script.Serialization;
using System.Drawing;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

sealed partial class Desktop : Form {
    const string Home = "http://127.0.0.1:8090/";
    static readonly string Dir = AppDomain.CurrentDomain.BaseDirectory;
    static readonly string Root = Path.GetFullPath(Path.Combine(Dir, ".."));
    readonly WebView2 browser = new WebView2();
    readonly Dictionary<string,byte[]> assets = new Dictionary<string,byte[]>();
    readonly Process host = new Process();
    bool owned, online, ready, closing;
    [DllImport("user32.dll")] static extern bool SetProcessDpiAwarenessContext(IntPtr value);
    [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr h,int attr,ref int value,int size);

    [STAThread] static void Main() {
        bool first;
        string instance = @"Local\WizzaDesktop-" + Dir.ToLowerInvariant().GetHashCode();
#if DEV
        instance += "-dev";
#endif
        using (var mutex = new Mutex(true, instance, out first)) {
            if (!first) {
                foreach(var p in Process.GetProcessesByName(Process.GetCurrentProcess().ProcessName))
                    if(p.MainWindowHandle!=IntPtr.Zero) { ShowWindow(p.MainWindowHandle,9);SetForegroundWindow(p.MainWindowHandle);break; }
                return;
            }
            try {SetProcessDpiAwarenessContext(new IntPtr(-4));} catch (EntryPointNotFoundException) {}
            Application.EnableVisualStyles();
            Application.Run(new Desktop());
        }
    }
    [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr h,int cmd);
    [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr h);

    Desktop() {
        Text="Wizza Desktop";
        Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        BackColor=Color.FromArgb(9,10,11);
        StartPosition=FormStartPosition.CenterScreen;
        var bounds=Screen.PrimaryScreen.WorkingArea;
        Size=new Size(Math.Min(1320,bounds.Width),Math.Min(880,bounds.Height));
        MinimumSize=new Size(800,570);
        browser.DefaultBackgroundColor=BackColor;
        browser.Dock=DockStyle.Fill;
        Controls.Add(browser);
        Shown+=Boot;
        FormClosing+=ClosingWindow;
    }
    void ClosingWindow(object sender,FormClosingEventArgs e) {
        if (owned && e.CloseReason==CloseReason.UserClosing &&
            MessageBox.Show(this,"Closing Wizza Desktop will stop its local engine and any active generation. Close now?",
              Text,MessageBoxButtons.YesNo,MessageBoxIcon.Question,MessageBoxDefaultButton.Button2)!=DialogResult.Yes) {
            e.Cancel=true;return;
        }
        closing=true;
        try { host.StandardInput.Close(); } catch (InvalidOperationException) {}
        browser.Dispose();
    }
    void Bundle() {
        var web=Path.Combine(Root,"web");
        foreach(string f in new[]{"styles.css","app.js","attachments.js","chat-render.js","scene.js","wizza.svg","favicon.svg","inter-latin.woff2","flux.png","ascii_art.js"})
            assets["/wizza-assets/"+f]=File.ReadAllBytes(Path.Combine(web,f));
        string html=File.ReadAllText(Path.Combine(web,"index.html")).Replace("</head>",
            "<link rel=\"stylesheet\" href=\"/desktop.css\"><script defer src=\"/desktop.js\"></script></head>");
        assets["/"]=Encoding.UTF8.GetBytes(html);
        foreach(string f in new[]{"desktop.css","desktop.js"}) assets["/"+f]=File.ReadAllBytes(Path.Combine(Dir,f));
        // Protect unsent drafts, including attachments, before Studio consumes them.
        const string attach="async function add(selection) {";
        string files=Encoding.UTF8.GetString(assets["/wizza-assets/attachments.js"]);
        if(!files.Contains(attach))throw new Exception("Update the Wizza attachment adapter.");
        assets["/wizza-assets/attachments.js"]=Encoding.UTF8.GetBytes(files.Replace(attach,
            attach+" if(local() && !await window.desktopFiles(selection)) return;"));
        string js=Encoding.UTF8.GetString(assets["/wizza-assets/app.js"]);
        const string take="const files = attachments.take();";
        const string hook="initLayerMatrix();";
        if(!js.Contains(take)||!js.Contains(hook)) throw new Exception("This version of Wizza Studio needs a matching desktop adapter.");
        js=js.Replace(take,@"if (isLocalWizzaBase(state.settings.baseUrl) && !window.desktopGate(overrideText,sendPrompt)) return;
            "+take).Replace(hook,hook+@"window.wizzaUI = {local:()=>isLocalWizzaBase(state.settings.baseUrl), poll:pollTelemetry,
            streaming:()=>state.isStreaming, toast:showToast, session:()=>getActiveSession(), localBase:()=>{if(!isLocalWizzaBase(state.settings.baseUrl))state.settings.apiKey='';state.settings.baseUrl=DEFAULT_LOCAL_BASE;state.settings.model='';saveState();refreshEndpointUiAndSnippets();}};");
        assets["/wizza-assets/app.js"]=Encoding.UTF8.GetBytes(js.Replace("Chats saved in this browser","Chats saved in Wizza Desktop"));
    }
    void Serve(object sender, CoreWebView2WebResourceRequestedEventArgs e) {
        Uri u=new Uri(e.Request.Uri);
        byte[] data;
        string mime;
        if(assets.TryGetValue(u.AbsolutePath,out data)){
            switch(Path.GetExtension(u.AbsolutePath)) {
                case ".css":mime="text/css";break;
                case ".js":mime="application/javascript";break;
                case ".woff2":mime="font/woff2";break;
                case ".svg":mime="image/svg+xml";break;
                case ".png":mime="image/png";break;
                default:mime="text/html";break;
            }
            e.Response=browser.CoreWebView2.Environment.CreateWebResourceResponse(new MemoryStream(data),200,"OK",
                "Cache-Control: no-store\r\nContent-Type: "+mime+"\r\nX-Content-Type-Options: nosniff");
        } else if(!online) {
            e.Response=browser.CoreWebView2.Environment.CreateWebResourceResponse(
                new MemoryStream(Encoding.UTF8.GetBytes("{\"error\":\"Engine offline\"}")),503,"Offline","Content-Type: application/json");
        }
    }
    void StartHost() {
        var info=new ProcessStartInfo(Path.Combine(Root,"python","python.exe"),
            "-B -u -X utf8 \""+Path.Combine(Dir,"host.py")+"\"");
        info.WorkingDirectory=Root;
        info.CreateNoWindow=true;
        info.UseShellExecute=false;
        info.RedirectStandardOutput=info.RedirectStandardInput=info.RedirectStandardError=true;
        info.StandardOutputEncoding=info.StandardErrorEncoding=Encoding.UTF8;
        info.EnvironmentVariables["PATH"]=Path.Combine(Root,"bin")+";"+info.EnvironmentVariables["PATH"];
        info.EnvironmentVariables.Remove("PYTHONHOME");
        info.EnvironmentVariables.Remove("PYTHONPATH");
        host.StartInfo=info;
        host.OutputDataReceived+=(s,e)=>{
            if(closing || e.Data==null || !IsHandleCreated)return;
            BeginInvoke((Action)(()=>{
                if(closing)return;
                var state=new JavaScriptSerializer().Deserialize<Dictionary<string,object>>(e.Data);
                owned=(bool)state["owned"];
                online=(string)state["status"]=="online";
                if(ready) browser.CoreWebView2.PostWebMessageAsJson(e.Data);
            }));
        };
        host.ErrorDataReceived+=(s,e)=>{
            if(e.Data!=null) try{File.AppendAllText(Path.Combine(Root,@"logs\desktop.log"),e.Data+Environment.NewLine);} catch(IOException){}
        };
        host.EnableRaisingEvents=true;
        host.Exited+=(s,e)=>{if(!closing && IsHandleCreated) BeginInvoke((Action)(()=>{
            if(closing)return;
            owned=online=false;
            MessageBox.Show(this,"The engine controller exited. See logs\\desktop.log and reopen Wizza Desktop.",Text);
        }));};
        host.Start();
        host.BeginOutputReadLine();host.BeginErrorReadLine();
    }
    async void Boot(object sender,EventArgs args) {
        try {
            int dark=1;DwmSetWindowAttribute(Handle,20,ref dark,4);
            Bundle();
            string profile=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Wizza","Desktop");
#if QA
            profile=Path.Combine(Dir,"build","test-profile");
#endif
#if DEV
            profile=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Wizza","DevPreview");
#endif
            var env=await CoreWebView2Environment.CreateAsync(null,profile);
            if(closing)return;
            await browser.EnsureCoreWebView2Async(env);
            if(closing)return;
            var core=browser.CoreWebView2;
            core.Settings.AreHostObjectsAllowed=false;
            core.Settings.IsStatusBarEnabled=false;
            core.Settings.IsZoomControlEnabled=true;
            core.Settings.AreDevToolsEnabled=false;
            core.Settings.IsPasswordAutosaveEnabled=false;
            core.AddWebResourceRequestedFilter(Home+"*",CoreWebView2WebResourceContext.All);
            core.WebResourceRequested+=Serve;
            core.NavigationStarting+=(s,e)=>{if(e.Uri!=Home)e.Cancel=true;};
            core.NewWindowRequested+=(s,e)=>{
                e.Handled=true;
                Uri u;
                if(e.IsUserInitiated && Uri.TryCreate(e.Uri,UriKind.Absolute,out u) && (u.Scheme=="https"||u.Scheme=="http"))
                    Process.Start(new ProcessStartInfo(u.AbsoluteUri){UseShellExecute=true});
            };
            StartHost();
            core.WebMessageReceived+=(s,e)=>{
                if(e.Source!=Home || closing || host.HasExited)return;
                string line=e.WebMessageAsJson;
                if(line.Length>2048)return;
                ready=true;
                try { host.StandardInput.WriteLine(line); } catch(IOException) {}
            };
#if DEV
            EnablePreview(core);
#endif
            core.Navigate(Home);
#if QA
            await Smoke();
#endif
        } catch(Exception e) {
#if QA
            File.WriteAllText(Path.Combine(Dir,"build","failure.txt"),e.ToString());
#else
            if(!closing)MessageBox.Show(this,e.Message,"Wizza Desktop · Startup error");
#endif
            owned=false;
            Close();
        }
    }
}
