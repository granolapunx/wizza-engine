param([switch]$QA,[switch]$Dev)
if($QA -and $Dev){throw 'Choose QA or Dev'}
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
New-Item -ItemType Directory -Force build | Out-Null
$version='1.0.2903.40'
$pkg="$PSScriptRoot\build\Microsoft.Web.WebView2.$version.zip"
if(!(Test-Path $pkg)){
  Invoke-WebRequest -UseBasicParsing "https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/$version/microsoft.web.webview2.$version.nupkg" -OutFile $pkg
}
if((Get-FileHash $pkg).Hash -ne 'EF128016DD1E51C59178C827ED5B8AA3322C57AFA8675D930F8109505542AD74'){throw "Unexpected WebView2 package"}
if(!(Test-Path build/sdk/lib/net462/Microsoft.Web.WebView2.Core.dll)){
  Expand-Archive -LiteralPath $pkg -DestinationPath build/sdk -Force
}
foreach($file in @('build/sdk/lib/net462/Microsoft.Web.WebView2.Core.dll','build/sdk/lib/net462/Microsoft.Web.WebView2.WinForms.dll','build/sdk/runtimes/win-x64/native/WebView2Loader.dll')){
    $dst=Split-Path $file -Leaf
    if(!(Test-Path $dst) -or (Get-FileHash $dst).Hash -ne (Get-FileHash $file).Hash){Copy-Item $file -Destination . -Force}
}
Copy-Item build/sdk/LICENSE.txt build/WebView2-LICENSE.txt
Copy-Item build/sdk/NOTICE.txt build/WebView2-NOTICE.txt
& "$PSScriptRoot\build-icon.ps1"
$options=@('/nologo','/target:winexe','/optimize+','/platform:x64','/win32icon:build\Wizza.ico','/r:Microsoft.Web.WebView2.Core.dll','/r:Microsoft.Web.WebView2.WinForms.dll','/r:System.Windows.Forms.dll','/r:System.Drawing.dll','/r:System.Web.Extensions.dll')
if($Dev){$options+='/define:DEV','/out:Wizza Dev Preview.exe','Preview.cs'}elseif($QA){$options+='/define:QA','/out:WizzaSmoke.exe','Smoke.cs'}else{$options+='/out:Wizza Desktop.exe'}
& "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" @options Desktop.cs
if($LASTEXITCODE){throw "Desktop compilation failed"}
