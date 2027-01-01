# Wizza desktop window for Electron

For normal use, download the Windows .7z and open `Wizza Desktop.exe` at the top level. The archive includes Electron, Python and the CUDA runtime. Keep the `desktop` folder beside the launcher.

To rebuild on Windows x64, run `.\build.ps1` here with Node.js, npm and the .NET Framework compiler installed. This restores the pinned Electron runtime and builds the top-level launcher and the local launchers. The app uses the Studio assets, local models and `desktop/host.py` from the engine installation.

Open Wizza Dev Preview.exe or run npm run dev for CSS updates and idle renderer reloads. F5 reloads Studio and F12 opens DevTools. Restart for changes to the Electron main process, preload or Python controller. Wizza Desktop.exe runs the regular profile. The profiles use %APPDATA%\Wizza\ElectronPreview and %APPDATA%\Wizza\Electron. Browser and WebView2 histories stay separate.

The draggable top bar uses native Windows caption controls. Alt+Left and Alt+Right move between workspace views and chats. Finished replies show elapsed time and measured generation speed. Hover over the metrics to see timing details.

The bottom-left Settings button or Ctrl + comma opens the full preferences page. Search General, Models, Instructions and Tools & integrations. Change the theme, message size, send shortcut, Activity expansion, model folder, connection, system prompt and tool selection here. Back returns to the previous view. The sliders icon at the far right of the header opens Quick settings. Telemetry and the local GPU shortcut open the same right panel with live engine metrics. Click the active header button again or press Escape to close. The reply footer measures the client stream. Telemetry shows the engine counters, including the final decode rate.

Generation contains per-model context caps for the next start, reasoning, sampling, max output, seed and system prompt presets. Auto keeps the hardware plan. Active shows the loaded context. Native Qwen4 35B models can select 512K or 1M (1,048,576 tokens) when the GGUF supports it. These settings stream KV data through system RAM and can increase memory use and latency. Restart the local engine to apply a change. The local advanced sampling fields are optional and omitted for external endpoints. Reset clears sampling and penalties while preserving output length, seed, reasoning, context and instructions. Connection manages the endpoint and credentials.

Run npm test for window checks with the isolated FrameTest profile. To test live inference as well, run npm test -- --chat-check with port 8090 free and Unsloth UD-Q3_K_XL selected. Only an engine started by the app has a stop control.
## Models

**Choose folder** adds an existing GGUF library and sets the destination for new installs. Wizza keeps scanning its own models folder. **Use default** disconnects the shared folder without moving or deleting its files. Keep the folder writable for downloads and Auto Pack.

**Browse** lists Qwen4, Flash Next, Muse Glimmer and NemoChonk Nano. Filter by publisher and bit depth. The catalog in `models.json` pins Hugging Face revisions and SHA-256 digests. Editions vary by publisher. The listed size includes all GGUF parts and any required separate PLE table. Allow additional space for runtime caches.

**Install** downloads one model at a time. Pause and resume from this screen. After a restart, select Install again for the same variant in the same folder to resume its partial files. Wizza verifies each part before exposing the model. **Installed** lists local models. Select **Use model** to return to Chat, then **Start engine** if needed.

## LAN access for OpenCode
Start your local engine. In Settings > Connection, select its private IPv4 interface, generate a key or supply 24–256 printable non-space ASCII characters, and enable LAN access. Copy LAN URL and Copy API key separately to your OpenAI-compatible client. Use the loaded model ID. Leave the Desktop endpoint on localhost. The encrypted key can be reused after closing Desktop, but sharing starts off. Disable sharing before rotating the key.

The listener uses TCP 8091 on the selected address only. It forwards authenticated model listing, chat, completions and responses requests to Wizza on 127.0.0.1:8090. Request limit 16 MiB. Use only a trusted private network. HTTP does not encrypt traffic. Restrict firewall access to the client machine. No public port forwarding. Run node lan-test.cjs --live to check the gateway against a running local engine.

## Chat workspace

The folder control under the composer connects a local project to the current chat. It also lists recent folders, opens a project file, and disconnects the folder. The compact Tools menu toggles Agent, opens Tools & integrations and offers a return to Ask during Full Access. Manage individual switches in Settings. Selecting a folder enables Agent tools. External providers never receive tool definitions from this harness. As with normal chat, switching providers can send existing chat messages to that provider.

With Agent tools enabled, Wizza can record up to 16 to-dos, update them over multiple calls, and show tool results under Activity in each reply. Expand a row for details. Consecutive reads and searches are grouped. Memory and skill entries reflect actual reads of project MEMORY.md, AGENTS.md and SKILL.md files. The model chooses which tools to use. The To-do panel belongs to the latest reply. Typing a new message hides the panel. Earlier updates remain in Activity.

Without a folder, the model can create and revise preview files stored with the chat. With a folder, it can list, search, read and batch-read text files, propose new files and exact replacements, and publish a saved file to Preview. Ask mode shows a review before saving. Choose a dedicated local project without confidential files. Searches are bounded and skip hidden files, links and common secret filenames. Glob, declaration search, outline, Git status and unstaged diff are available in connected projects. Symbol lookup uses simple declaration patterns. Git checks up to 110 existing eligible text files using Git for Windows in Program Files. All built-ins start enabled. Previously saved disabled tools stay disabled until selected in Settings. The chosen approval policy applies to PowerShell and Node. Both run with your Windows account permissions, including access beyond the connected folder. JavaScript syntax checks and Node scripts use the Node.js installation in Program Files. Diagnostics checks JS, JSON and common HTML markup errors. HTML checks parse inline classic and module scripts without executing them. They skip external scripts and do not validate CSS, TypeScript or runtime behavior. Use self-contained HTML for interactive previews. HTML runs in an isolated iframe with inline scripts and no external resources. Buttons and form handlers run inside the page. Form data stays in the preview. Storage and cookies are per frame and reset when the preview reloads. Markdown, SVG and source views are also available. Open several files from their reply cards or Open project file, then switch or close tabs. Reload reads the latest connected project file.

The composer shows decode speed and reported token totals for the chat, cached input share and reused tokens, and the latest context size and utilization. In Desktop, the local Qwen4 stream requests display-only draft deltas for writing code. The highlighted live view shows up to the last 80 lines or 5,000 characters. The host runs only complete tool calls. The final decode rate uses total decoded tokens divided by total decoder time across rounds, excluding prefill and review pauses. Hover over the reply speed for the final round rate. A dash indicates unavailable data. Counts cover retained replies. Regeneration replaces the previous run.

A finished reply shows its HTML cards below the answer and Activity below the cards. Expand View source for highlighted code or use Open preview for a separate tab. Activity groups reads and searches and includes Thought when the local model emits reasoning. Wizza accepts native tool calls first. A standalone Qwen XML or JSON block is recoverable only for enabled reads, plan updates and publishing an already saved preview. Text embedded in reasoning never authorizes a write, command or MCP operation. Approved HTML saves add a preview card immediately.

After an empty response Wizza retains confirmed results and can continue unfinished steps while new work is being confirmed. A bounded final request uses recorded results without any tools. If that also returns no answer, the card shows verified outcomes and a No final answer label. Stopped is reserved for cancellation.

### Approve for me

In Settings → Tools & integrations, Ask is the default for file changes, folder creation and commands. Smart Auto allows creating new .md, .txt, .csv and .tsv files and folders within the selected workspace. Auto also allows creating and patching supported workspace text files, including code. These preferences apply across local chats. Smart Auto and Auto permit three exact checks without arguments (Get-Date, Get-Host, Get-Location). Other PowerShell commands, Node scripts, MCP connections and MCP tool calls prompt inside Wizza in those modes. Escape declines an open request.

Full Access is an optional fourth mode. It persists across local chats and restarts in this profile and skips individual reviews for enabled tools, including file writes, PowerShell, Node scripts and MCP calls. Commands and server programs run with your Windows account privileges and can access files beyond the project and the network. Tool switches remain in effect. Servers still require a manual Connect click. The chat toolbar shows Full Access while selected. Open it and choose Switch back to Ask to restore per-action prompts for subsequent requests.

### MCP servers

Choose Settings → Tools & integrations → Add server for a local command or Streamable HTTP URL. Import JSON accepts an mcpServers configuration. For example, replace the path below with a trusted local server.

```json
{
  "mcpServers": {
    "local": { "command": "node", "args": ["C:/tools/server.js"] }
  }
}
```

For Streamable HTTP use a `url` field and optional `headers` instead of a command. HTTPS and local HTTP are supported. For stdio use `command` with optional `args` and `env`. Save encrypts the configuration in this profile. Connect manually each session and select tools in Tools. A stdio server runs with your Windows account permissions. Check the server before connecting and review arguments before allowing each call. Removing a server deletes its saved configuration. Run `npm run bundle:mcp` after updating the SDK to refresh the bundled client.

From desktop/electron, run `node --test project.test.cjs mcp.test.cjs approvals.test.cjs recovery.test.cjs model-store.test.cjs` for file checks. `npm test -- --harness-check` uses the separate HarnessTest profile with simulated model streams and real test files. Adding `--chat-check` starts the selected Qwen4 model for live checks and requires free VRAM and port 8090.

Use the additional flag `--stream-check` with the story test to measure incremental source and answer renders and verify the displayed rate against native counters. Run Electron with `. --check-ui --harness-check --chat-check --story-check` to test an original SVG animation, HTML diagnostics and the final reply with Qwen4. This test can use an already loaded local Qwen4 engine on 8090. Only an engine started by the test is stopped. It uses the HarnessTest workspace and Auto for writing test files, with shell and Node execution disabled. A second scenario injects a split XML read and two empty replies before requesting a real final answer. Run `npm run bundle:html` to rebuild the offline HTML checker after dependency updates and keep the licenses for parse5, entities and Acorn with the bundle.

