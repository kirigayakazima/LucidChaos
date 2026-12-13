// colab_mcp_cli.mjs — 零依赖 stdio MCP 客户端: 调起 colab-train 插件服务端并执行 tools/list 或 tools/call
// 用法: node colab_mcp_cli.mjs list
//       node colab_mcp_cli.mjs <toolName> '<json-arguments>'
import { spawn } from 'node:child_process';

const SERVER = 'C:/Users/xuaner/.gemini/config/plugins/colab-train/tools/colab-mcp-server.mjs';
const ENV = {
  ...process.env,
  COLAB_PROJECT: process.env.COLAB_PROJECT || 'agy-colab-train-kazima',
  GCLOUD_CMD:
    process.env.GCLOUD_CMD ||
    'C:\\Program Files (x86)\\Google\\Cloud SDK\\google-cloud-sdk\\bin\\gcloud.cmd',
};

const args = process.argv.slice(2);
if (!args.length) {
  console.error('usage: node colab_mcp_cli.mjs list | <tool> <json-args>');
  process.exit(2);
}
const mode = args[0];
let payload = {};
if (mode !== 'list') {
  if (!args[1]) {
    console.error('tool call requires json arguments');
    process.exit(2);
  }
  payload = JSON.parse(args[1]);
}

const child = spawn(process.execPath, [SERVER], { env: ENV, stdio: ['pipe', 'pipe', 'inherit'] });
let buf = '';
let nextId = 1;
const pending = new Map();
child.stdout.on('data', (d) => {
  buf += d.toString('utf8');
  let i;
  while ((i = buf.indexOf('\n')) >= 0) {
    const line = buf.slice(0, i);
    buf = buf.slice(i + 1);
    if (!line.trim()) continue;
    let msg;
    try {
      msg = JSON.parse(line);
    } catch {
      continue;
    }
    if (msg.id !== undefined && pending.has(msg.id)) {
      pending.get(msg.id)(msg);
      pending.delete(msg.id);
    }
  }
});
function rpc(method, params) {
  return new Promise((resolve) => {
    const id = nextId++;
    pending.set(id, resolve);
    child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n');
  });
}

(async () => {
  const init = await rpc('initialize', {
    protocolVersion: '2024-11-05',
    capabilities: {},
    clientInfo: { name: 'dsh-cli', version: '1.0' },
  });
  child.stdin.write(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }) + '\n');
  if (mode === 'list') {
    const r = await rpc('tools/list', {});
    const tools = r.result?.tools ?? r.error ?? r;
    for (const t of tools) {
      console.log(`## ${t.name}`);
      console.log(JSON.stringify(t.inputSchema ?? {}, null, 2));
    }
  } else {
    const r = await rpc('tools/call', { name: mode, arguments: payload });
    console.log(JSON.stringify(r, null, 2));
  }
  child.stdin.end();
  child.kill();
  process.exit(0);
})().catch((e) => {
  console.error('CLI error:', e.message);
  child.kill();
  process.exit(1);
});