"""Two interchangeable MCP clients with the same tiny interface:
     list_tools() -> list[dict]      call_tool(name, args) -> (text, is_error)      close()
  RawStdioClient : stdlib only, hand-written JSON-RPC (talks to part_b_raw_jsonrpc_server.py)
  SdkStdioClient : official `mcp` SDK (talks to part_b_mcp_sdk_server.py)"""
from __future__ import annotations
import asyncio
import json
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).parent
PROTOCOL_VERSION = "2024-11-05"


class MCPError(Exception):
    pass


class RawStdioClient:
    def __init__(self, script="part_b_raw_jsonrpc_server.py", verbose=False):
        self.verbose, self._id = verbose, 0
        self.proc = subprocess.Popen([sys.executable, str(ROOT / script)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1, cwd=ROOT)
        # Handshake: initialize request -> response -> notifications/initialized
        self.server_info = self.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION, "capabilities": {},
            "clientInfo": {"name": "raw-client", "version": "0.1.0"}})
        self.notify("notifications/initialized")

    def _write(self, msg):
        if self.verbose:
            print(f"  CLIENT -> SERVER  {json.dumps(msg)[:600]}")
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def notify(self, method, params=None):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._write(msg)

    def request(self, method, params=None):
        self._id += 1
        msg = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            msg["params"] = params
        self._write(msg)
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise MCPError("server closed the connection")
            try:
                resp = json.loads(line)
            except json.JSONDecodeError:
                continue                      # ignore stray non-protocol output
            if resp.get("id") == self._id:
                break
        if self.verbose:
            print(f"  SERVER -> CLIENT  {json.dumps(resp)[:600]}")
        if "error" in resp:
            raise MCPError(f"JSON-RPC error {resp['error']['code']}: {resp['error']['message']}")
        return resp["result"]

    def list_tools(self):
        return self.request("tools/list")["tools"]

    def call_tool(self, name, arguments):
        res = self.request("tools/call", {"name": name, "arguments": arguments})
        text = "".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
        return text, bool(res.get("isError"))

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


class SdkStdioClient:
    """Wraps the async MCP SDK client behind a synchronous interface so the ReAct loop stays simple.
    One long-lived task owns the stdio session (anyio requires enter/exit in the same task)."""

    def __init__(self, script="part_b_mcp_sdk_server.py"):
        self.script = str(ROOT / script)
        self.loop = asyncio.new_event_loop()
        self._ready, self._err, self.session = threading.Event(), None, None
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        asyncio.run_coroutine_threadsafe(self._main(), self.loop)
        if not self._ready.wait(timeout=120) or self._err:
            raise MCPError(f"could not start SDK server: {self._err}")

    async def _main(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        self._stop = asyncio.Event()
        try:
            params = StdioServerParameters(command=sys.executable, args=[self.script], cwd=str(ROOT))
            async with stdio_client(params) as (r, w):
                async with ClientSession(r, w) as session:
                    init = await session.initialize()
                    self.server_info = {
                        "protocolVersion": init.protocolVersion,
                        "capabilities": init.capabilities.model_dump(),
                        "serverInfo": init.serverInfo.model_dump(),
                    }
                    self.session = session
                    self._ready.set()
                    await self._stop.wait()
        except Exception as e:  # noqa: BLE001
            self._err = e
            self._ready.set()

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result()

    def list_tools(self):
        res = self._run(self.session.list_tools())
        return [{"name": t.name, "description": t.description, "inputSchema": t.inputSchema} for t in res.tools]

    def call_tool(self, name, arguments):
        res = self._run(self.session.call_tool(name, arguments))
        text = "".join(c.text for c in res.content if getattr(c, "type", "") == "text")
        return text, bool(res.isError)

    def close(self):
        self.loop.call_soon_threadsafe(self._stop.set)
        self.thread.join(timeout=5)


def make_client(kind="raw", verbose=False):
    return SdkStdioClient() if kind == "sdk" else RawStdioClient(verbose=verbose)
