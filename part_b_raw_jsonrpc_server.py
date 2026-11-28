"""PART B (items 6-7): a hand-written MCP server speaking raw JSON-RPC 2.0 over stdio.
One JSON message per line on stdin/stdout. Logs go to stderr (stdout is the protocol channel!)."""
import json
import sys
import tools

PROTOCOL_VERSION = "2024-11-05"


def log(*a):
    print("[raw-server]", *a, file=sys.stderr, flush=True)


def ok(id_, result):
    return {"jsonrpc": "2.0", "id": id_, "result": result}


def err(id_, code, message):
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def handle(msg: dict):
    method, id_, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
    if id_ is None:                       # notification: no response allowed
        log("notification:", method)
        return None
    if method == "initialize":            # handshake step 1: negotiate version + capabilities
        return ok(id_, {"protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": "wandering-kettle-raw", "version": "0.1.0"}})
    if method == "ping":
        return ok(id_, {})
    if method == "tools/list":            # discovery: what can I call, and with which arguments?
        return ok(id_, {"tools": tools.TOOL_SPECS})
    if method == "tools/call":            # invocation: run one tool
        name, args = params.get("name"), params.get("arguments") or {}
        if name not in tools.DISPATCH:
            return err(id_, -32602, f"Unknown tool: {name}")        # protocol-level error
        try:
            text = tools.DISPATCH[name](**args)
            return ok(id_, {"content": [{"type": "text", "text": text}], "isError": False})
        except Exception as e:            # tool-level error: reported INSIDE a normal result
            return ok(id_, {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True})
    return err(id_, -32601, f"Method not found: {method}")


def main():
    log("warming up search index ...")
    from rag import get_store
    get_store("chunked")
    log("ready")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            resp = err(None, -32700, "Parse error")
        else:
            resp = handle(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
