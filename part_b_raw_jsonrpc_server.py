"""PART B (items 6-7): a hand-written MCP server speaking raw JSON-RPC 2.0 over stdio.
One JSON message per line on stdin/stdout. Logs go to stderr (stdout is the protocol channel!)."""
import json
import sys
import tools
from tool_contracts import validate_arguments

PROTOCOL_VERSION = "2024-11-05"


def log(*a):
    print("[raw-server]", *a, file=sys.stderr, flush=True)


def ok(id_, result):
    return {"jsonrpc": "2.0", "id": id_, "result": result}


def err(id_, code, message):
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def handle(msg: dict):
    if not isinstance(msg, dict):
        return err(None, -32600, "Invalid Request")
    method = msg.get("method")
    has_id = "id" in msg
    id_ = msg.get("id")
    if msg.get("jsonrpc") != "2.0" or not isinstance(method, str):
        return err(id_ if has_id else None, -32600, "Invalid Request")
    if has_id and (
        isinstance(id_, bool)
        or (id_ is not None and not isinstance(id_, (str, int, float)))
    ):
        return err(None, -32600, "Invalid Request")
    if not has_id:                        # notification: no response allowed
        log("notification:", method)
        return None
    params = msg.get("params", {})
    if not isinstance(params, dict):
        return err(id_, -32602, "Invalid params: params must be an object")
    if method == "initialize":            # handshake step 1: negotiate version + capabilities
        return ok(id_, {"protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": "wandering-kettle-raw", "version": "0.1.0"}})
    if method == "ping":
        return ok(id_, {})
    if method == "tools/list":            # discovery: what can I call, and with which arguments?
        return ok(id_, {"tools": tools.TOOL_SPECS})
    if method == "tools/call":            # invocation: run one tool
        name, args = params.get("name"), params.get("arguments", {})
        if not isinstance(name, str):
            return err(id_, -32602, "Invalid params: tool name must be a string")
        if name not in tools.DISPATCH:
            return err(id_, -32602, f"Unknown tool: {name}")        # protocol-level error
        spec = next(spec for spec in tools.TOOL_SPECS if spec["name"] == name)
        if validation_errors := validate_arguments(spec, args):
            message = "; ".join(validation_errors)
            return ok(id_, {"content": [{"type": "text", "text": message}], "isError": True})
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
