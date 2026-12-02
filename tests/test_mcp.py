import unittest

import tools
from part_b_raw_jsonrpc_server import handle
from tool_contracts import validate_arguments


class McpValidationTests(unittest.TestCase):
    def test_shared_contract_accepts_valid_tool_arguments(self):
        spec = next(
            item for item in tools.TOOL_SPECS
            if item["name"] == "search_cafe_docs"
        )
        self.assertEqual(
            validate_arguments(spec, {"query": "Sunday opening hours", "top_k": 3}),
            [],
        )

    def test_shared_contract_rejects_missing_unknown_and_wrongly_typed_arguments(self):
        spec = next(
            item for item in tools.TOOL_SPECS
            if item["name"] == "search_cafe_docs"
        )
        errors = validate_arguments(
            spec,
            {"top_k": True, "extra": "value"},
        )
        self.assertEqual(len(errors), 3)
        self.assertTrue(any("missing required argument 'query'" in error for error in errors))
        self.assertTrue(any("unknown argument 'extra'" in error for error in errors))
        self.assertTrue(any("should be integer" in error for error in errors))

    def test_raw_server_completes_initialize_handshake(self):
        response = handle({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}},
        })
        self.assertEqual(response["result"]["protocolVersion"], "2024-11-05")
        self.assertIn("tools", response["result"]["capabilities"])

    def test_raw_server_reports_invalid_tool_arguments_as_tool_errors(self):
        response = handle({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "search_cafe_docs",
                "arguments": {"query": 10},
            },
        })
        self.assertTrue(response["result"]["isError"])
        self.assertIn("should be string", response["result"]["content"][0]["text"])

    def test_raw_server_rejects_non_string_tool_names(self):
        response = handle({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": [], "arguments": {}},
        })
        self.assertEqual(response["error"]["code"], -32602)

    def test_raw_server_handles_notifications_and_invalid_requests(self):
        self.assertIsNone(handle({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }))
        self.assertEqual(handle([])["error"]["code"], -32600)
        self.assertEqual(
            handle({"jsonrpc": "2.0", "id": 3, "method": "missing"})["error"]["code"],
            -32601,
        )


if __name__ == "__main__":
    unittest.main()
