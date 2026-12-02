"""Shared JSON-schema argument checks used by MCP servers and LLM callers."""

TYPE_MAP = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}


def validate_arguments(spec: dict, args) -> list[str]:
    """Check required keys, unknown keys, and primitive JSON value types."""
    if not isinstance(args, dict):
        return [f'"arguments" must be a JSON object, got {type(args).__name__}']

    schema = spec.get("inputSchema", {})
    properties = schema.get("properties", {})
    errors = []
    for key in schema.get("required", []):
        if key not in args:
            errors.append(f"missing required argument '{key}'")
    for key, value in args.items():
        if key not in properties:
            errors.append(f"unknown argument '{key}' (allowed: {sorted(properties)})")
            continue
        expected = properties[key].get("type")
        python_type = TYPE_MAP.get(expected)
        if python_type and (
            not isinstance(value, python_type)
            or (expected in ("integer", "number") and isinstance(value, bool))
        ):
            errors.append(
                f"argument '{key}' should be {expected}, got {type(value).__name__}"
            )
    return errors
