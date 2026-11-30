"""Tool listing, strict schemas and structured error shaping through the in-memory MCP client."""

from __future__ import annotations

import json
import unittest

from mcp_testkit import McpCase, run_session

from s2r_mcp import errors
from s2r_mcp.registry import all_tools

EXPECTED_TOOLS = {
    "list_scenes", "get_scene", "create_scene", "delete_scene", "set_table", "add_camera", "move_camera",
    "place_arm", "remove_arm", "create_object", "import_mesh", "list_objects", "get_object", "update_object",
    "delete_object", "place_object", "object_info", "check_object", "check_scene",
    "preview_scene", "preview_object", "cad_object",
    "list_tasks", "get_task", "validate_task", "dry_run_task",
    "start_generation", "job_status", "list_jobs", "cancel_job", "job_logs", "list_datasets", "dataset_summary",
}


class ListToolsTest(McpCase):
    def test_lists_all_tools_with_json_schemas(self):
        async def body(s):
            return (await s.raw.list_tools()).tools

        tools = run_session(body)
        self.assertEqual({t.name for t in tools}, EXPECTED_TOOLS)
        for tool in tools:
            with self.subTest(tool=tool.name):
                self.assertEqual(tool.inputSchema["type"], "object")
                self.assertIs(tool.inputSchema.get("additionalProperties"), False)
                self.assertIsNotNone(tool.outputSchema)
                self.assertTrue(tool.description)

    def test_every_model_forbids_extra_fields(self):
        for tool in all_tools():
            for model in (tool.input_model, tool.output_model):
                with self.subTest(tool=tool.name, model=model.__name__):
                    self.assertEqual(model.model_config.get("extra"), "forbid")


class SchemaErrorTest(McpCase):
    def _call(self, tool_name, /, **args):
        async def body(s):
            return await s.call(tool_name, **args)

        return run_session(body)

    def assertSchemaError(self, result, field):
        is_error, data = result
        self.assertTrue(is_error)
        err = data["error"]
        self.assertEqual(err["code"], errors.SCHEMA_ERROR)
        self.assertIn(field, err["message"])
        self.assertIn(field, [e["path"] for e in err["details"]["errors"]])
        blob = json.dumps(data)
        for word in ("Traceback", 'File "', "pydantic_core"):
            self.assertNotIn(word, blob)

    def test_unknown_field(self):
        self.assertSchemaError(self._call("get_scene", name="x", bogus=1), "bogus")

    def test_missing_field(self):
        self.assertSchemaError(self._call("get_scene"), "name")

    def test_wrong_type(self):
        self.assertSchemaError(self._call("set_table", scene="x", height_m="tall"), "height_m")

    def test_bad_pattern(self):
        self.assertSchemaError(self._call("get_scene", name="Bad Name!"), "name")

    def test_nested_path(self):
        result = self._call("create_object", id="a", kind="primitive", shape={"type": "ball"})
        self.assertSchemaError(result, "shape.type")

    def test_wrong_vector_length(self):
        self.assertSchemaError(self._call("set_table", scene="x", size_m=[1.0]), "size_m")

    def test_kind_section_mismatch(self):
        is_error, data = self._call("create_object", id="a", kind="revolve",
                                    shape={"type": "box", "size": [1, 1, 1]})
        self.assertTrue(is_error)
        self.assertEqual(data["error"]["code"], errors.SCHEMA_ERROR)

    def test_unknown_tool_is_not_found(self):
        is_error, data = self._call("fly_to_moon")
        self.assertTrue(is_error)
        self.assertEqual(data["error"]["code"], errors.NOT_FOUND)

    def test_not_found_has_code_message_details(self):
        is_error, data = self._call("get_scene", name="nope")
        self.assertTrue(is_error)
        self.assertEqual(set(data["error"]), {"code", "message", "details"})
        self.assertEqual(data["error"]["code"], errors.NOT_FOUND)


class ErrorHierarchyTest(unittest.TestCase):
    def test_codes_are_stable(self):
        self.assertEqual(errors.ERROR_CODES, ("schema_error", "not_found", "already_exists", "validation_failed",
                                              "check_failed", "sim_unavailable", "job_error", "internal_error"))
        classes = (errors.SchemaError, errors.NotFound, errors.AlreadyExists, errors.ValidationFailed,
                   errors.CheckFailed, errors.SimUnavailable, errors.JobError, errors.InternalError)
        self.assertEqual(tuple(c.code for c in classes), errors.ERROR_CODES)
        for cls in classes:
            self.assertTrue(issubclass(cls, errors.ToolError))

    def test_to_dict(self):
        err = errors.NotFound("gone", {"id": 1})
        self.assertEqual(err.to_dict(), {"code": "not_found", "message": "gone", "details": {"id": 1}})


if __name__ == "__main__":
    unittest.main()
