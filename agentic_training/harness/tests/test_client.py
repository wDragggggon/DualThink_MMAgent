from __future__ import annotations

import json
import unittest

from agentic_training.harness.client import OpenAICompatibleClient


class _Response:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self) -> bytes:
        return json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode()


class _Opener:
    def __init__(self) -> None:
        self.payload = {}

    def open(self, request, timeout):
        self.payload = json.loads(request.data.decode("utf-8"))
        return _Response()


class OpenAICompatibleClientTest(unittest.TestCase):
    def test_optional_json_schema_is_sent_as_strict_response_format(self) -> None:
        client = OpenAICompatibleClient("http://127.0.0.1:1/v1", "model")
        opener = _Opener()
        client.opener = opener
        schema = {"type": "object", "required": ["action"]}

        response = client.complete(
            [{"role": "user", "content": "next"}],
            temperature=0.1,
            top_p=0.9,
            max_tokens=128,
            json_schema=schema,
        )

        self.assertEqual(response, "{}")
        self.assertEqual(opener.payload["response_format"]["type"], "json_schema")
        self.assertEqual(opener.payload["response_format"]["json_schema"]["schema"], schema)
        self.assertTrue(opener.payload["response_format"]["json_schema"]["strict"])


if __name__ == "__main__":
    unittest.main()
