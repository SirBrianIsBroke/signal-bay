import json
import unittest
from http.client import HTTPConnection
from http.server import HTTPServer
from threading import Thread

from serve_transformer import Decoder, handler_for


class ModelServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), handler_for(Decoder()))
        cls.worker = Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.worker.join()
        cls.server.server_close()

    def post(self, prompt, headers=None):
        client = HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        self.addCleanup(client.close)
        request_headers = {"Content-Type": "application/json", **(headers or {})}
        client.request("POST", "/generate", json.dumps({"prompt": prompt}), request_headers)
        return client.getresponse()

    def test_lesson_prompt(self):
        response = self.post("<start> robot noon repair fore requests")
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader("Cache-Control"), "no-store")
        self.assertIsInstance(json.load(response)["continuation"], str)

    def test_rejects_foreign_origins_and_unsupported_bodies(self):
        self.assertEqual(self.post("robot", {"Origin": "https://other.example"}).status, 403)
        self.assertEqual(self.post("robot", {"Content-Type": "text/plain"}).status, 415)
        self.assertEqual(self.post("robot" * 500).status, 400)
        self.assertEqual(self.post("unknown").status, 400)
