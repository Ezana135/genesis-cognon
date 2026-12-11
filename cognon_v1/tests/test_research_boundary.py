"""Public-source boundary tests; transports are mocked or local socket pairs.

No test contacts a real public website or the user's Mac.
"""
from __future__ import annotations

import hashlib
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from cognon_v1.core import research_broker as rb
from cognon_v1.core.resources import ResourceSupervisor


class Response:
    def __init__(self, body=b"A public source.", *, status=200, headers=None, unknown_length=False):
        self.body, self.offset, self.status = body, 0, status
        self.headers = Message()
        self.headers["Content-Type"] = "text/plain; charset=utf-8"
        for key, value in (headers or {}).items():
            if key in self.headers:
                del self.headers[key]
            self.headers[key] = value
        self.length = None if unknown_length else len(body)
        if not unknown_length and "Content-Length" not in self.headers:
            self.headers["Content-Length"] = str(len(body))

    def getheader(self, name):
        return self.headers.get(name)

    def read1(self, count):
        chunk = self.body[self.offset:self.offset + count]
        self.offset += len(chunk)
        if self.length is not None:
            self.length -= len(chunk)
        return chunk


class ResearchBoundaryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.fixtures = patch.object(rb, "FIXTURES", Path(self.temp.name))
        self.fixtures.start()
        self.resources = ResourceSupervisor(core_rss_mib=4096)
        self.broker = rb.ResearchBroker(self.resources, allow_network=True)
        self.connections = []

    def tearDown(self):
        self.fixtures.stop()
        self.temp.cleanup()

    def fetch(self, responses, url="https://source.example/article"):
        queued = iter(responses)
        def connection(target, address, deadline):
            conn = MagicMock()
            conn.target, conn.address = target, address
            conn.getresponse.return_value = next(queued)
            self.connections.append(conn)
            return conn
        with patch.object(rb, "_resolve", return_value=[(socket.AF_INET, ("93.184.216.34", 443))]), \
             patch.object(rb, "_PinnedConnection", side_effect=connection):
            return self.broker.retrieve(url)

    def test_fixture_remains_explicit_and_default_network_is_off(self):
        (Path(self.temp.name) / "fixture_question.json").write_text(json.dumps({
            "title": "Local fixture", "text": "A supplied example.", "url": "https://example.com"}))
        with patch.object(rb.socket, "getaddrinfo") as dns:
            fixture = rb.ResearchBroker(self.resources).retrieve("fixture question")
            disabled = rb.ResearchBroker(self.resources).retrieve("https://example.com")
        self.assertEqual(fixture["mode"], "fixture")
        self.assertEqual(disabled["status"], "blocked")
        dns.assert_not_called()
        self.assertEqual(self.resources.network_bytes, 0)

    def test_private_local_and_credential_urls_are_rejected_before_dns(self):
        urls = ["http://127.0.0.1", "http://[::1]", "http://[::ffff:127.0.0.1]",
                "http://169.254.169.254/metadata", "http://10.0.0.5", "http://100.64.0.1",
                "http://224.0.0.1", "http://localhost.", "http://machine.local", "http://host.internal",
                "http://user:secret@example.com", "file:///etc/passwd", "ftp://example.com",
                "https://example.com:0", "https://example.com/\r\nX:1", "http://[fe80::1%25en0]"]
        with patch.object(rb.socket, "getaddrinfo") as dns:
            for url in urls:
                with self.subTest(url=url):
                    self.assertIn(self.broker.retrieve(url)["status"], ("blocked", "error"))
        dns.assert_not_called()

    def test_every_dns_answer_is_checked(self):
        answers = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
                   (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]
        with patch.object(rb.socket, "getaddrinfo", return_value=answers), \
             patch.object(rb, "_PinnedConnection") as connection:
            result = self.broker.retrieve("https://source.example")
        self.assertEqual(result["status"], "blocked")
        self.assertIn("DNS", result["reason"])
        connection.assert_not_called()

    def test_direct_transport_pins_address_and_verifies_original_tls_host(self):
        raw_socket, tls_socket, context = MagicMock(), MagicMock(), MagicMock()
        context.wrap_socket.return_value = tls_socket
        target = rb._target("https://source.example:8443/a")
        with patch.object(rb.socket, "socket", return_value=raw_socket), \
             patch.object(rb.ssl, "create_default_context", return_value=context), \
             patch.object(rb.socket, "getaddrinfo") as dns:
            connection = rb._PinnedConnection(target, (socket.AF_INET, ("93.184.216.34", 8443)), time.monotonic() + 1)
            connection.connect()
            connection.abort()
        raw_socket.connect.assert_called_once_with(("93.184.216.34", 8443))
        context.wrap_socket.assert_called_once_with(raw_socket, server_hostname="source.example", do_handshake_on_connect=False)
        tls_socket.do_handshake.assert_called_once()
        tls_socket.shutdown.assert_called_once_with(socket.SHUT_RDWR)
        dns.assert_not_called()

    def test_html_is_extracted_not_executed_and_provenance_is_exact(self):
        body = (b"<html><head><title>Example source</title><style>bad-css</style></head>"
                b"<body><p>Glass transmits light.</p><script>bad-script</script>"
                b"<template>hidden-template</template><p>Source claim only.</p></body></html>")
        result = self.fetch([Response(body, headers={"Content-Type": "text/html; charset=utf-8"})])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["mode"], "public_url")
        self.assertEqual(result["record"]["title"], "Example source")
        self.assertEqual(result["record"]["extracted_text"], "Glass transmits light. Source claim only.")
        self.assertEqual(result["record"]["content_hash"], hashlib.sha256(body).hexdigest())
        self.assertEqual(result["record"]["claim_type"], "source_reported_claim")
        self.assertEqual(self.resources.network_bytes, len(body))
        args = self.connections[0].request.call_args
        self.assertEqual(args.args, ("GET", "/article"))
        self.assertEqual(args.kwargs["headers"]["Host"], "source.example")
        self.connections[0].close.assert_called_once()

    def test_redirect_cannot_cross_to_private_address(self):
        result = self.fetch([Response(status=302, headers={"Location": "http://127.0.0.1/private"})])
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(len(self.connections), 1)
        self.connections[0].close.assert_called_once()

    def test_public_redirect_revalidates_dns_and_has_limit(self):
        redirects = [Response(status=302, headers={"Location": "/another"}) for _ in range(4)]
        result = self.fetch(redirects)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(len(self.connections), 4)
        self.assertIn("three-redirect", result["reason"])
        self.connections.clear()
        result = self.fetch([Response(status=302, headers={"Location": "https://other.example/final"}), Response()])
        self.assertEqual(result["record"]["url"], "https://other.example/final")
        self.assertEqual(self.connections[1].target.host, "other.example")

    def test_only_supported_uncompressed_types_are_accepted(self):
        for headers in ({"Content-Type": "application/octet-stream"}, {"Content-Encoding": "gzip"}):
            with self.subTest(headers=headers):
                response = Response(headers=headers)
                self.assertEqual(self.fetch([response])["status"], "blocked")
                self.assertEqual(response.offset, 0)

    def test_size_and_session_network_limits_reject_before_large_allocation(self):
        self.resources.network_budget = 8
        response = Response(b"too much content")
        self.assertEqual(self.fetch([response])["status"], "blocked")
        self.assertEqual(response.offset, 0)
        unknown = Response(b"1234567890", unknown_length=True)
        self.assertEqual(self.fetch([unknown])["status"], "blocked")
        self.assertEqual(unknown.offset, 8)
        self.assertEqual(self.resources.network_bytes, 8)
        with patch.object(rb, "_resolve") as dns:
            self.assertEqual(self.broker.retrieve("https://source.example")["status"], "blocked")
        dns.assert_not_called()

    def test_incomplete_body_is_not_saved_as_a_success(self):
        result = self.fetch([Response(b"abc", headers={"Content-Length": "10"})])
        self.assertEqual(result["status"], "error")
        self.assertEqual(self.broker.sources, [])

    def test_dns_wait_is_bounded_and_cannot_initiate_late_fetch(self):
        released = threading.Event()
        self.resources.max_action_s = .03
        def slow_dns(*args, **kwargs):
            released.wait(.5)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        try:
            with patch.object(rb.socket, "getaddrinfo", side_effect=slow_dns), \
                 patch.object(rb, "_PinnedConnection") as connection:
                start = time.monotonic()
                result = self.broker.retrieve("https://source.example")
                elapsed = time.monotonic() - start
                connection.assert_not_called()
        finally:
            released.set()
        self.assertEqual(result["status"], "error")
        self.assertLess(elapsed, .25)
        self.assertIn("deadline", result["reason"])

    def test_total_deadline_interrupts_close_delimited_socket_read(self):
        client, server = socket.socketpair()
        done = threading.Event()
        self.resources.max_action_s = .05
        def provide_partial_response():
            try:
                server.recv(4096)
                server.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\na")
                done.wait(.5)
            finally:
                server.close()
        def local_connect(connection):
            connection.sock = client
            connection._transport = client
        worker = threading.Thread(target=provide_partial_response, daemon=True)
        worker.start()
        try:
            with patch.object(rb, "_resolve", return_value=[(socket.AF_INET, ("93.184.216.34", 443))]), \
                 patch.object(rb._PinnedConnection, "connect", local_connect):
                start = time.monotonic()
                result = self.broker.retrieve("http://source.example")
                elapsed = time.monotonic() - start
        finally:
            done.set()
            client.close()
            worker.join(timeout=.5)
        self.assertEqual(result["status"], "error")
        self.assertLess(elapsed, .3)
        self.assertEqual(self.broker.sources, [])


if __name__ == "__main__":
    unittest.main()
