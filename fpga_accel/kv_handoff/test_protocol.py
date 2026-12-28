import copy
import hashlib
import socket
import struct
import threading
import unittest

from protocol import (MAGIC, MAX_HEADER, KV_BYTES_PER_TOKEN, make_manifest,
                      receive_payload, recv_exact, recv_header, send_header,
                      send_payload, validate_manifest)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.payload = hashlib.shake_256(b"test").digest(KV_BYTES_PER_TOKEN)
        self.nonce = "a" * 32
        self.manifest = make_manifest(self.payload, 1, self.nonce, "b" * 32)

    def test_roundtrip(self):
        left, right = socket.socketpair()
        errors, results = [], []

        def receive():
            try:
                results.append(receive_payload(right, self.nonce))
            except Exception as error:
                errors.append(error)
            finally:
                right.close()

        worker = threading.Thread(target=receive)
        left.settimeout(3)
        right.settimeout(3)
        worker.start()
        try:
            receipt = send_payload(left, self.payload, self.manifest)
            self.assertTrue(receipt["verified"])
        finally:
            left.close()
            worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(results[0]["sha256"], self.manifest["sha256"])

    def test_wrong_nonce(self):
        with self.assertRaises(ValueError):
            validate_manifest(self.manifest, "c" * 32)

    def test_wrong_model(self):
        value = dict(self.manifest, model_sha256="0" * 64)
        with self.assertRaises(ValueError):
            validate_manifest(value, self.nonce)

    def test_bad_dimensions_and_limit(self):
        for change in ({"n_tokens": True}, {"payload_bytes": 1}, {"n_tokens": 0},
                       {"n_tokens": 2048, "payload_bytes": 2048 * KV_BYTES_PER_TOKEN}):
            value = dict(self.manifest, **change)
            with self.assertRaises(ValueError):
                validate_manifest(value, self.nonce)

    def test_bad_digest_and_id(self):
        for change in ({"sha256": "x" * 64}, {"request_id": "../file"}, {"kind": "real_kv"}):
            with self.assertRaises(ValueError):
                validate_manifest(dict(self.manifest, **change), self.nonce)

    def test_truncated_header(self):
        left, right = socket.socketpair()
        try:
            left.sendall(b"RBKV")
            left.shutdown(socket.SHUT_WR)
            with self.assertRaises(EOFError):
                recv_header(right)
        finally:
            left.close()
            right.close()

    def test_oversized_header(self):
        left, right = socket.socketpair()
        try:
            left.sendall(MAGIC + struct.pack("!I", MAX_HEADER + 1))
            with self.assertRaises(ValueError):
                recv_header(right)
        finally:
            left.close()
            right.close()

    def test_truncated_payload(self):
        left, right = socket.socketpair()
        try:
            send_header(left, self.manifest)
            left.sendall(b"short")
            left.shutdown(socket.SHUT_WR)
            with self.assertRaises(EOFError):
                receive_payload(right, self.nonce)
        finally:
            left.close()
            right.close()

    def test_checksum_failure(self):
        left, right = socket.socketpair()
        left.settimeout(3)
        right.settimeout(3)
        try:
            send_header(left, self.manifest)
            left.sendall(bytes(len(self.payload)))
            with self.assertRaises(ValueError):
                receive_payload(right, self.nonce)
        finally:
            left.close()
            right.close()


if __name__ == "__main__":
    unittest.main()
