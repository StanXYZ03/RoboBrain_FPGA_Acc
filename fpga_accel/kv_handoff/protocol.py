"""Bounded KV-sized synthetic transport. No model, GPU, DMA or FPGA access."""

import hashlib
import hmac
import json
import re
import struct
import time

MAGIC = b"RBKV0001"
MAX_HEADER = 16 * 1024
MAX_PAYLOAD = 128 * 1024 * 1024
KV_BYTES_PER_TOKEN = 36 * 2 * 8 * 128 * 2
MODEL_SHA = "835b78ff8c298acc358d682d3bf44d620d084a4ccd4c90da07e4e1afba3349eb"


def recv_exact(sock, size):
    result = bytearray()
    while len(result) < size:
        chunk = sock.recv(size - len(result))
        if not chunk:
            raise EOFError("truncated message")
        result.extend(chunk)
    return bytes(result)


def send_header(sock, value):
    data = json.dumps(value, separators=(",", ":")).encode("utf-8")
    if len(data) > MAX_HEADER:
        raise ValueError("header too large")
    sock.sendall(MAGIC + struct.pack("!I", len(data)) + data)


def recv_header(sock):
    if recv_exact(sock, 8) != MAGIC:
        raise ValueError("invalid protocol magic")
    size = struct.unpack("!I", recv_exact(sock, 4))[0]
    if not 0 < size <= MAX_HEADER:
        raise ValueError("invalid header size")
    value = json.loads(recv_exact(sock, size))
    if not isinstance(value, dict):
        raise ValueError("header must be an object")
    return value


def validate_manifest(value, nonce):
    if value.get("schema") != 1 or value.get("kind") != "synthetic_kv_sized_bytes":
        raise ValueError("unsupported payload schema/kind")
    if value.get("model_sha256") != MODEL_SHA:
        raise ValueError("wrong model identity")
    if not isinstance(value.get("nonce"), str) or not hmac.compare_digest(value["nonce"], nonce):
        raise ValueError("wrong experiment nonce")
    tokens, count = value.get("n_tokens"), value.get("payload_bytes")
    if type(tokens) is not int or type(count) is not int:
        raise ValueError("integer counts required")
    if tokens <= 0 or count != tokens * KV_BYTES_PER_TOKEN or not 0 < count <= MAX_PAYLOAD:
        raise ValueError("invalid payload dimensions or byte limit")
    if not isinstance(value.get("sha256"), str) or not re.fullmatch("[0-9a-f]{64}", value["sha256"]):
        raise ValueError("invalid digest")
    if not isinstance(value.get("request_id"), str) or not re.fullmatch("[0-9a-f]{32}", value["request_id"]):
        raise ValueError("invalid request id")
    return count


def make_manifest(payload, tokens, nonce, request_id):
    value = {"schema": 1, "kind": "synthetic_kv_sized_bytes", "model_sha256": MODEL_SHA,
             "n_tokens": tokens, "payload_bytes": len(payload),
             "sha256": hashlib.sha256(payload).hexdigest(), "nonce": nonce,
             "request_id": request_id}
    validate_manifest(value, nonce)
    return value


def receive_payload(sock, nonce):
    start = time.perf_counter_ns()
    manifest = recv_header(sock)
    remaining = validate_manifest(manifest, nonce)
    payload_start = time.perf_counter_ns()
    digest = hashlib.sha256()
    while remaining:
        chunk = sock.recv(min(remaining, 1 << 20))
        if not chunk:
            raise EOFError("truncated payload")
        digest.update(chunk)
        remaining -= len(chunk)
    end = time.perf_counter_ns()
    if not hmac.compare_digest(digest.hexdigest(), manifest["sha256"]):
        raise ValueError("payload SHA256 mismatch")
    receipt = {"request_id": manifest["request_id"], "verified": True,
               "payload_bytes": manifest["payload_bytes"], "sha256": digest.hexdigest(),
               "receive_hash_ms": (end - payload_start) / 1e6,
               "header_payload_hash_ms": (end - start) / 1e6}
    send_header(sock, receipt)
    return receipt


def send_payload(sock, payload, manifest):
    start = time.perf_counter_ns()
    send_header(sock, manifest)
    sock.sendall(payload)
    sent = time.perf_counter_ns()
    receipt = recv_header(sock)
    end = time.perf_counter_ns()
    if receipt.get("request_id") != manifest["request_id"] or receipt.get("verified") is not True:
        raise ValueError("receipt not bound to this request")
    if receipt.get("sha256") != manifest["sha256"] or receipt.get("payload_bytes") != len(payload):
        raise ValueError("receipt digest/size mismatch")
    result = dict(receipt)
    result.update({"send_header_payload_ms": (sent - start) / 1e6,
                   "send_to_verified_ack_ms": (end - start) / 1e6})
    return result
