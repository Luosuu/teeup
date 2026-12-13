"""Regression checks for Luosuu/teeup. Run with Python 3 on Linux after
cargo build --locked --bin teeup. Pass the binary path as the first argument.
Failures indicate unmet behavior. All sessions and provider calls are isolated.
"""
import http.client
import http.server
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

CLI = str(Path(sys.argv.pop(1)).resolve())
HOST = "127.0.0.1"
CLOUD = ("up", "--cloud", "gcp", "--name", "sample", "--listen", "127.0.0.1:0", "--expected-measurement", "fixture")


def unused_port():
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


def request(port, path):
    conn = http.client.HTTPConnection(HOST, port, timeout=2)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


class Lifecycle(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.record = self.root / ".teeup/sessions/sample.json"
        # Only the stub is on PATH. The binary inherits no cloud credentials.
        self.opts = dict(cwd=tmp.name, env={"HOME": tmp.name, "PATH": tmp.name,
                         "CLOUDSDK_CORE_PROJECT": "original", "NO_PROXY": "*"},
                         stderr=subprocess.STDOUT, text=True)
        stub = self.root / "gcloud"
        stub.write_text("""#!/bin/sh
echo "$*" >> calls
case "$3" in
  create)
    for opt in "$@"; do
        case "$opt" in --labels=teeup-session=*) echo "${opt##*=}" > label ;; esac
    done
    if [ -f lost-response ]; then exit 1; fi
    if [ -f missing-ip ]; then echo '[{"id":"123"}]'; exit 0; fi
    if [ -f hold ]; then
        echo started > creating
        while [ -f hold ]; do /bin/sleep 0.05; done
    fi
    echo '[{"id":"123","networkInterfaces":[{"accessConfigs":[{"natIP":"127.0.0.1"}]}]}]' ;;
  delete) if [ -f fail-delete ]; then echo 'simulated delete failure' >&2; exit 1; fi ;;
  describe)
    if [ -f lost-response ]; then
        read -r label < label
        printf '{"id":"123","labels":{"teeup-session":"%s"}}' "$label"
        exit 0
    fi
    if [ -f replaced ]; then echo '{"id":"456"}'; exit 0; fi
    echo '{"id":"123","status":"RUNNING"}' ;;
esac
""")
        stub.chmod(0o700)

    def run_cli(self, *args):
        return subprocess.run([CLI, *args], stdout=subprocess.PIPE, timeout=10, **self.opts)

    def launch(self, *args):
        log = (self.root / "output").open("w")
        self.addCleanup(log.close)
        proc = subprocess.Popen([CLI, *args], stdout=log, **self.opts)
        self.addCleanup(stop, proc)
        return proc

    def wait_until(self, proc, predicate):
        for _ in range(100):
            if proc.poll() is not None:
                break
            if predicate():
                return
            time.sleep(0.05)
        self.fail((self.root / "output").read_text())

    def local(self, *args):
        port = unused_port()
        proc = self.launch("up", "--cloud", "local", "--name", "sample",
                           "--listen", f"{HOST}:{port}", *args)
        self.wait_until(proc, lambda: "is READY" in (self.root / "output").read_text())
        return proc, port

    def simulated_gcp(self):
        # Reserve the port without listening, so readiness cannot hit another service.
        reserved = socket.socket()
        self.addCleanup(reserved.close)
        try:
            reserved.bind((HOST, 9000))
        except OSError:
            self.skipTest("loopback port 9000 is occupied")

    def test_idle_control(self):
        proc, port = self.local("--idle-timeout", "1s")
        self.assertEqual(request(port, "/v1/models")[0], 200)
        self.assertEqual(proc.wait(6), 0)
        self.assertFalse(self.record.exists())

    def test_down_from_second_terminal(self):
        proc, port = self.local("--idle-timeout", "0")
        result = self.run_cli("down", "sample")
        self.assertEqual(result.returncode, 0, result.stdout)
        try:
            proc.wait(2)
        except subprocess.TimeoutExpired:
            self.fail(f"{result.stdout.strip()} but /v1/models returned {request(port, '/v1/models')[0]}")
        self.assertFalse(self.record.exists())

    def test_unreachable_engine(self):
        with socket.socket() as reserved:
            reserved.bind((HOST, 0))
            url = f"http://{HOST}:{reserved.getsockname()[1]}"
            port = unused_port()
            proc = self.launch("up", "--cloud", "local", "--name", "sample",
                               "--listen", f"{HOST}:{port}", "--local-upstream", url,
                               "--ready-timeout-secs", "1")
            try:
                proc.wait(3)
            except subprocess.TimeoutExpired:
                self.assertNotIn("is READY", (self.root / "output").read_text(),
                                 f"Advertised READY, /v1/models returned {request(port, '/v1/models')[0]}")
            else:
                self.assertNotEqual(proc.returncode, 0)

    def test_cancel_quiet_stream(self):
        release = threading.Event()

        class Quiet(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"object":"list","data":[{"id":"Qwen/Qwen3-32B","object":"model"}]}')

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"data: first\n\n")
                self.wfile.flush()
                release.wait(15)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer((HOST, 0), Quiet)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(release.set)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        proc, port = self.local("--local-upstream", f"http://{HOST}:{server.server_port}",
                                "--idle-timeout", "2s")
        conn = http.client.HTTPConnection(HOST, port, timeout=2)
        body = json.dumps({"model": "Qwen/Qwen3-32B", "stream": True,
                           "messages": [{"role": "user", "content": "test"}]})
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        with conn.getresponse() as resp:
            self.assertEqual(resp.readline(), b"data: first\n")
        conn.close()
        try:
            proc.wait(6)
        except subprocess.TimeoutExpired:
            status = json.loads(request(port, "/_teeup/status")[1])
            self.fail(f"Still active after disconnect. In flight = {status['in_flight_requests']}, idle seconds = {status['idle_seconds']}")

    def test_failed_rollback_is_retryable(self):
        self.simulated_gcp()
        (self.root / "fail-delete").touch()
        result = self.run_cli(*CLOUD, "--ready-timeout-secs", "0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("instances delete", (self.root / "calls").read_text())
        self.assertTrue(self.record.exists(), "Session lost after simulated delete failure")
        (self.root / "fail-delete").unlink()
        self.assertEqual(self.run_cli("down", "sample").returncode, 0)
        self.assertFalse(self.record.exists())

    def test_missing_ip_failed_delete(self):
        self.simulated_gcp()
        (self.root / "missing-ip").touch()
        (self.root / "fail-delete").touch()
        result = self.run_cli(*CLOUD)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("instances delete", (self.root / "calls").read_text())
        self.assertNotIn("deleted instance", result.stdout)
        self.assertTrue(self.record.exists())

    def test_dry_run_keeps_active_session_files(self):
        self.simulated_gcp()
        result = self.run_cli(*CLOUD, "--detach", "--model", "test/original")
        self.assertEqual(result.returncode, 0, result.stdout)
        startup = self.root / ".teeup/workdirs/sample/startup-script.sh"
        original = startup.read_bytes()
        self.run_cli(*CLOUD, "--dry-run", "--model", "test/preview")
        self.assertTrue(startup.read_bytes() == original, "Preview overwrote active startup script")

    def test_local_digest_requires_source(self):
        digest = "sha256:" + "a" * 64
        result = self.run_cli("up", "--cloud", "local", "--name", "sample",
                              "--listen", f"{HOST}:0", "--idle-timeout", "1s",
                              "--expected-model-digest", digest)
        self.assertNotEqual(result.returncode, 0, "Expected digest accepted without a model source")

    def test_termination_during_readiness(self):
        self.simulated_gcp()
        proc = self.launch(*CLOUD, "--ready-timeout-secs", "30")
        self.wait_until(proc, self.record.exists)
        time.sleep(0.25)
        proc.terminate()
        proc.wait(5)
        self.assertIn("instances delete", (self.root / "calls").read_text())

    def test_project_switch(self):
        self.simulated_gcp()
        result = self.run_cli(*CLOUD, "--detach")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.opts["env"]["CLOUDSDK_CORE_PROJECT"] = "different"
        result = self.run_cli("down", "sample")
        deletions = [s for s in (self.root / "calls").read_text().splitlines()
                     if "instances delete" in s]
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(len(deletions), 1)
        self.assertIn("--project=original", deletions[0])
        self.assertTrue(all("--project=original" in line for line in
                            (self.root / "calls").read_text().splitlines()))

    def test_replacement_vm_is_not_deleted(self):
        self.simulated_gcp()
        result = self.run_cli(*CLOUD, "--detach")
        self.assertEqual(result.returncode, 0, result.stdout)
        (self.root / "replaced").touch()
        result = self.run_cli("down", "sample")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("identity mismatch", result.stdout)
        self.assertNotIn("instances delete", (self.root / "calls").read_text())
        self.assertTrue(self.record.exists())

    def test_interrupt_while_creating(self):
        self.simulated_gcp()
        hold = self.root / "hold"
        hold.touch()
        proc = self.launch(*CLOUD, "--detach")
        try:
            self.wait_until(proc, (self.root / "creating").exists)
            self.assertTrue(self.record.exists())
            proc.terminate()
            time.sleep(0.2)
            self.assertIsNone(proc.poll())
        finally:
            hold.unlink()
        self.assertNotEqual(proc.wait(5), 0)
        self.assertIn("instances delete", (self.root / "calls").read_text())
        self.assertFalse(self.record.exists())

    def test_lost_create_response_recovers_by_label(self):
        self.simulated_gcp()
        (self.root / "lost-response").touch()
        result = self.run_cli(*CLOUD, "--detach")
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue((self.root / "label").read_text().strip())
        self.assertIn("instances delete", (self.root / "calls").read_text())
        self.assertFalse(self.record.exists())

    def test_new_sessions_have_optional_gcp_deadline(self):
        self.opts["env"]["TEEUP_GCP_MAX_RUN_DURATION"] = "2h"
        result = self.run_cli(*CLOUD, "--dry-run")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("--max-run-duration=7200s", result.stdout)
        self.assertIn("--instance-termination-action=DELETE", result.stdout)
        self.assertFalse((self.root / "calls").exists())

    def test_down_all_reports_unreadable_and_stops_valid(self):
        proc, _ = self.local("--idle-timeout", "0")
        (self.record.parent / "corrupt.json").write_text("{")
        result = self.run_cli("down", "--all")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("corrupt.json", result.stdout)
        self.assertEqual(proc.wait(3), 0)
        self.assertFalse(self.record.exists())

    def test_unscoped_legacy_record_cannot_delete(self):
        self.simulated_gcp()
        result = self.run_cli(*CLOUD, "--detach")
        self.assertEqual(result.returncode, 0, result.stdout)
        record = json.loads(self.record.read_text())
        del record["metadata"]["project"]
        self.record.write_text(json.dumps(record))
        result = self.run_cli("down", "sample")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unscoped GCP", result.stdout)
        self.assertNotIn("instances delete", (self.root / "calls").read_text())
        self.assertTrue(self.record.exists())

    def test_model_disappears(self):
        available = threading.Event()
        available.set()

        class Models(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                model = "Qwen/Qwen3-32B" if available.is_set() else "different"
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"data": [{"id": model}]}).encode())

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer((HOST, 0), Models)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        _, port = self.local("--local-upstream", f"http://{HOST}:{server.server_port}")
        available.clear()
        code, body = request(port, "/_teeup/status")
        self.assertEqual(code, 503)
        self.assertFalse(json.loads(body)["ready"])
        self.assertTrue(json.loads(body)["verified"])
        self.assertEqual(request(port, "/healthz")[0], 200)

    def test_busy_port_prevents_provisioning(self):
        with socket.socket() as sock:
            sock.bind((HOST, 0))
            sock.listen()
            result = self.run_cli("up", "--cloud", "gcp", "--name", "sample",
                                  "--expected-measurement", "fixture",
                                  "--listen", f"{HOST}:{sock.getsockname()[1]}")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("cannot bind", result.stdout)
            self.assertFalse((self.root / "calls").exists())

    def test_status_polling_does_not_extend_lifetime(self):
        proc, port = self.local("--idle-timeout", "2s")
        for _ in range(30):
            if proc.poll() is not None:
                break
            try:
                code, data = request(port, "/_teeup/status")
            except (ConnectionError, http.client.RemoteDisconnected):
                break
            self.assertEqual(code, 200)
            self.assertTrue(json.loads(data)["ready"])
            time.sleep(0.2)
        self.assertEqual(proc.wait(1), 0)
        self.assertFalse(self.record.exists())

    def test_preflight_missing_measurement(self):
        self.simulated_gcp()
        result = self.run_cli("up", "--cloud", "gcp", "--name", "sample",
                              "--ready-timeout-secs", "0")
        self.assertNotEqual(result.returncode, 0)
        calls = self.root / "calls"
        self.assertNotIn("instances create", calls.read_text() if calls.exists() else "")

    def test_model_alias(self):
        result = self.run_cli("up", "--cloud", "docker", "--name", "sample", "--dry-run",
                              "--model-dir", "/models-on-host", "--model", "test/model")
        self.assertEqual(result.returncode, 0, result.stdout)
        manifest = self.root / ".teeup/workdirs/sample/docker-compose.yml"
        command = json.loads(manifest.read_text())["services"]["vllm"]["command"]
        self.assertIn("--served-model-name", command)
        self.assertEqual(command[command.index("--served-model-name") + 1], "test/model")


if __name__ == "__main__":
    unittest.main(verbosity=2)
