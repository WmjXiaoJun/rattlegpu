#!/usr/bin/env python3
"""Headless-Chrome acceptance test for docs/wgsl-lab.html.

What it does
------------
* Serves docs/ on 127.0.0.1 with Python's http.server (no external network).
* Launches a local Chrome in headless mode and drives it over the Chrome
  DevTools Protocol using a tiny stdlib-only WebSocket client (no selenium,
  no playwright, no pip install).
* Loads the WGSL Compiler Lab, waits for rattle_core.wasm to boot, clicks
  every preset and every stage tab, checks the verdict / error line+column /
  emitted WGSL / round-trip badge / DOM output against the wasm report, and
  checks the console + network are clean.
* Exercises interactions: token click -> editor selection, error row click,
  AST expand/collapse, typing + auto-run, auto-run off + Run, Reset, ⌘↵,
  a lex error, an empty source, a pipeline-card jump, and the raw report.
* Re-loads the page at 390x844 for a mobile layout / overflow check.
* Re-serves the page without rattle_core.wasm to confirm the honest
  "WASM unavailable" failure state (no JS fallback).
* Saves screenshots into tools/rattle-wasm/screenshots/.

Usage
-----
    python3 tools/rattle-wasm/tests/browser_check.py
    python3 tools/rattle-wasm/tests/browser_check.py --screenshots /tmp/shots
    CHROME=/path/to/chrome python3 tools/rattle-wasm/tests/browser_check.py

Exit code 0 = every check passed. Requires Python 3.9+ and Chrome/Chromium.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs"
DEFAULT_SHOTS = ROOT / "tools" / "rattle-wasm" / "screenshots"
VIEWPORT_W = 1440
VIEWPORT_H = 1000
READY_JS = (
    "window.__lab && window.__lab.ready() && "
    "document.documentElement.dataset.labReady === '1'"
)

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
]

EXPECTED = {
    "particles": {
        "ok": True, "stage": None, "stable": True, "focus": "emit",
        "stages": "tokens:ok ast:ok semantics:ok ir:ok validation:ok emit:ok roundtrip:ok",
        "heading": "Compiled",
        "body": ["emitted by wgsl_emit::emit_validated", "Copy WGSL"],
    },
    "textured": {
        "ok": True, "stage": None, "stable": True, "focus": "emit",
        "stages": "tokens:ok ast:ok semantics:ok ir:ok validation:ok emit:ok roundtrip:ok",
        "heading": "Compiled",
        "body": ["textureSample", "vs_main", "fs_main"],
    },
    "switch": {
        "ok": True, "stage": None, "stable": True, "focus": "emit",
        "stages": "tokens:ok ast:ok semantics:ok ir:ok validation:ok emit:ok roundtrip:ok",
        "heading": "Compiled",
        "body": ["switch", "case 0u", "default"],
    },
    "overrides": {
        "ok": True, "stage": None, "stable": True, "focus": "emit",
        "stages": "tokens:ok ast:ok semantics:ok ir:ok validation:ok emit:ok roundtrip:ok",
        "heading": "Compiled",
        "body": ["@workgroup_size(WORKGROUP", "override COUNT", "workgroupBarrier"],
    },
    "directives": {
        "ok": True, "stage": None, "stable": True, "focus": "emit",
        "stages": "tokens:ok ast:ok semantics:ok ir:ok validation:ok emit:ok roundtrip:ok",
        "heading": "Compiled",
        "body": ["enable primitive_index;", "diagnostic(off, derivative_uniformity);",
                 "@builtin(primitive_index)", "emitted by"],
    },
    "directive-gating": {
        "ok": False, "stage": "semantics", "stable": None, "focus": "semantics",
        "stages": "tokens:ok ast:ok semantics:error ir:skipped validation:skipped emit:skipped roundtrip:skipped",
        "heading": "Semantics error",
        "error": {"line": 4, "column": 7, "kind": "BuiltinRequiresExtension", "n": 1},
        "body": ["requires the `primitive_index` language extension",
                 "add `enable primitive_index;`", "line 4, column 7"],
    },
    "parse-error": {
        "ok": False, "stage": "parse", "stable": None, "focus": "ast",
        "stages": "tokens:ok ast:error semantics:skipped ir:skipped validation:skipped emit:skipped roundtrip:skipped",
        "heading": "Parse error",
        "error": {"line": 13, "column": 5, "kind": "UnexpectedToken", "n": 1},
        "body": ["expected `;`, found identifier `p`", "line 13, column 5"],
    },
    "semantic-error": {
        "ok": False, "stage": "semantics", "stable": None, "focus": "semantics",
        "stages": "tokens:ok ast:ok semantics:error ir:skipped validation:skipped emit:skipped roundtrip:skipped",
        "heading": "Semantics error",
        "error": {"line": 13, "column": 23, "kind": "TypeMismatch", "n": 2},
        "body": ["2 diagnostics", "14:21", "let initializer: type mismatch"],
    },
    "validate-error": {
        "ok": False, "stage": "validate", "stable": None, "focus": "validation",
        "stages": "tokens:ok ast:ok semantics:ok ir:ok validation:error emit:skipped roundtrip:skipped",
        "heading": "Validation error",
        "error": {"line": None, "column": None, "kind": "InvalidImageOperation", "n": 1,
                  "context": "entry point `fs` · expression #4 · operand #3"},
        "body": ["an exact sample level has the wrong scalar kind", "IR context"],
    },
    "roundtrip-drift": {
        "ok": True, "stage": None, "stable": False, "focus": "roundtrip",
        "stages": "tokens:ok ast:ok semantics:ok ir:ok validation:ok emit:ok roundtrip:warn",
        "heading": "Compiled · drift",
        "body": ["Round-trip unstable", "Pass 2 is valid, but the text differs", "let _emit_t0 = x;"],
    },
}

STAGE_EXPECT = {
    "tokens": ["lexeme", "line:col", "wgsl_lexer::lex"],
    "ast": ["Module", "FunctionDecl", "AST nodes"],
    "semantics": ["Resolved program", "Entry points", "Structures"],
    "ir": ["Type arena", "Global variables", "Entry points"],
    "validation": ["Type registry", "Verdict", "Entry-point interface"],
    "emit": ["emitted by", "Copy WGSL", "wgsl_emit::emit_validated"],
    "roundtrip": ["Round-trip", "fnv1a-64", "wgsl_stable"],
}


# ===========================================================================
# Tiny stdlib HTTP server
# ===========================================================================


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None:  # noqa: D401 - silence request log
        pass


def serve(directory: Path):
    handler = partial(QuietHandler, directory=str(directory))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def wait_http(url: str, timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except Exception as error:  # noqa: BLE001
            last = error
            time.sleep(0.1)
    raise TimeoutError(f"HTTP server not ready at {url}: {last}")


# ===========================================================================
# Minimal Chrome DevTools Protocol client (WebSocket over stdlib sockets)
# ===========================================================================


class CdpError(RuntimeError):
    pass


class WebSocket:
    def __init__(self, url: str, timeout: float = 10.0):
        assert url.startswith("ws://"), url
        hostport, _, path = url[5:].partition("/")
        host, _, port = hostport.partition(":")
        self.sock = socket.create_connection((host, int(port)), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        request = (
            f"GET /{path} HTTP/1.1\r\n"
            f"Host: {hostport}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(request.encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise CdpError("websocket handshake closed")
            buf += chunk
        head, _, rest = buf.partition(b"\r\n\r\n")
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise CdpError("websocket handshake failed: " + head.decode("utf8", "replace"))
        self.buf = rest
        self.fragments = b""
        self.frag_opcode = None

    def _recv_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            try:
                chunk = self.sock.recv(65536)
            except socket.timeout:
                raise TimeoutError("websocket recv timeout")
            if not chunk:
                raise CdpError("websocket closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def _send_frame(self, opcode: int, payload: bytes = b"") -> None:
        header = bytearray([0x80 | opcode])
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header += struct.pack(">H", n)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", n)
        mask = os.urandom(4)
        header += mask
        masked = bytes(byte ^ mask[i % 4] for i, byte in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def recv_message(self):
        while True:
            b0, b1 = self._recv_exact(2)
            fin = bool(b0 & 0x80)
            opcode = b0 & 0x0F
            masked = bool(b1 & 0x80)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._recv_exact(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else None
            payload = self._recv_exact(n)
            if mask:
                payload = bytes(byte ^ mask[i % 4] for i, byte in enumerate(payload))
            if opcode == 0x9:  # ping
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x8:  # close
                raise CdpError("websocket closed by peer")
            if opcode in (0x1, 0x2):
                self.fragments = payload
                self.frag_opcode = opcode
                if fin:
                    data, op = self.fragments, self.frag_opcode
                    self.fragments = b""
                    self.frag_opcode = None
                    return op, data
            elif opcode == 0x0:
                self.fragments += payload
                if fin:
                    data, op = self.fragments, self.frag_opcode
                    self.fragments = b""
                    self.frag_opcode = None
                    return op, data

    def close(self) -> None:
        try:
            self._send_frame(0x8, b"")
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


class Chrome:
    def __init__(self, chrome: str, profile: Path, width: int = VIEWPORT_W, height: int = VIEWPORT_H):
        self.chrome = chrome
        self.profile = profile
        self.width = width
        self.height = height
        self.events = []
        self.proc = None
        self.ws = None
        self.next_id = 0
        self.port = 0

    def start(self) -> "Chrome":
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.profile.mkdir(parents=True, exist_ok=True)
        args = [
            self.chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-sync",
            "--metrics-recording-only",
            "--mute-audio",
            "--hide-scrollbars",
            f"--window-size={self.width},{self.height}",
            f"--user-data-dir={self.profile}",
            f"--remote-debugging-port={self.port}",
            "--remote-allow-origins=*",
            "about:blank",
        ]
        self.proc = subprocess.Popen(
            args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
        )
        deadline = time.time() + 25
        target = None
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/list", timeout=1) as response:
                    targets = json.loads(response.read().decode())
                pages = [t for t in targets if t.get("type") == "page"]
                if pages:
                    target = pages[0]
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.1)
        if target is None:
            raise CdpError("Chrome did not expose a page target (is the port free?)")
        self.ws = WebSocket(target["webSocketDebuggerUrl"])
        self.send("Page.enable")
        self.send("Runtime.enable")
        self.send("Log.enable")
        self.send("Network.enable")
        return self

    def send(self, method: str, params=None, timeout: float = 30.0):
        self.next_id += 1
        mid = self.next_id
        message = {"id": mid, "method": method}
        if params is not None:
            message["params"] = params
        self.ws.send_text(json.dumps(message))
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                op, raw = self.ws.recv_message()
            except TimeoutError:
                continue
            if op != 0x1:
                continue
            data = json.loads(raw.decode("utf-8"))
            if "id" in data and data["id"] == mid:
                if "error" in data:
                    raise CdpError(f"{method}: {data['error']}")
                return data.get("result", {})
            self.events.append(data)
        raise TimeoutError(f"no reply for {method}")

    def pump(self, seconds: float = 0.0) -> None:
        end = time.time() + seconds
        old_timeout = self.ws.sock.gettimeout()
        self.ws.sock.settimeout(0.05)
        try:
            while time.time() < end:
                try:
                    op, raw = self.ws.recv_message()
                except TimeoutError:
                    continue
                if op == 0x1:
                    self.events.append(json.loads(raw.decode("utf-8")))
        finally:
            self.ws.sock.settimeout(old_timeout)

    def navigate(self, url: str, wait_load: bool = True) -> None:
        # Make READY_JS false in the outgoing document, then wait for a *new*
        # load event (self.events accumulates across navigations).
        try:
            self.eval("try { window.__lab = null; } catch (e) {}")
        except Exception:  # noqa: BLE001
            pass
        mark = len(self.events)
        self.send("Page.navigate", {"url": url})
        if wait_load:
            deadline = time.time() + 20
            while time.time() < deadline:
                if any(e.get("method") == "Page.loadEventFired" for e in self.events[mark:]):
                    break
                try:
                    op, raw = self.ws.recv_message()
                except TimeoutError:
                    continue
                if op == 0x1:
                    self.events.append(json.loads(raw.decode("utf-8")))
        self.pump(0.35)

    def eval(self, expression: str, timeout: float = 30.0):
        result = self.send(
            "Runtime.evaluate",
            {
                "expression": expression,
                "awaitPromise": True,
                "returnByValue": True,
                "userGesture": True,
            },
            timeout=timeout,
        )
        if "exceptionDetails" in result:
            raise CdpError("JS exception: " + json.dumps(result["exceptionDetails"])[:1500])
        return result.get("result", {}).get("value")

    def wait_js(self, expression: str, timeout: float = 25.0) -> None:
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            try:
                last = self.eval(expression)
                if last:
                    return
            except CdpError as error:
                last = str(error)
            time.sleep(0.1)
        raise TimeoutError(f"wait_js timed out: {expression!r} (last={last!r})")

    def click(self, selector: str) -> None:
        ok = self.eval(
            "(function(){var el=document.querySelector(%s); if(!el) return false; el.click(); return true;})()"
            % json.dumps(selector)
        )
        if not ok:
            raise CdpError(f"click: selector not found: {selector}")

    def screenshot(self, path: Path, full_page: bool = False, width: int = 0, height: int = 0, y: int = 0) -> None:
        params = {"format": "png", "fromSurface": True}
        if full_page:
            metrics = self.send("Page.getLayoutMetrics")
            size = metrics.get("cssContentSize") or metrics.get("contentSize")
            params["captureBeyondViewport"] = True
            params["clip"] = {
                "x": 0,
                "y": 0,
                "width": size["width"],
                "height": size["height"],
                "scale": 1,
            }
        elif width and height:
            params["captureBeyondViewport"] = True
            params["clip"] = {"x": 0, "y": y, "width": width, "height": height, "scale": 1}
        result = self.send("Page.captureScreenshot", params, timeout=60.0)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(result["data"]))

    def console_problems(self):
        problems = []
        for event in self.events:
            method = event.get("method")
            params = event.get("params", {})
            if method == "Runtime.consoleAPICalled":
                ctype = params.get("type")
                if ctype in ("error", "warning", "assert"):
                    text = " ".join(
                        str(arg.get("value", arg.get("description", "")))
                        for arg in params.get("args", [])
                    )
                    problems.append((ctype, "console." + ctype, text))
            elif method == "Runtime.exceptionThrown":
                details = params.get("exceptionDetails", {})
                text = details.get("text", "") + " " + str(
                    details.get("exception", {}).get("description", "")
                )
                problems.append(("exception", "exception", text))
            elif method == "Log.entryAdded":
                entry = params.get("entry", {})
                if entry.get("level") in ("error", "warning"):
                    problems.append(
                        (entry.get("level"), "log", entry.get("text", "") + " " + entry.get("url", ""))
                    )
            elif method == "Network.loadingFailed":
                problems.append(("network", "loadingFailed", json.dumps(params)[:500]))
        return problems

    def close(self) -> None:
        try:
            if self.ws:
                self.ws.close()
        finally:
            if self.proc:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()


# ===========================================================================
# Checks
# ===========================================================================


def find_chrome(explicit: str = "") -> str:
    candidates = [explicit] if explicit else []
    candidates.append(os.environ.get("CHROME", ""))
    candidates.extend(CHROME_CANDIDATES)
    candidates.extend(
        shutil.which(name) or "" for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")
    )
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    raise SystemExit("browser_check: no Chrome/Chromium found (set CHROME=/path/to/chrome)")


def snapshot_js() -> str:
    return r"""
(function(){
  var r = window.__lab.getReport();
  return JSON.stringify({
    preset: window.__lab.state.presetId,
    ok: r.ok,
    stage: r.stage,
    stable: r.roundtrip ? r.roundtrip.stable : null,
    stages: r.stages.map(function(s){ return s.id + ':' + s.status; }).join(' '),
    heading: document.getElementById('verdict-heading').textContent,
    rtBadge: document.getElementById('rt-badge').textContent,
    selected: window.__lab.getStage(),
    stageTitle: document.getElementById('stage-title').textContent,
    body: document.getElementById('stage-body').textContent,
    verdict: document.getElementById('verdict-card').textContent,
    error: r.error ? {line: r.error.line, column: r.error.column, kind: r.error.kind,
                      context: r.error.context, n: (r.error.errors || []).length,
                      message: r.error.message} : null,
    summary: r.summary,
    version: r.version,
    emitted: r.emitted,
    astPresent: r.ast !== null,
    semanticsPresent: r.semantics !== null,
    irPresent: r.ir !== null,
    validationPresent: r.validation !== null,
    rawLen: window.__lab.getRaw().length,
    dirty: window.__lab.state.dirty,
    wasm: window.__lab.wasmInfo()
  });
})()
"""


def lab_rect_js() -> str:
    return (
        "(function(){var r=document.getElementById('lab').getBoundingClientRect();"
        "return JSON.stringify({y: Math.round(r.top + window.scrollY), h: Math.round(r.height)});})()"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--screenshots", default=str(DEFAULT_SHOTS), help="screenshot output directory")
    parser.add_argument("--chrome", default="", help="Chrome/Chromium binary (default: auto-detect)")
    args = parser.parse_args()

    shots = Path(args.screenshots)
    shots.mkdir(parents=True, exist_ok=True)
    chrome_bin = find_chrome(args.chrome)

    docs_server, docs_base = serve(DOCS)
    lab_url = docs_base + "/wgsl-lab.html"
    wait_http(lab_url)
    wasm_file = DOCS / "rattle_core.wasm"
    wasm_bytes = wasm_file.read_bytes()
    wasm_sha = hashlib.sha256(wasm_bytes).hexdigest()

    tmp_root = Path(tempfile.mkdtemp(prefix="wgsl-lab-check-"))
    console = Chrome(chrome_bin, tmp_root / "profile")
    passed = []
    failed = []

    def check(condition: bool, label: str, detail: str = "") -> None:
        if condition:
            passed.append(label)
            print(f"  ok   {label}")
        else:
            failed.append(label + ((" :: " + detail) if detail else ""))
            print(f"  FAIL {label}" + ((" :: " + detail) if detail else ""))

    def wait_preset(preset_id: str) -> None:
        """Wait until the report in state matches the current editor content."""
        console.wait_js(
            "(function(){var r=window.__lab.getReport();"
            "return window.__lab.state.presetId === %s && r && "
            "r.source.bytes === new TextEncoder().encode(window.__lab.getSource()).length;})()"
            % json.dumps(preset_id)
        )
        console.pump(0.12)

    try:
        console.start()
        console.navigate(lab_url + "?preset=particles")
        console.wait_js(READY_JS)
        console.pump(0.2)
        print("== load + wasm ==")

        snap = json.loads(console.eval(snapshot_js()))
        check(snap["preset"] == "particles", "default preset is particles")
        check(snap["ok"] is True and snap["stable"] is True, "default preset compiles with a stable round-trip")
        info = snap["wasm"]
        check(info["size"] == len(wasm_bytes), "page fetched the whole wasm", f"{info['size']} vs {len(wasm_bytes)}")
        check(info["sha"] == wasm_sha, "page-computed SHA-256 matches the file on disk", info["sha"])
        check(info["version"] == "0.9.0", "wasm embeds wgpu-rattle version", info["version"])
        check(info["bootMs"] < 10000, "wasm boot time is sane", f"{info['bootMs']} ms")
        check(
            {"alloc", "dealloc", "compile", "result_len", "free_result"}.issubset(set(info["exports"])),
            "required raw exports are present",
            str(info["exports"]),
        )
        raw_now = console.eval("window.__lab.getRaw()")
        check(snap["rawLen"] > 50000 and raw_now.startswith('{\n  "version": "0.9.0"') and json.loads(raw_now)["ok"] is True,
              "raw JSON report is available and is the wasm report")
        check(console.eval("document.getElementById('wasm-pill-text').textContent").startswith("WASM ready"),
              "header shows the WASM-ready status")
        check(console.eval("document.getElementById('wasm-pill').classList.contains('is-ready')"),
              "wasm status pill is in the ready state")
        check(console.eval("document.querySelectorAll('.preset').length") == 10,
              "preset bar has 10 presets (8 v0.7.1 + 2 directive presets)")
        check(console.eval("window.__lab.presets.length") == 10, "window.__lab exposes 10 presets")

        # --- network: nothing external -------------------------------------
        requests = set()
        for event in console.events:
            if event.get("method") == "Network.requestWillBeSent":
                url = event["params"]["request"]["url"]
                if not url.startswith("data:"):
                    requests.add(url)
        check(all(url.startswith(docs_base) for url in requests), "all network requests are local (no external resources)", str(requests))
        local_paths = sorted(url.split(docs_base)[-1].split("?")[0] for url in requests)
        check(
            local_paths == ["/rattle_core.wasm", "/wgsl-lab.css", "/wgsl-lab.html", "/wgsl-lab.js"],
            "page loads exactly html + css + js + wasm",
            str(local_paths),
        )
        check(console.console_problems() == [], "no console errors / warnings / exceptions on load", str(console.console_problems()))
        check(console.eval("document.documentElement.scrollWidth - window.innerWidth") == 0,
              "desktop layout has no horizontal overflow")

        # --- every preset ---------------------------------------------------
        print("== presets ==")
        for preset_id, expected in EXPECTED.items():
            console.click(f'.preset[data-preset="{preset_id}"]')
            wait_preset(preset_id)
            snap = json.loads(console.eval(snapshot_js()))
            label = preset_id
            check(snap["ok"] is expected["ok"], f"{label}: ok == {expected['ok']}")
            check(snap["stage"] == expected["stage"], f"{label}: error stage == {expected['stage']}", str(snap["stage"]))
            check(snap["stable"] is expected["stable"], f"{label}: round-trip stable == {expected['stable']}", str(snap["stable"]))
            check(snap["stages"] == expected["stages"], f"{label}: stage statuses", snap["stages"])
            check(snap["heading"] == expected["heading"], f"{label}: verdict heading == {expected['heading']}", snap["heading"])
            check(snap["selected"] == expected["focus"], f"{label}: auto-selected stage == {expected['focus']}", snap["selected"])
            if expected.get("error"):
                err = snap["error"] or {}
                want = expected["error"]
                check(err.get("line") == want["line"] and err.get("column") == want["column"],
                      f"{label}: error line/column == {want['line']}:{want['column']}", str(err))
                check(err.get("kind") == want["kind"], f"{label}: error kind == {want['kind']}", str(err))
                check(err.get("n") == want["n"], f"{label}: diagnostic count == {want['n']}", str(err))
                if want.get("context"):
                    check(err.get("context") == want["context"], f"{label}: IR context serialized", str(err))
            combined = snap["body"] + "\n" + snap["verdict"]
            for needle in expected["body"]:
                check(needle.lower() in combined.lower(), f"{label}: rendered output contains {needle!r}")
            if snap["stable"] is True:
                check(snap["rtBadge"] == "round-trip stable", f"{label}: stable round-trip badge")
            elif snap["stable"] is False:
                check(snap["rtBadge"] == "round-trip unstable", f"{label}: unstable round-trip badge")
            else:
                check(snap["rtBadge"] == "round-trip not reached", f"{label}: not-reached round-trip badge")
            # the editor is showing this preset's source
            check(console.eval("window.__lab.getSource().length") > 100, f"{label}: editor populated")
            check(snap["dirty"] is False, f"{label}: preset state is not dirty")

            if preset_id in ("particles", "directives", "directive-gating", "parse-error", "semantic-error", "validate-error", "roundtrip-drift"):
                rect = json.loads(console.eval(lab_rect_js()))
                console.screenshot(shots / f"lab-{preset_id}.png", width=VIEWPORT_W, height=rect["h"], y=rect["y"])

        # --- directive artifacts (v0.8.0) -----------------------------------
        print("== directives (v0.8.0) ==")
        console.click('.preset[data-preset="directives"]')
        wait_preset("directives")
        for stage, needles in {
            "ast": ["Enable", "Diagnostic", "primitive_index", "derivative_uniformity", "severity off"],
            "semantics": ["Module directives", "extension enabled", "global diagnostic filter",
                          "enabled", "primitive_index"],
            "ir": ["Module directives", "directive", "primitive_index", "derivative_uniformity"],
            "validation": ["Module directives", "enabled:", "primitive_index"],
        }.items():
            console.click(f'#stage-rail [data-stage="{stage}"]')
            console.pump(0.08)
            info = json.loads(console.eval(
                "JSON.stringify({stage: window.__lab.getStage(),"
                " text: document.getElementById('stage-title').textContent + ' ' + document.getElementById('stage-body').textContent})"
            ))
            check(info["stage"] == stage, f"directives: stage tab '{stage}' selects the stage", info["stage"])
            for needle in needles:
                check(needle.lower() in info["text"].lower(),
                      f"directives stage '{stage}' contains {needle!r}")
            rect = json.loads(console.eval(lab_rect_js()))
            console.screenshot(shots / f"stage-directives-{stage}.png", width=VIEWPORT_W, height=rect["h"], y=rect["y"])

        console.click('.preset[data-preset="directive-gating"]')
        wait_preset("directive-gating")
        gate_text = console.eval(
            "document.getElementById('verdict-card').textContent + ' ' + document.getElementById('stage-body').textContent"
        )
        check("BuiltinRequiresExtension" in gate_text, "directive-gating verdict names BuiltinRequiresExtension")
        check("enable primitive_index;" in gate_text, "directive-gating message suggests the enable directive")
        check("line 4, column 7" in gate_text, "directive-gating reports line 4, column 7")
        check(console.eval("document.querySelectorAll('#stage-rail .is-error').length") == 1,
              "directive-gating marks exactly one stage as error")

        # --- every stage tab for the default compiled preset ----------------
        print("== stage tabs (particles) ==")
        console.click('.preset[data-preset="particles"]')
        wait_preset("particles")
        for stage, needles in STAGE_EXPECT.items():
            console.click(f'#stage-rail [data-stage="{stage}"]')
            console.pump(0.08)
            info = json.loads(
                console.eval(
                    "JSON.stringify({stage: window.__lab.getStage(), title: document.getElementById('stage-title').textContent,"
                    " len: document.getElementById('stage-body').textContent.length,"
                    " text: document.getElementById('stage-title').textContent + '\\n' + document.getElementById('stage-body').textContent,"
                    " active: (document.querySelector('.stage-step.is-active') || {}).dataset ? document.querySelector('.stage-step.is-active').dataset.stage : ''})"
                )
            )
            check(info["stage"] == stage, f"stage tab '{stage}' selects the stage", info["stage"])
            check(info["active"] == stage, f"stage tab '{stage}' is marked active", info["active"])
            check(info["len"] > 150, f"stage tab '{stage}' renders real content", str(info["len"]))
            for needle in needles:
                check(needle.lower() in info["text"].lower(), f"stage '{stage}' content contains {needle!r}")
            if stage != "emit":
                rect = json.loads(console.eval(lab_rect_js()))
                console.screenshot(shots / f"stage-{stage}.png", width=VIEWPORT_W, height=rect["h"], y=rect["y"])

        # full page screenshot after returning to emit
        console.click('#stage-rail [data-stage="emit"]')
        console.pump(0.1)
        console.eval("window.scrollTo(0, 0)")
        console.pump(0.15)
        console.screenshot(shots / "desktop-full.png", full_page=True)

        # --- interactions ---------------------------------------------------
        print("== interactions ==")
        console.click('#stage-rail [data-stage="tokens"]')
        console.pump(0.1)
        console.click(".token-row:nth-of-type(12)")
        console.pump(0.1)
        sel = json.loads(console.eval(
            "JSON.stringify((function(){var e=document.getElementById('editor');"
            "return {text:e.value.slice(e.selectionStart,e.selectionEnd), focused:document.activeElement===e};})())"
        ))
        check(sel["text"] == ":" and sel["focused"] is True, "clicking a token selects its span in the editor", str(sel))

        console.click('#stage-rail [data-stage="ast"]')
        console.pump(0.1)
        before = console.eval("document.querySelectorAll('#stage-body details.ast-details[open]').length")
        console.click('[data-ast-action="expand"]')
        all_open = console.eval("document.querySelectorAll('#stage-body details.ast-details[open]').length")
        console.click('[data-ast-action="collapse"]')
        none_open = console.eval("document.querySelectorAll('#stage-body details.ast-details[open]').length")
        check(before > 0 and all_open > before and none_open == 0,
              "AST expand-all / collapse-all work", f"{before} -> {all_open} -> {none_open}")

        # semantic error: click a diagnostic row in the verdict card
        console.click('.preset[data-preset="semantic-error"]')
        wait_preset("semantic-error")
        console.click("#verdict-card .error-row")
        console.pump(0.1)
        sel = json.loads(console.eval(
            "JSON.stringify((function(){var e=document.getElementById('editor');"
            "return e.value.slice(e.selectionStart,e.selectionEnd);})())"
        ))
        check(sel == "vec3<f32>(1.0, 0.5, 0.25)", "clicking a verdict diagnostic selects its span in the editor", repr(sel))

        # typing + auto-run
        console.click('.preset[data-preset="particles"]')
        wait_preset("particles")
        console.eval("(function(){var e=document.getElementById('editor'); e.focus(); e.setSelectionRange(0,0);})()")
        console.send("Input.insertText", {"text": "// typed by a human\n"})
        console.wait_js("window.__lab.state.dirty === true && window.__lab.getReport().source.bytes === new TextEncoder().encode(window.__lab.getSource()).length")
        typed = json.loads(console.eval(snapshot_js()))
        check(typed["ok"] is True, "typing triggers auto-run and keeps compiling")
        check(typed["dirty"] is True, "edited source is marked modified")
        check(console.eval("document.getElementById('modified-tag').textContent") == "modified", "modified tag updates")
        check(console.eval("window.__lab.getSource().startsWith('// typed by a human')"), "typed text landed in the editor")

        # auto-run off -> no compile until Run
        console.eval("document.getElementById('auto-run').click()")
        console.pump(0.15)
        console.eval("window.__lab.setSource(window.__lab.getSource() + '\\n// trailing comment\\n')")
        console.pump(0.9)
        stale = console.eval("window.__lab.getReport().source.bytes !== new TextEncoder().encode(window.__lab.getSource()).length")
        check(stale is True, "auto-run off: no recompile while typing")
        console.click("#run-btn")
        console.pump(0.25)
        fresh = console.eval("window.__lab.getReport().source.bytes === new TextEncoder().encode(window.__lab.getSource()).length")
        check(fresh is True, "Run pipeline compiles on demand when auto-run is off")
        console.eval("document.getElementById('auto-run').click()")
        console.pump(0.1)

        # reset restores the preset
        console.click("#reset-btn")
        wait_preset("particles")
        reset_state = json.loads(console.eval(
            "JSON.stringify({dirty: window.__lab.state.dirty, ok: window.__lab.getReport().ok,"
            " src: window.__lab.getSource().slice(0, 20)})"
        ))
        check(reset_state["dirty"] is False and reset_state["ok"] is True, "Reset restores and recompiles the preset", str(reset_state))

        # Cmd/Ctrl+Enter runs the pipeline
        console.eval("window.__lab.setSource('@compute @workgroup_size(1) fn tiny() {}\\n')")
        console.wait_js("window.__lab.getReport().summary.tokens === 13")
        console.eval("window.__lab.lastReason = 'waiting'; document.getElementById('editor').focus()")
        console.send("Input.dispatchKeyEvent", {"type": "keyDown", "modifiers": 4, "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13, "nativeVirtualKeyCode": 36})
        console.send("Input.dispatchKeyEvent", {"type": "keyUp", "modifiers": 4, "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13, "nativeVirtualKeyCode": 36})
        console.pump(0.3)
        check(console.eval("window.__lab.lastReason") == "manual", "Cmd/Ctrl+Enter runs the pipeline")
        check(console.eval("window.__lab.getReport().summary.entryPoints") == 1, "tiny shader compiled one entry point")
        check(console.eval("document.getElementById('verdict-heading').textContent") == "Compiled", "tiny shader verdict is Compiled")

        # lex error -> tokens stage is the failing stage
        console.eval("window.__lab.selectStage('emit')")
        console.eval("window.__lab.setSource('fn f() { let x = \\u00a7; }\\n')")
        console.wait_js("window.__lab.getReport().ok === false && window.__lab.getReport().stage === 'parse'")
        lex = json.loads(console.eval(snapshot_js()))
        check(lex["stages"] == "tokens:error ast:skipped semantics:skipped ir:skipped validation:skipped emit:skipped roundtrip:skipped",
              "lexical error marks the tokens stage as the error", lex["stages"])
        check(lex["selected"] == "tokens", "lexical error auto-selects the Tokens stage", lex["selected"])
        check(lex["heading"] == "Lex error", "lexical error heading is Lex error", lex["heading"])
        check("line 1, column 18" in lex["body"], "lexical error reports line 1, column 18")

        # empty source is a valid empty module
        console.eval("window.__lab.setSource('')")
        console.wait_js("window.__lab.getReport().ok === true && window.__lab.getReport().emitted === ''")
        empty = json.loads(console.eval(snapshot_js()))
        check(empty["ok"] is True and empty["stable"] is True, "empty source compiles to a valid empty module")
        check(empty["summary"]["tokens"] == 0, "empty source has zero tokens")
        check(empty["selected"] == "tokens" and "No tokens" in empty["body"], "empty source shows the no-tokens empty state")

        # pipeline card jump -> IR stage
        console.click('.preset[data-preset="particles"]')
        wait_preset("particles")
        console.eval("document.querySelector('.pipe-card[data-goto-stage=\"ir\"]').click()")
        console.pump(0.5)
        check(console.eval("window.__lab.getStage()") == "ir", "pipeline card jumps to the IR stage")
        check(console.eval("document.getElementById('stage-title').textContent") == "Naga-style IR module", "IR stage is rendered after jump")

        # raw report drawer
        console.eval("document.getElementById('raw-drawer').open = true")
        console.pump(0.15)
        raw_text = console.eval("document.getElementById('raw-json').textContent")
        check(raw_text.startswith('{\n  "version": "0.9.0"'), "raw report drawer shows the pretty wasm JSON")
        check(json.loads(raw_text)["ok"] is True, "raw report JSON is valid")

        # copy button + toast
        console.click('#stage-rail [data-stage="emit"]')
        console.pump(0.1)
        console.click('[data-copy="emitted"]')
        console.pump(0.4)
        check("copied" in console.eval("document.getElementById('toast').textContent").lower(), "Copy WGSL reports success via the toast")
        check(console.console_problems() == [], "no console errors through all interactions", str(console.console_problems()))

        # --- mobile layout ---------------------------------------------------
        print("== mobile 390x844 ==")
        console.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True})
        console.navigate(lab_url + "?preset=particles")
        console.wait_js(READY_JS)
        console.pump(0.2)
        mobile = json.loads(console.eval(
            "JSON.stringify({w: innerWidth, scrollW: document.documentElement.scrollWidth,"
            " bodyW: document.body.scrollWidth, presets: document.querySelectorAll('.preset').length,"
            " heading: document.getElementById('verdict-heading').textContent,"
            " railScroll: document.getElementById('stage-rail').scrollWidth,"
            " railClient: document.getElementById('stage-rail').clientWidth})"
        ))
        check(mobile["w"] == 390, "mobile viewport applied")
        check(mobile["scrollW"] <= mobile["w"] and mobile["bodyW"] <= mobile["w"],
              "mobile layout has no horizontal page overflow", str(mobile))
        check(mobile["presets"] == 10 and mobile["heading"] == "Compiled", "mobile page boots and compiles")
        check(console.console_problems() == [], "no console errors on mobile load", str(console.console_problems()))
        console.screenshot(shots / "mobile-full.png", full_page=True)
        console.send("Emulation.clearDeviceMetricsOverride")

        # --- no-wasm failure state ------------------------------------------
        print("== no-wasm failure state ==")
        no_wasm_dir = tmp_root / "no-wasm"
        no_wasm_dir.mkdir()
        for name in ("wgsl-lab.html", "wgsl-lab.css", "wgsl-lab.js"):
            shutil.copyfile(DOCS / name, no_wasm_dir / name)
        extra_server, extra_base = serve(no_wasm_dir)
        event_mark = len(console.events)
        console.send("Emulation.setDeviceMetricsOverride", {"width": VIEWPORT_W, "height": VIEWPORT_H, "deviceScaleFactor": 1, "mobile": False})
        console.navigate(extra_base + "/wgsl-lab.html")
        console.wait_js("document.documentElement.dataset.labReady === 'error'")
        console.pump(0.2)
        nw = json.loads(console.eval(
            "JSON.stringify({heading: document.getElementById('verdict-heading').textContent,"
            " pill: document.getElementById('wasm-pill-text').textContent,"
            " disabled: document.getElementById('run-btn').disabled,"
            " card: document.getElementById('verdict-card').textContent,"
            " stage: document.getElementById('stage-title').textContent,"
            " report: window.__lab.getReport()})"
        ))
        check(nw["heading"] == "WASM unavailable", "missing wasm shows 'WASM unavailable'")
        check(nw["pill"] == "WASM unavailable", "status pill reports WASM unavailable")
        check(nw["disabled"] is True, "Run button is disabled without wasm")
        check(nw["report"] is None, "no fake report is produced without wasm")
        check("rattle_core.wasm" in nw["card"] and "python3 -m http.server" in nw["card"], "failure card explains how to serve docs/")
        console.screenshot(shots / "no-wasm.png", full_page=True)
        # Only the expected 404 for rattle_core.wasm is allowed after the mark.
        post = []
        for event in console.events[event_mark:]:
            method = event.get("method")
            params = event.get("params", {})
            if method == "Log.entryAdded":
                entry = params.get("entry", {})
                if entry.get("level") in ("error", "warning"):
                    post.append(entry.get("text", "") + " " + entry.get("url", ""))
            elif method == "Runtime.exceptionThrown":
                post.append("exception")
            elif method == "Network.loadingFailed":
                post.append("loadingFailed")
        unexpected_post = [p for p in post if "rattle_core.wasm" not in p]
        check(not unexpected_post, "no-wasm page only logs the expected 404 for rattle_core.wasm", str(unexpected_post))
        extra_server.shutdown()

        # final console check for the main page (post-mark events belong to no-wasm)
    except Exception as error:  # noqa: BLE001
        failed.append(f"exception: {error}")
        print("EXCEPTION:", repr(error))
        try:
            print("console problems:", console.console_problems()[:8])
        except Exception:  # noqa: BLE001
            pass
    finally:
        try:
            console.close()
        finally:
            docs_server.shutdown()
            shutil.rmtree(tmp_root, ignore_errors=True)

    print()
    print(f"browser_check: {len(passed)} checks passed, {len(failed)} failed")
    if failed:
        for item in failed:
            print("  FAILED:", item)
        return 1
    print("screenshots:", ", ".join(sorted(p.name for p in shots.glob("*.png"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
