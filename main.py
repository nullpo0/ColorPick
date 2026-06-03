import json
import os
import shlex
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path
from socket import socket
from typing import Any
from urllib.parse import parse_qs
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_DIR = PROJECT_ROOT / "config"
MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_CONFIG = "config/colorpush_sac_shaped_obstacle.json"
DEFAULT_MODEL = "models/colorpush_sac_shaped_obstacle.zip"
HOST = "127.0.0.1"
DEFAULT_PORT = 8765
COMMAND_SCRIPTS = {
    "train": "scripts/train.py",
    "evaluate": "scripts/evaluate.py",
    "play_model": "scripts/play_model.py",
    "render_env": "scripts/render_env.py",
}
DEVICES = ["cpu", "auto", "cuda"]
VIEWS = ["topdown", "default", "front", "side"]


class RunnerState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.process: subprocess.Popen[str] | None = None
        self.logs: list[str] = []
        self.exit_code: int | None = None

    def append_log(self, text: str) -> None:
        with self.lock:
            self.logs.append(text)

    def snapshot(self, offset: int) -> dict[str, Any]:
        with self.lock:
            running = self.process is not None and self.process.poll() is None
            return {
                "offset": len(self.logs),
                "logs": self.logs[offset:],
                "running": running,
                "exit_code": self.exit_code,
            }

    def start(self, command: list[str]) -> bool:
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                return False
            self.logs = []
            self.exit_code = None
        environment = os.environ.copy()
        environment.setdefault("PYTHONUNBUFFERED", "1")
        environment.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=environment,
        )
        with self.lock:
            self.process = process
        self.append_log("$ " + shlex.join(command) + "\n")
        threading.Thread(target=self._read_output, args=(process,), daemon=True).start()
        return True

    def stop(self) -> bool:
        with self.lock:
            process = self.process
        if process is None or process.poll() is not None:
            return False
        self.append_log("Stopping process...\n")
        process.terminate()
        return True

    def _read_output(self, process: subprocess.Popen[str]) -> None:
        assert process.stdout is not None
        for line in process.stdout:
            self.append_log(line)
        return_code = process.wait()
        self.append_log(f"\n[Process exited with code {return_code}]\n")
        with self.lock:
            self.exit_code = return_code
            if self.process is process:
                self.process = None


class LauncherRequestHandler(BaseHTTPRequestHandler):
    state = RunnerState()

    def do_GET(self) -> None:
        parsed_url = urlparse(self.path)
        if parsed_url.path == "/":
            self._send_html(INDEX_HTML)
            return
        if parsed_url.path == "/api/options":
            self._send_json(build_options())
            return
        if parsed_url.path == "/api/logs":
            query = parse_qs(parsed_url.query)
            offset = int(query.get("offset", ["0"])[0])
            self._send_json(self.state.snapshot(offset))
            return
        self.send_error(404)

    def do_POST(self) -> None:
        if self.path == "/api/run":
            payload = self._read_json()
            try:
                command = build_command(payload)
            except ValueError as error:
                self._send_json({"ok": False, "error": str(error)}, status=400)
                return
            try:
                started = self.state.start(command)
            except OSError as error:
                self._send_json({"ok": False, "error": str(error)}, status=500)
                return
            if not started:
                self._send_json({"ok": False, "error": "A command is already running."}, status=409)
                return
            self._send_json({"ok": True})
            return
        if self.path == "/api/stop":
            self._send_json({"ok": self.state.stop()})
            return
        self.send_error(404)

    def log_message(self, format_string: str, *args: Any) -> None:
        return

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        if not body:
            return {}
        return json.loads(body)

    def _send_html(self, html: str) -> None:
        encoded_html = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded_html)))
        self.end_headers()
        self.wfile.write(encoded_html)

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        encoded_payload = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded_payload)))
        self.end_headers()
        self.wfile.write(encoded_payload)


def build_options() -> dict[str, Any]:
    configs = discover_files(CONFIG_DIR, "*.json", DEFAULT_CONFIG)
    models = discover_model_files()
    return {
        "commands": list(COMMAND_SCRIPTS),
        "configs": configs,
        "models": models,
        "defaults": {
            "config": DEFAULT_CONFIG if DEFAULT_CONFIG in configs else configs[0],
            "model": select_default_model(models),
        },
        "choices": {
            "devices": DEVICES,
            "views": VIEWS,
        },
    }


def discover_files(directory: Path, pattern: str, fallback: str) -> list[str]:
    if not directory.exists():
        return [fallback]
    values = [str(path.relative_to(PROJECT_ROOT)) for path in sorted(directory.glob(pattern))]
    return values or [fallback]


def discover_model_files() -> list[str]:
    if not MODEL_DIR.exists():
        return [DEFAULT_MODEL]
    values = [
        str(path.relative_to(PROJECT_ROOT))
        for path in sorted(MODEL_DIR.rglob("*.zip"))
        if path.is_file()
    ]
    return values or [DEFAULT_MODEL]


def select_default_model(models: list[str]) -> str:
    if DEFAULT_MODEL in models:
        return DEFAULT_MODEL
    for model in models:
        if "obstacle" in model:
            return model
    return models[0]


def build_command(payload: dict[str, Any]) -> list[str]:
    action = str(payload.get("action", "")).strip()
    if action not in COMMAND_SCRIPTS:
        raise ValueError(f"Unsupported action: {action}")
    values = payload.get("values", {})
    if not isinstance(values, dict):
        raise ValueError("Invalid values payload.")
    command = [sys.executable, str(PROJECT_ROOT / COMMAND_SCRIPTS[action])]
    if action in {"evaluate", "play_model"}:
        model_path = string_value(values, "model_path")
        if not model_path:
            raise ValueError("Model path is required.")
        command.append(model_path)
    append_option(command, "--config", string_value(values, "config"))
    if action == "train":
        append_option(command, "--save-name", string_value(values, "save_name"))
    elif action == "evaluate":
        append_option(command, "--episodes", string_value(values, "episodes"))
        append_option(command, "--device", string_value(values, "device"))
    elif action == "play_model":
        append_play_options(command, values)
    elif action == "render_env":
        append_render_options(command, values)
    return command


def append_play_options(command: list[str], values: dict[str, Any]) -> None:
    append_option(command, "--episodes", string_value(values, "episodes"))
    append_option(command, "--device", string_value(values, "device"))
    append_option(command, "--view", string_value(values, "view"))


def append_render_options(command: list[str], values: dict[str, Any]) -> None:
    append_option(command, "--view", string_value(values, "view"))


def append_option(command: list[str], option: str, value: str) -> None:
    if value:
        command.extend([option, value])


def string_value(values: dict[str, Any], key: str) -> str:
    return str(values.get(key, "")).strip()


def find_available_port(start_port: int = DEFAULT_PORT) -> int:
    for port in range(start_port, start_port + 100):
        with socket() as candidate:
            try:
                candidate.bind((HOST, port))
            except OSError:
                continue
            return port
    raise RuntimeError("Could not find an available local port.")


def main() -> None:
    port = find_available_port()
    server = ThreadingHTTPServer((HOST, port), LauncherRequestHandler)
    url = f"http://{HOST}:{port}"
    print(f"ColorPush Launcher: {url}")
    print("Press Ctrl+C to stop the launcher.")
    threading.Thread(target=lambda: webbrowser.open(url), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping ColorPush Launcher...")
        LauncherRequestHandler.state.stop()
        server.shutdown()
        time.sleep(0.1)


INDEX_HTML = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ColorPush Launcher</title>
  <style>
    :root {
      color-scheme: light dark;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    body {
      margin: 0;
      background: #f5f6f8;
      color: #1f2933;
    }
    main {
      display: grid;
      grid-template-rows: auto 1fr;
      min-height: 100vh;
    }
    .panel {
      padding: 16px;
      border-bottom: 1px solid #d8dde6;
      background: #ffffff;
    }
    .topbar {
      display: grid;
      grid-template-columns: minmax(120px, 180px) minmax(260px, 1fr) auto auto;
      gap: 10px;
      align-items: end;
    }
    .args {
      display: grid;
      grid-template-columns: repeat(4, minmax(140px, 1fr));
      gap: 10px;
      margin-top: 14px;
    }
    label {
      display: grid;
      gap: 4px;
      font-size: 13px;
      font-weight: 600;
    }
    input, select, button {
      min-height: 34px;
      border: 1px solid #b9c2cf;
      border-radius: 6px;
      padding: 6px 8px;
      font: inherit;
      background: #ffffff;
      color: #1f2933;
    }
    button {
      cursor: pointer;
      font-weight: 700;
      background: #1f6feb;
      color: #ffffff;
      border-color: #1f6feb;
    }
    button.secondary {
      background: #ffffff;
      color: #1f2933;
      border-color: #b9c2cf;
    }
    button:disabled {
      opacity: 0.55;
      cursor: default;
    }
    .checkbox {
      display: flex;
      align-items: center;
      gap: 8px;
      padding-top: 20px;
    }
    .checkbox input {
      min-height: auto;
    }
    .log-wrap {
      display: grid;
      min-height: 0;
      padding: 16px;
    }
    #log {
      margin: 0;
      overflow: auto;
      white-space: pre-wrap;
      border: 1px solid #222831;
      border-radius: 6px;
      padding: 12px;
      background: #101418;
      color: #d7e2ee;
      font: 13px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    @media (max-width: 850px) {
      .topbar, .args {
        grid-template-columns: 1fr;
      }
    }
  </style>
</head>
<body>
<main>
  <section class="panel">
    <div class="topbar">
      <label>Action
        <select id="action"></select>
      </label>
      <label>Config
        <select id="config"></select>
      </label>
      <button id="execute">Execute</button>
      <button id="stop" class="secondary" disabled>Stop</button>
    </div>
    <div id="args" class="args"></div>
  </section>
  <section class="log-wrap">
    <pre id="log">ColorPush Launcher ready.</pre>
  </section>
</main>
<script>
let options = null;
let logOffset = 0;
let running = false;

const defaults = {
  save_name: "",
  episodes: "20",
  device: "cpu",
  view: "topdown",
};
const values = {...defaults};

const fieldSets = {
  train: [
    ["text", "save_name", "Save name"],
  ],
  evaluate: [
    ["model", "model_path", "Model"],
    ["text", "episodes", "Episodes"],
    ["select", "device", "Device", "devices"],
  ],
  play_model: [
    ["model", "model_path", "Model"],
    ["text", "episodes", "Episodes"],
    ["select", "device", "Device", "devices"],
    ["select", "view", "View", "views"],
  ],
  render_env: [
    ["select", "view", "View", "views"],
  ],
};

async function init() {
  options = await fetchJson("/api/options");
  fillSelect(document.getElementById("action"), options.commands, "train");
  fillSelect(document.getElementById("config"), options.configs, options.defaults.config);
  values.model_path = options.defaults.model;
  document.getElementById("action").addEventListener("change", renderFields);
  document.getElementById("execute").addEventListener("click", executeCommand);
  document.getElementById("stop").addEventListener("click", stopCommand);
  renderFields();
  pollLogs();
}

function renderFields() {
  const args = document.getElementById("args");
  args.innerHTML = "";
  const action = document.getElementById("action").value;
  for (const field of fieldSets[action]) {
    args.appendChild(createField(field));
  }
}

function createField(field) {
  const [type, key, labelText, choiceKey] = field;
  if (type === "checkbox") {
    const label = document.createElement("label");
    label.className = "checkbox";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = Boolean(values[key]);
    input.addEventListener("change", () => values[key] = input.checked);
    label.append(input, labelText);
    return label;
  }
  const label = document.createElement("label");
  label.textContent = labelText;
  let input;
  if (type === "select") {
    input = document.createElement("select");
    fillSelect(input, options.choices[choiceKey], values[key] ?? "");
  } else if (type === "model") {
    input = document.createElement("select");
    fillSelect(input, options.models, values[key] ?? options.defaults.model);
  } else {
    input = document.createElement("input");
    input.value = values[key] ?? "";
  }
  input.addEventListener("input", () => values[key] = input.value);
  input.addEventListener("change", () => values[key] = input.value);
  label.appendChild(input);
  return label;
}

async function executeCommand() {
  const action = document.getElementById("action").value;
  const config = document.getElementById("config").value;
  logOffset = 0;
  document.getElementById("log").textContent = "";
  const response = await fetch("/api/run", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({action, values: {...values, config}}),
  });
  const payload = await response.json();
  if (!payload.ok) {
    appendLog("Error: " + payload.error + "\n");
    return;
  }
  running = true;
  updateButtons();
}

async function stopCommand() {
  await fetch("/api/stop", {method: "POST"});
}

async function pollLogs() {
  const payload = await fetchJson(`/api/logs?offset=${logOffset}`);
  logOffset = payload.offset;
  if (payload.logs.length) {
    appendLog(payload.logs.join(""));
  }
  running = payload.running;
  updateButtons();
  setTimeout(pollLogs, 500);
}

function updateButtons() {
  document.getElementById("execute").disabled = running;
  document.getElementById("stop").disabled = !running;
}

function appendLog(text) {
  const log = document.getElementById("log");
  log.textContent += text;
  log.scrollTop = log.scrollHeight;
}

function fillSelect(select, items, selected) {
  select.innerHTML = "";
  for (const item of items) {
    const option = document.createElement("option");
    option.value = item;
    option.textContent = item || "(config default)";
    if (item === selected) option.selected = true;
    select.appendChild(option);
  }
}

async function fetchJson(url) {
  const response = await fetch(url);
  return response.json();
}

init();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
