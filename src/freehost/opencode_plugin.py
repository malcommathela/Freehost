from pathlib import Path

OPENCODE_PLUGIN_V1_NAME = "freehost.js"
OPENCODE_PLUGIN_V2_NAME = "freehost-v2.js"

_SHARED_JS = r"""
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

const PROVIDER_ID = "freehost";
const TIMEOUT_SECONDS = Number(process.env.FREEHOST_ENSURE_READY_TIMEOUT || 900);
let inFlight = null;
let wslDistro = null;

function shellQuote(value) {
  return "'" + String(value).replace(/'/g, "'\\''") + "'";
}

function run(command, args, timeoutMs) {
  return new Promise((resolve, reject) => {
    execFile(command, args, { timeout: timeoutMs, maxBuffer: 1048576 }, (error, stdout, stderr) => {
      if (error) {
        error.stdout = stdout || "";
        error.stderr = stderr || "";
        reject(error);
      } else {
        resolve({ stdout: stdout || "", stderr: stderr || "" });
      }
    });
  });
}

async function discoverDistro() {
  if (wslDistro) return wslDistro;
  const configured = process.env.FREEHOST_WSL_DISTRO;
  if (configured) {
    wslDistro = configured;
    return wslDistro;
  }
  const { stdout } = await run("wsl.exe", ["-l", "-q"], 30000);
  const distros = stdout.split(/\r?\n/).map((line) => line.replace(/\0/g, "").trim()).filter(Boolean);
  const usable = distros.filter((name) => !/docker/i.test(name));
  wslDistro = usable.find((name) => /ubuntu/i.test(name)) || usable[0];
  if (!wslDistro) throw new Error("FreeHost: no WSL distribution found (set FREEHOST_WSL_DISTRO).");
  return wslDistro;
}

function ensureArgs(modelID) {
  const args = ["ensure-ready", "--timeout", String(TIMEOUT_SECONDS)];
  if (modelID && /^[A-Za-z0-9._-]+$/.test(modelID)) args.push("--model-id", modelID);
  return args;
}

async function ensureReady(modelID) {
  const args = ensureArgs(modelID);
  const timeoutMs = (TIMEOUT_SECONDS + 60) * 1000;
  if (process.platform === "win32") {
    const distro = await discoverDistro();
    const binary = process.env.FREEHOST_BIN || "freehost";
    const quotedArgs = args.map(shellQuote).join(" ");
    const candidates = [
      binary.startsWith("~") ? binary : shellQuote(binary),
      "~/.venvs/freehost/bin/freehost",
      "~/.local/bin/freehost",
    ];
    let lastError = null;
    for (const candidate of candidates) {
      try {
        await run("wsl.exe", ["-d", distro, "--", "bash", "-lc", `${candidate} ${quotedArgs}`], timeoutMs);
        return;
      } catch (error) {
        lastError = error;
        const missing = /command not found|No such file or directory/.test(error.stderr || "") || error.code === 127;
        if (!missing) throw error;
      }
    }
    throw lastError || new Error(`FreeHost: freehost CLI not found in WSL distribution '${distro}'.`);
  }
  try {
    await run(process.env.FREEHOST_BIN || "freehost", args, timeoutMs);
    return;
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }
  const candidates = [
    join(homedir(), ".local", "bin", "freehost"),
    join(homedir(), ".venvs", "freehost", "bin", "freehost"),
  ];
  for (const candidate of candidates) {
    if (!existsSync(candidate)) continue;
    await run(candidate, args, timeoutMs);
    return;
  }
  throw new Error("FreeHost: freehost CLI not found on PATH in this environment.");
}

function ensureOnce(modelID) {
  if (!inFlight) {
    inFlight = ensureReady(modelID).finally(() => {
      inFlight = null;
    });
  }
  return inFlight;
}

function failureMessage(error) {
  const detail = String(error.stderr || error.message || "unknown error")
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .slice(-3)
    .join(" ")
    .slice(0, 300);
  return `FreeHost failed to start, so the prompt was not sent: ${detail}`;
}
"""

OPENCODE_PLUGIN_V1 = _SHARED_JS + r"""
export default async function FreehostPlugin({ client }) {
  async function toast(message, variant) {
    try {
      await client.tui.showToast({ body: { title: "FreeHost", message, variant } });
    } catch {}
  }
  return {
    "chat.message": async (input) => {
      if (input.model?.providerID !== PROVIDER_ID) return;
      await toast("Starting local FreeHost API and Colab runtime; first start can take several minutes...", "info");
      try {
        await ensureOnce(input.model?.modelID);
      } catch (error) {
        await toast(failureMessage(error), "error");
        throw new Error(failureMessage(error));
      }
      await toast("FreeHost ready.", "success");
    },
  };
}
"""

OPENCODE_PLUGIN_V2 = _SHARED_JS + r"""
import { Plugin } from "@opencode/plugin";

export default Plugin.define({
  id: "freehost",
  async setup(ctx) {
    async function toast(message, variant) {
      try {
        await ctx.tui.showToast({ title: "FreeHost", message, variant });
      } catch {}
    }
    await ctx.session.hook("context", async (event) => {
      if (event.model?.providerID !== PROVIDER_ID) return;
      await toast("Starting local FreeHost API and Colab runtime; first start can take several minutes...", "info");
      try {
        await ensureOnce(event.model?.id);
      } catch (error) {
        await toast(failureMessage(error), "error");
        throw new Error(failureMessage(error));
      }
      await toast("FreeHost ready.", "success");
    });
  },
});
"""


def install_opencode_plugin(config_dir: Path, version: int) -> Path:
    plugins_dir = config_dir / "plugins"
    plugins_dir.mkdir(parents=True, exist_ok=True)
    if version == 2:
        path = plugins_dir / OPENCODE_PLUGIN_V2_NAME
        path.write_text(OPENCODE_PLUGIN_V2, encoding="utf-8")
    else:
        path = plugins_dir / OPENCODE_PLUGIN_V1_NAME
        path.write_text(OPENCODE_PLUGIN_V1, encoding="utf-8")
    return path


def remove_opencode_plugin(config_dir: Path) -> None:
    for name in (OPENCODE_PLUGIN_V1_NAME, OPENCODE_PLUGIN_V2_NAME):
        try:
            (config_dir / "plugins" / name).unlink()
        except OSError:
            pass
