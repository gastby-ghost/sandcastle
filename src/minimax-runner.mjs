#!/usr/bin/env node
// Host runner for minimax() launched by Sandcastle. Reads the prompt from
// stdin, starts mcode exec with the per-call config prepared by the provider,
// passes stdout/stderr and the exit code through unchanged, and removes the
// temporary config (and its directory) in a finally block.
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import {
  existsSync,
  mkdirSync,
  readdirSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { homedir, tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";

const CONFIG_DIR_PREFIX = "sandcastle-minimax-";

const slashPath = (path) => path.replaceAll("\\", "/");

const nonEmpty = (value) => {
  const trimmed = typeof value === "string" ? value.trim() : "";
  return trimmed ? trimmed : null;
};

const parseArgs = (argv) => {
  const options = {
    config: null,
    provider: null,
    model: null,
    cli: null,
    dataDirMode: "shared",
    dataDir: null,
    timeout: null,
    maxSteps: null,
    session: null,
    permission: "full",
    noPtc: false,
  };
  const valueFor = (index, flag) => {
    const value = argv[index + 1];
    if (value === undefined || value.startsWith("--")) {
      throw new Error(`missing value for ${flag}`);
    }
    return value;
  };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    switch (arg) {
      case "--config":
        options.config = valueFor(index, arg);
        index += 1;
        break;
      case "--provider":
        options.provider = valueFor(index, arg);
        index += 1;
        break;
      case "--model":
        options.model = valueFor(index, arg);
        index += 1;
        break;
      case "--cli":
        options.cli = valueFor(index, arg);
        index += 1;
        break;
      case "--data-dir-mode":
        options.dataDirMode = valueFor(index, arg);
        index += 1;
        break;
      case "--data-dir":
        options.dataDir = valueFor(index, arg);
        index += 1;
        break;
      case "--timeout":
        options.timeout = valueFor(index, arg);
        index += 1;
        break;
      case "--max-steps":
        options.maxSteps = valueFor(index, arg);
        index += 1;
        break;
      case "--session":
        options.session = valueFor(index, arg);
        index += 1;
        break;
      case "--permission":
        options.permission = valueFor(index, arg);
        index += 1;
        break;
      case "--no-ptc":
        options.noPtc = true;
        break;
      default:
        throw new Error(`unknown argument: ${arg}`);
    }
  }
  return options;
};

const defaultDataDir = (env = process.env) => {
  const home = nonEmpty(env.MINIMAX_HOME);
  return slashPath(resolve(home ?? join(homedir(), ".minimax")));
};

const isolatedDataDir = (sessionRoot, tmp = tmpdir()) => {
  const hash = createHash("sha256")
    .update(resolve(sessionRoot))
    .digest("hex")
    .slice(0, 16);
  return slashPath(join(tmp, "sandcastle-minimax-data", hash));
};

const resolveDataDir = (options, cwd, env = process.env, tmp = tmpdir()) => {
  const explicit = nonEmpty(options.dataDir);
  if (explicit) return slashPath(resolve(explicit));
  if (options.dataDirMode === "isolated") {
    return isolatedDataDir(cwd, tmp);
  }
  const envDir = nonEmpty(env.MINIMAX_DATA_DIR);
  return envDir ? slashPath(resolve(envDir)) : defaultDataDir(env);
};

const pruneDataDirs = (baseDir, maxAgeMs = 7 * 24 * 60 * 60 * 1000) => {
  let entries;
  try {
    entries = readdirSync(baseDir, { withFileTypes: true });
  } catch {
    return;
  }
  const now = Date.now();
  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    const path = join(baseDir, entry.name);
    try {
      if (now - statSync(path).mtimeMs > maxAgeMs) {
        rmSync(path, { recursive: true, force: true });
      }
    } catch {
      // Cleanup failure does not affect this call.
    }
  }
};

const readStdin = () =>
  new Promise((resolvePromise, reject) => {
    const chunks = [];
    process.stdin.on("data", (chunk) => {
      chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk)));
    });
    process.stdin.on("end", () => {
      resolvePromise(Buffer.concat(chunks).toString("utf8"));
    });
    process.stdin.on("error", reject);
  });

const isOwnConfig = (configFile) =>
  basename(configFile) === "config.yaml" &&
  basename(dirname(configFile)).startsWith(CONFIG_DIR_PREFIX);

const cleanupConfig = (configFile) => {
  try {
    rmSync(configFile, { force: true });
  } catch {
    // Best effort.
  }
  if (!isOwnConfig(configFile)) return;
  try {
    rmSync(dirname(configFile), { recursive: true, force: true });
  } catch {
    // Best effort; an orphaned directory is pruned by the next provider call.
  }
};

const buildMcodeArgs = (options, configFile, cwd) => {
  const args = [
    "exec",
    "--cwd",
    cwd,
    "--model",
    `custom_provider:${options.provider}/${options.model}`,
    "--permission",
    options.permission || "full",
    "--output-format",
    "stream-json",
    "--config",
    configFile,
    "--input",
    "-",
    "--input-format",
    "text",
  ];
  if (options.timeout !== null && options.timeout !== "") {
    args.push("--timeout", String(options.timeout));
  }
  if (options.maxSteps !== null && options.maxSteps !== "") {
    args.push("--max-steps", String(options.maxSteps));
  }
  if (options.session) args.push("--session", String(options.session));
  if (options.noPtc) args.push("--no-ptc");
  return args;
};

async function main() {
  let options;
  try {
    options = parseArgs(process.argv.slice(2));
  } catch (error) {
    process.stderr.write(`minimax runner: ${error.message}\n`);
    process.exitCode = 2;
    return;
  }
  const configFile = options.config;
  try {
    if (!configFile || !existsSync(configFile)) {
      throw new Error("missing --config file");
    }
    if (!options.provider || !options.model) {
      throw new Error("missing --provider or --model");
    }
    if (!options.cli) throw new Error("missing --cli");
    if (
      options.dataDirMode !== "shared" &&
      options.dataDirMode !== "isolated"
    ) {
      throw new Error(`unsupported --data-dir-mode: ${options.dataDirMode}`);
    }

    if (basename(dirname(configFile)).startsWith(CONFIG_DIR_PREFIX)) {
      try {
        writeFileSync(
          join(dirname(configFile), "owner.json"),
          `${JSON.stringify({ pid: process.pid, startedAt: new Date().toISOString() })}\n`,
          { encoding: "utf8", mode: 0o600 },
        );
      } catch {
        // The owner marker only improves crash cleanup.
      }
    }

    const cwd = process.cwd();
    const dataDir = resolveDataDir(options, cwd);
    if (options.dataDirMode === "isolated") {
      pruneDataDirs(join(tmpdir(), "sandcastle-minimax-data"));
    }
    try {
      mkdirSync(dataDir, { recursive: true });
    } catch (error) {
      throw new Error(
        `MiniMax Code 数据目录不能创建或写入：${dataDir}：${error?.message ?? error}`,
      );
    }

    const prompt = await readStdin();
    const mcodeArgs = buildMcodeArgs(options, configFile, cwd);
    const isScript = /\.(c?js|mjs)$/i.test(options.cli);
    const file = isScript ? process.execPath : options.cli;
    const args = isScript ? [options.cli, ...mcodeArgs] : mcodeArgs;
    const childEnv = {
      ...process.env,
      MCODE_OFFLINE: process.env.MCODE_OFFLINE ?? "1",
      MINIMAX_DATA_DIR: dataDir,
    };
    const child = spawn(file, args, {
      cwd,
      env: childEnv,
      stdio: ["pipe", "inherit", "inherit"],
    });
    const forwardSignal = (signal) => {
      try {
        child.kill(signal);
      } catch {
        // The tree killer may already have ended it.
      }
    };
    const handlers = new Map([
      ["SIGINT", () => forwardSignal("SIGINT")],
      ["SIGTERM", () => forwardSignal("SIGTERM")],
      ["SIGHUP", () => forwardSignal("SIGHUP")],
    ]);
    for (const [signal, handler] of handlers) {
      process.on(signal, handler);
    }
    let result;
    try {
      result = await new Promise((resolvePromise, reject) => {
        child.once("error", reject);
        child.once("close", (code, signal) => resolvePromise({ code, signal }));
        try {
          child.stdin.end(prompt);
        } catch {
          // A child that exited early closes its stdin; its exit code wins.
        }
      });
    } finally {
      for (const [signal, handler] of handlers) {
        process.off(signal, handler);
      }
    }
    if (typeof result.code === "number") {
      process.exitCode = result.code;
    } else {
      process.exitCode = 1;
    }
  } catch (error) {
    process.stderr.write(`minimax runner: ${error?.message ?? error}\n`);
    process.exitCode = process.exitCode === 2 ? 2 : 1;
  } finally {
    if (configFile) cleanupConfig(configFile);
  }
}

await main();
