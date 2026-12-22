import { spawn } from "node:child_process";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it } from "vitest";
import {
  buildMcodeConfig,
  DEFAULT_MINIMAX_MODEL,
  MINIMAX_PROVIDERS,
  minimax,
  parseMinimaxStreamLine,
  pruneOrphanedMinimaxConfigs,
  readCredentialRefs,
  resolveMinimaxDataDir,
  resolveProviderCredential,
} from "./minimax.js";
import { parseSimpleCommand } from "./sandboxes/posixSimpleCommand.js";

const runnerPath = fileURLToPath(
  new URL("./minimax-runner.mjs", import.meta.url),
);
const successFixture = readFileSync(
  new URL("../tests/fixtures/minimax-success.stream.jsonl", import.meta.url),
  "utf8",
);
const failureFixture = readFileSync(
  new URL("../tests/fixtures/minimax-failure.stream.jsonl", import.meta.url),
  "utf8",
);
const failureMessage =
  "BYOK provider custom_provider:qianwen upstream error: OpenAI API error (401): 401 status code (no body)";

const savedEnv = new Map<string, string | undefined>();
const tempDirs: string[] = [];

const setEnv = (key: string, value: string | undefined): void => {
  if (!savedEnv.has(key)) savedEnv.set(key, process.env[key]);
  if (value === undefined) delete process.env[key];
  else process.env[key] = value;
};

const makeTemp = (prefix: string): string => {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
};

const writeCredentialHome = (refs: Record<string, string> = {}): string => {
  const home = makeTemp("sandcastle-minimax-home-");
  const lines = ["version: 1", "refs:"];
  for (const [name, value] of Object.entries(refs)) {
    lines.push(`  ${name}: ${value}`);
  }
  writeFileSync(join(home, ".credentials.yaml"), `${lines.join("\n")}\n`);
  setEnv("DSH_HOME", home);
  return home;
};

const writeFakeCli = (root: string, name = "fake mcode.mjs"): string => {
  const dir = join(root, "中文 空格 工具");
  mkdirSync(dir, { recursive: true });
  const cli = join(dir, name);
  writeFileSync(
    cli,
    `import { existsSync, readFileSync, writeFileSync } from "node:fs";
const args = process.argv.slice(2);
const configIndex = args.indexOf("--config");
const configPath = configIndex >= 0 ? args[configIndex + 1] : "";
const record = {
  args,
  configPath,
  configExists: configPath ? existsSync(configPath) : false,
  configText: configPath && existsSync(configPath) ? readFileSync(configPath, "utf8") : "",
  stdin: readFileSync(0, "utf8"),
  cwd: process.cwd(),
  dataDir: process.env.MINIMAX_DATA_DIR ?? null,
  offline: process.env.MCODE_OFFLINE ?? null,
};
if (process.env.FAKE_LOG) writeFileSync(process.env.FAKE_LOG, JSON.stringify(record));
if (process.env.FAKE_STDOUT) process.stdout.write(process.env.FAKE_STDOUT);
if (process.env.FAKE_STDERR) process.stderr.write(process.env.FAKE_STDERR);
process.exit(Number(process.env.FAKE_EXIT_CODE ?? "0"));
`,
  );
  return cli;
};

interface RunResult {
  readonly code: number | null;
  readonly stdout: string;
  readonly stderr: string;
}

const runNode = (
  program: string,
  args: readonly string[],
  stdin: string,
  options: { readonly cwd: string; readonly env?: NodeJS.ProcessEnv },
): Promise<RunResult> =>
  new Promise((resolvePromise, reject) => {
    const child = spawn(program, args, {
      cwd: options.cwd,
      env: { ...process.env, ...(options.env ?? {}) },
      stdio: ["pipe", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk: string) => {
      stdout += chunk;
    });
    child.stderr.on("data", (chunk: string) => {
      stderr += chunk;
    });
    child.once("error", reject);
    child.once("close", (code) => resolvePromise({ code, stdout, stderr }));
    child.stdin.end(stdin);
  });

const argValue = (
  args: readonly string[],
  flag: string,
): string | undefined => {
  const index = args.indexOf(flag);
  return index >= 0 ? args[index + 1] : undefined;
};

afterEach(() => {
  for (const [key, value] of savedEnv) {
    if (value === undefined) delete process.env[key];
    else process.env[key] = value;
  }
  savedEnv.clear();
  for (const dir of tempDirs.splice(0)) {
    rmSync(dir, { recursive: true, force: true });
  }
});

describe("minimax provider configuration", () => {
  it("returns a host-only provider with the Sandcastle contract", () => {
    const provider = minimax("qianwen/deepseek-v4.1-flash-1214");
    expect(provider.name).toBe("minimax");
    expect(provider.captureSessions).toBe(false);
    expect(provider.env).toStrictEqual({});
    expect(provider.sessionStorage).toBeUndefined();
    expect(provider.buildInteractiveArgs).toBeUndefined();
    expect(DEFAULT_MINIMAX_MODEL).toBe("qianwen/deepseek-v4.1-flash-1214");
    expect(MINIMAX_PROVIDERS["qianwen"]?.defaultModel).toBe(
      "deepseek-v4.1-flash-1214",
    );
  });

  it("supports qianwen, opencode-go and provider overrides", () => {
    expect(() => minimax("qianwen/deepseek-v4.1-flash-1214")).not.toThrow();
    expect(() => minimax("opencode-go/deepseek-v4.1-flash")).not.toThrow();
    expect(() => minimax("qianwen")).not.toThrow();
    expect(() =>
      minimax("qianwen/deepseek-v4.1-flash", { provider: "opencode-go" }),
    ).not.toThrow();
  });

  it("rejects unknown providers, unknown models and invalid options", () => {
    expect(() => minimax("")).toThrow(/<providerId>\/<modelId>/u);
    expect(() => minimax("deepseek-v4.1-flash")).toThrow(
      /<providerId>\/<modelId>/u,
    );
    expect(() => minimax("nope/model")).toThrow(/unknown provider/u);
    expect(() => minimax("qianwen/nope")).toThrow(/has no model/u);
    expect(() =>
      minimax("qianwen/deepseek-v4.1-flash", {
        dataDirMode: "elsewhere" as "shared",
      }),
    ).toThrow(/dataDirMode must be one of/u);
    expect(() =>
      minimax("qianwen/deepseek-v4.1-flash", { maxSteps: 0 }),
    ).toThrow(/maxSteps must be a positive integer/u);
    expect(() =>
      minimax("qianwen/deepseek-v4.1-flash", { timeout: 0 }),
    ).toThrow(/timeout must be a positive duration/u);
  });
});

describe("minimax credentials and config", () => {
  it("reads the refs section of DSH credentials", () => {
    writeCredentialHome({ ALIYUN_API_KEY: "key-from-refs" });
    expect(readCredentialRefs()).toMatchObject({
      ALIYUN_API_KEY: "key-from-refs",
    });
    const credential = resolveProviderCredential("qianwen");
    expect(credential?.refName).toBe("ALIYUN_API_KEY");
    expect(credential?.key).toBe("key-from-refs");
  });

  it("prefers the process env and scans opencode-go account refs", () => {
    writeCredentialHome({
      ALIYUN_API_KEY: "key-from-refs",
      DSH_OPENCODE_GO_ACCOUNT_ABC123: "go-key-from-refs",
    });
    setEnv("ALIYUN_API_KEY", "key-from-env");
    expect(resolveProviderCredential("qianwen")?.key).toBe("key-from-env");
    const go = resolveProviderCredential("opencode-go");
    expect(go?.refName).toBe("DSH_OPENCODE_GO_ACCOUNT_ABC123");
    expect(go?.key).toBe("go-key-from-refs");
    expect(resolveProviderCredential("qianwen", { refs: {} })?.key).toBe(
      "key-from-env",
    );
  });

  it("builds a custom_provider config with model limits and readOnly policy", () => {
    const config = buildMcodeConfig({
      providerId: "qianwen",
      model: "deepseek-v4.1-flash-1214",
      apiKey: "fake-key",
    });
    expect(config).toContain(
      'defaultModel: "custom_provider:qianwen/deepseek-v4.1-flash-1214"',
    );
    expect(config).toContain('apiKey: "fake-key"');
    expect(config).toContain(
      'baseURL: "https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1"',
    );
    expect(config).toContain("context: 1048576");
    expect(config).not.toContain("read_only");

    const readOnly = buildMcodeConfig({
      providerId: "opencode-go",
      model: "deepseek-v4.1-flash",
      apiKey: "fake-key",
      readOnly: true,
    });
    expect(readOnly).toContain("tools: [read, grep, glob]");
    expect(readOnly).toContain("delegation: false");
    expect(readOnly).toContain("ptc: false");
    expect(readOnly).toContain("mode: read_only");
    expect(readOnly).toContain("output: 384000");

    expect(() =>
      buildMcodeConfig({ providerId: "nope", model: "m", apiKey: "k" }),
    ).toThrow(/不认识的 provider/u);
    expect(() =>
      buildMcodeConfig({ providerId: "qianwen", model: "nope", apiKey: "k" }),
    ).toThrow(/没有模型 nope/u);
  });

  it("resolves shared, explicit and isolated data directories", () => {
    const tmp = makeTemp("sandcastle-minimax-data-test-");
    setEnv("MINIMAX_HOME", join(tmp, "home"));
    delete process.env.MINIMAX_DATA_DIR;
    const shared = resolveMinimaxDataDir({ tmp });
    expect(shared).toContain("/home");
    const explicit = resolveMinimaxDataDir({
      dataDir: join(tmp, "explicit"),
      tmp,
    });
    expect(explicit).toContain("/explicit");
    const isolated = resolveMinimaxDataDir({
      mode: "isolated",
      sessionRoot: join(tmp, "repo-a"),
      tmp,
    });
    const same = resolveMinimaxDataDir({
      mode: "isolated",
      sessionRoot: join(tmp, "repo-a"),
      tmp,
    });
    const other = resolveMinimaxDataDir({
      mode: "isolated",
      sessionRoot: join(tmp, "repo-b"),
      tmp,
    });
    expect(isolated).toBe(same);
    expect(isolated).not.toBe(other);
    expect(isolated).toContain("/sandcastle-minimax-data/");
  });

  it("prunes orphaned config dirs without touching a live owner or other dirs", () => {
    const tmp = makeTemp("sandcastle-minimax-prune-");
    const dead = join(tmp, "sandcastle-minimax-dead");
    const live = join(tmp, "sandcastle-minimax-live");
    const unrelated = join(tmp, "other-tool");
    for (const dir of [dead, live, unrelated])
      mkdirSync(dir, { recursive: true });
    writeFileSync(
      join(dead, "owner.json"),
      JSON.stringify({ pid: 2147483647 }),
    );
    writeFileSync(
      join(live, "owner.json"),
      JSON.stringify({ pid: process.pid }),
    );
    pruneOrphanedMinimaxConfigs(tmp);
    expect(existsSync(dead)).toBe(false);
    expect(existsSync(live)).toBe(true);
    expect(existsSync(unrelated)).toBe(true);
  });
});

describe("minimax buildPrintCommand and runner", () => {
  it("runs through the bundled runner with stdin, config cleanup and exit passthrough", async () => {
    writeCredentialHome({ ALIYUN_API_KEY: "fake-key-runner" });
    delete process.env.ALIYUN_API_KEY;
    const root = makeTemp("sandcastle-minimax-run-");
    const cwd = join(root, "中文 空格 仓库");
    mkdirSync(cwd, { recursive: true });
    const cli = writeFakeCli(root);
    const log = join(root, "fake-log.json");
    const provider = minimax("qianwen/deepseek-v4.1-flash-1214", {
      cli,
      node: process.execPath,
      runner: runnerPath,
      dataDirMode: "isolated",
      timeout: "45s",
      maxSteps: 3,
      noPtc: true,
    });
    const prompt = "Do the fixture task\nwith two lines";
    const print = provider.buildPrintCommand({
      prompt,
      dangerouslySkipPermissions: true,
    });
    expect(print.stdin).toBe(prompt);
    const parsed = parseSimpleCommand(print.command);
    expect(parsed).toBeDefined();
    const argv = parsed!.argv;
    const configPath = argValue(argv, "--config")!;
    expect(configPath).toContain("sandcastle-minimax-");
    expect(existsSync(configPath)).toBe(true);
    if (process.platform !== "win32") {
      expect(statSync(configPath).mode & 0o777).toBe(0o600);
    }
    const configText = readFileSync(configPath, "utf8");
    expect(configText).toContain('apiKey: "fake-key-runner"');
    expect(configText).toContain("custom_provider");
    expect(argValue(argv, "--permission")).toBe("full");
    expect(argv).toContain("--no-ptc");

    const result = await runNode(argv[0]!, argv.slice(1), print.stdin ?? "", {
      cwd,
      env: {
        FAKE_LOG: log,
        FAKE_STDOUT: successFixture,
        FAKE_EXIT_CODE: "0",
      },
    });
    expect(result.code).toBe(0);
    expect(result.stdout).toBe(successFixture);
    const record = JSON.parse(readFileSync(log, "utf8")) as {
      args: string[];
      configPath: string;
      configExists: boolean;
      configText: string;
      stdin: string;
      cwd: string;
      dataDir: string;
      offline: string;
    };
    expect(record.configExists).toBe(true);
    expect(record.configText).toContain('apiKey: "fake-key-runner"');
    expect(record.stdin).toBe(prompt);
    expect(record.cwd).toBe(cwd);
    expect(record.offline).toBe("1");
    expect(record.args.slice(0, 10)).toStrictEqual([
      "exec",
      "--cwd",
      cwd,
      "--model",
      "custom_provider:qianwen/deepseek-v4.1-flash-1214",
      "--permission",
      "full",
      "--output-format",
      "stream-json",
      "--config",
    ]);
    expect(record.args).toContain("--input");
    expect(record.args).toContain("-");
    expect(record.args).toContain("--input-format");
    expect(argValue(record.args, "--timeout")).toBe("45s");
    expect(argValue(record.args, "--max-steps")).toBe("3");
    expect(record.args).toContain("--no-ptc");
    expect(record.args).not.toContain(prompt);
    expect(record.args).not.toContain("--session");
    expect(record.dataDir).toContain("/sandcastle-minimax-data/");
    expect(existsSync(configPath)).toBe(false);
    expect(existsSync(dirname(configPath))).toBe(false);
  });

  it("passes resumeSession as --session and rejects forkSession", () => {
    writeCredentialHome({ ALIYUN_API_KEY: "fake-key-session" });
    delete process.env.ALIYUN_API_KEY;
    const root = makeTemp("sandcastle-minimax-session-");
    const provider = minimax("qianwen/deepseek-v4.1-flash-1214", {
      cli: writeFakeCli(root),
      node: process.execPath,
      runner: runnerPath,
    });
    const resumed = provider.buildPrintCommand({
      prompt: "resume it",
      dangerouslySkipPermissions: true,
      resumeSession: "mvs_existing",
    });
    const parsed = parseSimpleCommand(resumed.command);
    expect(parsed).toBeDefined();
    expect(argValue(parsed!.argv, "--session")).toBe("mvs_existing");
    rmSync(dirname(argValue(parsed!.argv, "--config")!), {
      recursive: true,
      force: true,
    });
    expect(() =>
      provider.buildPrintCommand({
        prompt: "fork it",
        dangerouslySkipPermissions: true,
        resumeSession: "mvs_existing",
        forkSession: true,
      }),
    ).toThrow(/cannot fork a session/u);
  });

  it("uses the shared desktop data dir by default and readOnly policy when asked", async () => {
    writeCredentialHome({ ALIYUN_API_KEY: "fake-key-readonly" });
    delete process.env.ALIYUN_API_KEY;
    const root = makeTemp("sandcastle-minimax-readonly-");
    const cwd = join(root, "work");
    mkdirSync(cwd, { recursive: true });
    const home = join(root, "minimax 主目录");
    setEnv("MINIMAX_HOME", home);
    delete process.env.MINIMAX_DATA_DIR;
    const cli = writeFakeCli(root);
    const log = join(root, "fake-log.json");
    const provider = minimax("qianwen/deepseek-v4.1-flash-1214", {
      cli,
      node: process.execPath,
      runner: runnerPath,
      readOnly: true,
    });
    const print = provider.buildPrintCommand({
      prompt: "read only",
      dangerouslySkipPermissions: true,
    });
    const parsed = parseSimpleCommand(print.command)!;
    const argv = parsed.argv;
    const configPath = argValue(argv, "--config")!;
    const configText = readFileSync(configPath, "utf8");
    expect(configText).toContain("tools: [read, grep, glob]");
    expect(configText).toContain("mode: read_only");
    expect(argValue(argv, "--permission")).toBe("smart");
    expect(argv).toContain("--no-ptc");
    const result = await runNode(argv[0]!, argv.slice(1), print.stdin ?? "", {
      cwd,
      env: { FAKE_LOG: log, FAKE_STDOUT: "ok\n", FAKE_EXIT_CODE: "7" },
    });
    expect(result.code).toBe(7);
    expect(result.stdout).toBe("ok\n");
    const record = JSON.parse(readFileSync(log, "utf8")) as {
      args: string[];
      dataDir: string;
    };
    expect(argValue(record.args, "--permission")).toBe("smart");
    expect(record.args).toContain("--no-ptc");
    expect(record.dataDir).toContain("minimax 主目录");
    expect(existsSync(configPath)).toBe(false);
  });

  it("throws a readable error without creating a temp config when the key is missing", () => {
    writeCredentialHome({});
    delete process.env.ALIYUN_API_KEY;
    const root = makeTemp("sandcastle-minimax-nokey-");
    const provider = minimax("qianwen/deepseek-v4.1-flash-1214", {
      cli: writeFakeCli(root),
      node: process.execPath,
      runner: runnerPath,
    });
    expect(() =>
      provider.buildPrintCommand({
        prompt: "needs a key",
        dangerouslySkipPermissions: true,
      }),
    ).toThrow(/ALIYUN_API_KEY/u);
  });

  it("runs the bundled runner directly with Chinese/space paths and cleans up after failure", async () => {
    const root = makeTemp("sandcastle-minimax-runner-");
    const cwd = join(root, "中文 空格 仓库");
    mkdirSync(cwd, { recursive: true });
    const cli = writeFakeCli(root);
    const log = join(root, "runner-log.json");
    const configDir = makeTemp("sandcastle-minimax-");
    const configPath = join(configDir, "config.yaml");
    writeFileSync(configPath, "defaultModel: test\n");
    const result = await runNode(
      process.execPath,
      [
        runnerPath,
        "--config",
        configPath,
        "--provider",
        "qianwen",
        "--model",
        "deepseek-v4.1-flash-1214",
        "--cli",
        cli,
        "--data-dir-mode",
        "shared",
        "--data-dir",
        join(root, "data 目录"),
        "--permission",
        "full",
      ],
      "prompt from stdin",
      {
        cwd,
        env: {
          FAKE_LOG: log,
          FAKE_STDERR: "fake failed\n",
          FAKE_EXIT_CODE: "9",
        },
      },
    );
    expect(result.code).toBe(9);
    expect(result.stderr).toBe("fake failed\n");
    const record = JSON.parse(readFileSync(log, "utf8")) as {
      stdin: string;
      dataDir: string;
      args: string[];
    };
    expect(record.stdin).toBe("prompt from stdin");
    expect(record.dataDir).toContain("data 目录");
    expect(argValue(record.args, "--cwd")).toBe(cwd);
    expect(existsSync(configPath)).toBe(false);
    expect(existsSync(configDir)).toBe(false);
  });
});

describe("minimax stream parsing", () => {
  it("maps the recorded success stream: text deltas, tool calls, session, usage and result", () => {
    const lines = successFixture.split(/\r?\n/u).filter(Boolean);
    const parsed = lines.map((line) => parseMinimaxStreamLine(line));
    const session = { type: "session_id", sessionId: "mvs_fixture_success" };
    expect(parsed[0]).toStrictEqual([session]);
    expect(parsed[3]).toStrictEqual([session]);
    expect(parsed[4]).toStrictEqual([session]);
    expect(parsed[5]).toStrictEqual([
      session,
      { type: "tool_call", name: "run_code", args: "Write marker" },
    ]);
    expect(parsed[6]).toStrictEqual([session, { type: "text", text: "WORK" }]);
    expect(parsed[7]).toStrictEqual([session, { type: "text", text: "_DONE" }]);
    expect(parsed[8]).toStrictEqual([session]);
    expect(parsed[9]).toStrictEqual([
      session,
      {
        type: "usage",
        usage: {
          inputTokens: 17996,
          cacheCreationInputTokens: 0,
          cacheReadInputTokens: 17920,
          outputTokens: 365,
        },
      },
    ]);
    expect(parsed[10]).toStrictEqual([
      session,
      { type: "result", result: "WORK_DONE" },
      {
        type: "usage",
        usage: {
          inputTokens: 17996,
          cacheCreationInputTokens: 0,
          cacheReadInputTokens: 17920,
          outputTokens: 365,
        },
      },
    ]);
  });

  it("maps the recorded failure stream to error events with the same session id", () => {
    const lines = failureFixture.split(/\r?\n/u).filter(Boolean);
    const parsed = lines.map((line) => parseMinimaxStreamLine(line));
    const session = { type: "session_id", sessionId: "mvs_fixture_failure" };
    expect(parsed[3]).toStrictEqual([
      session,
      { type: "error", message: failureMessage },
    ]);
    expect(parsed[4]).toStrictEqual([
      session,
      { type: "error", message: failureMessage },
    ]);
  });

  it("handles bare exec.result, unknown usage fields, logs and unrecognised events", () => {
    expect(parseMinimaxStreamLine("INFO: hello")).toStrictEqual([]);
    expect(parseMinimaxStreamLine("not json")).toStrictEqual([]);
    expect(
      parseMinimaxStreamLine(JSON.stringify({ type: "unknown.future" })),
    ).toStrictEqual([]);
    expect(
      parseMinimaxStreamLine(
        JSON.stringify({
          type: "exec.result",
          sessionId: "mvs_bare",
          status: "succeeded",
          output: "bare output",
          usage: { inputTokens: 3, outputTokens: 4 },
        }),
      ),
    ).toStrictEqual([
      { type: "session_id", sessionId: "mvs_bare" },
      { type: "result", result: "bare output" },
      {
        type: "usage",
        usage: {
          inputTokens: 3,
          cacheCreationInputTokens: 0,
          cacheReadInputTokens: 0,
          outputTokens: 4,
        },
      },
    ]);
    expect(
      parseMinimaxStreamLine(
        JSON.stringify({
          type: "exec.failed",
          sessionId: "mvs_failed",
          error: { message: "boom" },
        }),
      ),
    ).toStrictEqual([
      { type: "session_id", sessionId: "mvs_failed" },
      { type: "error", message: "boom" },
    ]);
    expect(
      parseMinimaxStreamLine(
        JSON.stringify({
          type: "exec.completed",
          result: { status: "failed", error: { message: "bad key" } },
        }),
      ),
    ).toStrictEqual([{ type: "error", message: "bad key" }]);
  });

  it("maps tool call input commands and JSON fallback args", () => {
    expect(
      parseMinimaxStreamLine(
        JSON.stringify({
          type: "item.completed",
          item: {
            type: "tool_call",
            toolCall: {
              name: "bash",
              status: 2,
              input: { command: "npm test" },
            },
          },
        }),
      ),
    ).toStrictEqual([{ type: "tool_call", name: "bash", args: "npm test" }]);
    expect(
      parseMinimaxStreamLine(
        JSON.stringify({
          type: "item.completed",
          item: {
            type: "tool_call",
            toolCall: { name: "custom", status: 2, input: { nested: 1 } },
          },
        }),
      ),
    ).toStrictEqual([
      { type: "tool_call", name: "custom", args: '{"nested":1}' },
    ]);
  });
});
