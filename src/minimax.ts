import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  chmodSync,
  existsSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { homedir, tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type {
  AgentCommandOptions,
  AgentProvider,
  IterationUsage,
  ParsedStreamEvent,
  PrintCommand,
} from "./AgentProvider.js";
import { shellEscape } from "./AgentProvider.js";
import { ForkNotSupportedError } from "./errors.js";

/** The default MiniMax model used by the factory when none is named. */
export const DEFAULT_MINIMAX_MODEL = "qianwen/deepseek-v4.1-flash-1214";

/** A provider preset that the MiniMax Code CLI can expose as custom_provider. */
export interface MinimaxProviderPreset {
  readonly api: string;
  readonly baseURL: string;
  readonly apiKeyRef?: string;
  readonly apiKeyRefPattern?: RegExp;
  readonly defaultModel: string;
  readonly models: Readonly<
    Record<
      string,
      {
        readonly context: number;
        readonly output?: number;
      }
    >
  >;
}

/**
 * Known provider definitions, matching the DSH MiniMax adapter. A new provider
 * is one entry here; its credential is read from the process env or from the
 * refs section of `$DSH_HOME/.credentials.yaml`.
 */
export const MINIMAX_PROVIDERS: Readonly<
  Record<string, MinimaxProviderPreset>
> = Object.freeze({
  qianwen: Object.freeze({
    api: "openai-responses",
    baseURL: "https://token-plan.maas.qianwenaiapi.com/compatible-mode/v1",
    apiKeyRef: "ALIYUN_API_KEY",
    defaultModel: "deepseek-v4.1-flash-1214",
    models: Object.freeze({
      "deepseek-v4.1-flash-1214": Object.freeze({ context: 1048576 }),
      "deepseek-v4.1-flash": Object.freeze({ context: 1048576 }),
    }),
  }),
  "opencode-go": Object.freeze({
    api: "openai-completions",
    baseURL: "https://opencode.ai/inference/go/openai/v1",
    apiKeyRefPattern: /^DSH_OPENCODE_GO_ACCOUNT_[A-Z0-9_]+$/,
    defaultModel: "deepseek-v4.1-flash",
    models: Object.freeze({
      "deepseek-v4.1-flash": Object.freeze({
        context: 1000000,
        output: 384000,
      }),
    }),
  }),
});

export type MinimaxDataDirMode = "shared" | "isolated";

/** The supported MiniMax data directory modes. */
export const MINIMAX_DATA_DIR_MODES: readonly MinimaxDataDirMode[] =
  Object.freeze(["shared", "isolated"]);

/** Options for `minimax()`. */
export interface MinimaxOptions {
  /** Override the provider id embedded in the model string. */
  readonly provider?: string;
  /** Path to the mcode CLI (a JS entry is launched through Node). */
  readonly cli?: string;
  /** Node binary used to launch the runner and the mcode CLI. */
  readonly node?: string;
  /** Explicit MiniMax Code data directory. */
  readonly dataDir?: string;
  /** Where MiniMax stores sessions. Default: `shared`. */
  readonly dataDirMode?: MinimaxDataDirMode;
  /** Optional `--timeout` duration passed to mcode exec. */
  readonly timeout?: string | number;
  /** Optional `--max-steps` value passed to mcode exec. */
  readonly maxSteps?: number;
  /** Disable Programmatic Tool Calling for this run. */
  readonly noPtc?: boolean;
  /** Runner script to use instead of the bundled one. */
  readonly runner?: string;
  /** Run with the read-only tool policy from the DSH adapter. */
  readonly readOnly?: boolean;
  /** Permission policy passed to mcode. Default: `full`. */
  readonly permission?: "full" | "smart" | "off";
}

/** Find the mcode CLI from env overrides, the global npm install, or PATH. */
export const resolveMcode = (env: NodeJS.ProcessEnv = process.env): string => {
  const explicit = env.AGENT_MCODE_CLI ?? env.MCODE_CLI;
  if (explicit) return explicit;
  if (process.platform === "win32") {
    const js = join(
      homedir(),
      "AppData",
      "Roaming",
      "npm",
      "node_modules",
      "@minimax-ai",
      "code",
      "cli.js",
    );
    if (existsSync(js)) return js;
  }
  try {
    const out = execFileSync(
      process.platform === "win32" ? "where.exe" : "which",
      ["mcode"],
      { encoding: "utf8", windowsHide: true, timeout: 10_000 },
    );
    const first = out
      .split(/\r?\n/u)
      .map((line) => line.trim())
      .filter(Boolean)[0];
    if (first) return first;
  } catch {
    // mcode is not installed on PATH; the spawn error explains it later.
  }
  return "mcode";
};

/**
 * Resolve the Node that should launch the mcode JS entry. The desktop host's
 * embedded Node can have a different ABI from the global native modules
 * (better-sqlite3), so the CLI uses the Node on PATH, not process.execPath.
 */
export const resolveMcodeNode = (
  env: NodeJS.ProcessEnv = process.env,
): string => {
  const explicit = String(env.AGENT_MCODE_NODE ?? env.MCODE_NODE ?? "").trim();
  if (explicit) return explicit;
  try {
    const out = execFileSync(
      process.platform === "win32" ? "where.exe" : "which",
      ["node"],
      { encoding: "utf8", windowsHide: true, timeout: 10_000 },
    );
    const first = out
      .split(/\r?\n/u)
      .map((line) => line.trim())
      .filter(Boolean)[0];
    if (first) return first;
  } catch {
    // Spawn will resolve `node` through PATH.
  }
  return "node";
};

const slashPath = (path: string): string => path.replaceAll("\\", "/");

const nonEmpty = (value: string | undefined): string | null => {
  const trimmed = value?.trim();
  return trimmed ? trimmed : null;
};

/** The desktop MiniMax data directory: MINIMAX_HOME or ~/.minimax. */
export const defaultMinimaxDataDir = (
  env: NodeJS.ProcessEnv = process.env,
): string => {
  const home = nonEmpty(env.MINIMAX_HOME);
  return slashPath(resolve(home ?? join(homedir(), ".minimax")));
};

/**
 * The isolated data directory for one session root. The path is short and in
 * the system temp dir on purpose: MiniMax's SQLite backup appends a suffix, and
 * long Windows paths fail with "Local runtime database backup failed".
 */
export const minimaxIsolatedDataDir = (
  sessionRoot: string,
  tmp: string = tmpdir(),
): string => {
  const hash = createHash("sha256")
    .update(resolve(sessionRoot))
    .digest("hex")
    .slice(0, 16);
  return slashPath(join(tmp, "sandcastle-minimax-data", hash));
};

/** Resolve the data directory for a call using the shared/isolated policy. */
export const resolveMinimaxDataDir = ({
  mode = "shared",
  dataDir,
  env = process.env,
  sessionRoot = process.cwd(),
  tmp = tmpdir(),
}: {
  readonly mode?: MinimaxDataDirMode;
  readonly dataDir?: string;
  readonly env?: NodeJS.ProcessEnv;
  readonly sessionRoot?: string;
  readonly tmp?: string;
} = {}): string => {
  const explicit = nonEmpty(dataDir);
  if (explicit) return slashPath(resolve(explicit));
  if (mode === "isolated") return minimaxIsolatedDataDir(sessionRoot, tmp);
  const envDir = nonEmpty(env.MINIMAX_DATA_DIR);
  return envDir ? slashPath(resolve(envDir)) : defaultMinimaxDataDir(env);
};

/** Read the refs section of `$DSH_HOME/.credentials.yaml`. */
export const readCredentialRefs = ({
  env = process.env,
}: {
  readonly env?: NodeJS.ProcessEnv;
} = {}): Record<string, string> => {
  const home = nonEmpty(env.DSH_HOME) ?? join(homedir(), ".dsh");
  const file = join(home, ".credentials.yaml");
  let text: string;
  try {
    text = readFileSync(file, "utf8");
  } catch {
    return {};
  }
  const lines = text.split(/\r?\n/u);
  const start = lines.findIndex((line) => /^refs:\s*$/u.test(line));
  if (start < 0) return {};
  const refs: Record<string, string> = {};
  for (const line of lines.slice(start + 1)) {
    if (/^\S/u.test(line)) break;
    const match = /^\s{2}([A-Za-z0-9_]+):\s*(.*)$/u.exec(line);
    if (!match) continue;
    let value = match[2]?.trim() ?? "";
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1);
    }
    if (value && match[1]) refs[match[1]] = value;
  }
  return refs;
};

/** Resolve the API key and ref name for a provider id without logging it. */
export const resolveProviderCredential = (
  providerId: string,
  {
    env = process.env,
    refs,
  }: {
    readonly env?: NodeJS.ProcessEnv;
    readonly refs?: Record<string, string>;
  } = {},
): {
  readonly refName: string;
  readonly key: string | null;
  readonly preset: MinimaxProviderPreset;
} | null => {
  const preset = MINIMAX_PROVIDERS[providerId];
  if (!preset) return null;
  const all = refs ?? readCredentialRefs({ env });
  let refName: string | null = null;
  if (preset.apiKeyRef && (env[preset.apiKeyRef] || all[preset.apiKeyRef])) {
    refName = preset.apiKeyRef;
  }
  if (!refName && preset.apiKeyRefPattern) {
    const pattern = preset.apiKeyRefPattern;
    const names = [...Object.keys(env), ...Object.keys(all)];
    refName = names.find((name) => pattern.test(name)) ?? null;
  }
  const value = refName ? env[refName] || all[refName] : undefined;
  return {
    refName: refName ?? preset.apiKeyRef ?? "(未配置)",
    key: value ? String(value) : null,
    preset,
  };
};

const yamlString = (value: string): string => JSON.stringify(String(value));

/** Build the temporary mcode Runtime config for one call. */
export const buildMcodeConfig = ({
  providerId,
  model,
  apiKey,
  readOnly = false,
}: {
  readonly providerId: string;
  readonly model: string;
  readonly apiKey: string;
  readonly readOnly?: boolean;
}): string => {
  const preset = MINIMAX_PROVIDERS[providerId];
  if (!preset) {
    throw new Error(
      `MiniMax Code 适配器不认识的 provider：${providerId || "(未配置)"}（只认 ${Object.keys(MINIMAX_PROVIDERS).join(" / ")}）`,
    );
  }
  const definition = preset.models[model];
  if (!definition) {
    throw new Error(
      `provider ${providerId} 没有模型 ${model || "(未配置)"} 的定义（已知：${Object.keys(preset.models).join("、")}）`,
    );
  }
  const lines = [
    `defaultModel: ${yamlString(`custom_provider:${providerId}/${model}`)}`,
    "custom_provider:",
    `  ${yamlString(providerId)}:`,
    `    name: ${yamlString(providerId)}`,
    "    kind: custom",
    "    enabled: true",
    `    api: ${yamlString(preset.api)}`,
    "    options:",
    `      apiKey: ${yamlString(apiKey)}`,
    `      baseURL: ${yamlString(preset.baseURL)}`,
    "      authMode: api-key",
    "    models:",
  ];
  for (const [modelId, modelDefinition] of Object.entries(preset.models)) {
    lines.push(`      ${yamlString(modelId)}:`);
    lines.push("        limit:");
    lines.push(`          context: ${modelDefinition.context}`);
    if (modelDefinition.output !== undefined) {
      lines.push(`          output: ${modelDefinition.output}`);
    }
    lines.push("        reasoning: true");
    lines.push("        thinking_config:");
    lines.push("          mode: switchable");
    lines.push('          default_value: "true"');
  }
  if (readOnly) {
    lines.push("agents:");
    lines.push("  default:");
    lines.push("    tools: [read, grep, glob]");
    lines.push("    builtinTools: []");
    lines.push("    features:");
    lines.push("      mavis: false");
    lines.push("      delegation: false");
    lines.push("      webSearch: false");
    lines.push("beta:");
    lines.push("  ptc: false");
    lines.push("  ptcScripts: false");
    lines.push("  ptcStore: false");
    lines.push("sandbox:");
    lines.push("  enabled: true");
    lines.push("  filesystem:");
    lines.push("    policy:");
    lines.push("      mode: read_only");
  }
  return `${lines.join("\n")}\n`;
};

const CONFIG_DIR_PREFIX = "sandcastle-minimax-";

const processAlive = (pid: number): boolean => {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === "EPERM";
  }
};

/**
 * Remove temporary config directories left behind when a runner was killed
 * before its finally block could run. Only directories owned by this provider
 * are touched. A live runner's directory is kept.
 */
export const pruneOrphanedMinimaxConfigs = (
  tmp: string = tmpdir(),
  maxAgeMs: number = 24 * 60 * 60 * 1000,
): void => {
  let entries;
  try {
    entries = readdirSync(tmp, { withFileTypes: true });
  } catch {
    return;
  }
  const now = Date.now();
  for (const entry of entries) {
    if (!entry.isDirectory() || !entry.name.startsWith(CONFIG_DIR_PREFIX)) {
      continue;
    }
    const dir = join(tmp, entry.name);
    try {
      let ownerPid: number | null = null;
      const ownerFile = join(dir, "owner.json");
      if (existsSync(ownerFile)) {
        try {
          const owner = JSON.parse(readFileSync(ownerFile, "utf8")) as {
            pid?: unknown;
          };
          if (typeof owner.pid === "number") ownerPid = owner.pid;
        } catch {
          // A malformed owner file is treated as no live owner.
        }
      }
      const staleByAge = now - statSync(dir).mtimeMs > maxAgeMs;
      if (ownerPid !== null ? !processAlive(ownerPid) : staleByAge) {
        rmSync(dir, { recursive: true, force: true });
      }
    } catch {
      // A directory that cannot be checked or removed is left for next time.
    }
  }
};

const writeTempConfig = (configText: string): string => {
  const dir = mkdtempSync(join(tmpdir(), CONFIG_DIR_PREFIX));
  const file = join(dir, "config.yaml");
  try {
    writeFileSync(file, configText, { encoding: "utf8", mode: 0o600 });
    try {
      chmodSync(file, 0o600);
    } catch {
      // Windows has no POSIX mode; best effort.
    }
    return file;
  } catch (error) {
    rmSync(dir, { recursive: true, force: true });
    throw error;
  }
};

interface ParsedMinimaxModel {
  readonly providerId: string;
  readonly modelId: string;
  readonly preset: MinimaxProviderPreset;
}

const parseMinimaxModel = (
  model: string,
  providerOverride?: string,
): ParsedMinimaxModel => {
  const trimmed = String(model ?? "").trim();
  if (!trimmed) {
    throw new Error(
      `minimax(): model must be <providerId>/<modelId> (for example ${DEFAULT_MINIMAX_MODEL})`,
    );
  }
  const slash = trimmed.indexOf("/");
  let embeddedProvider = "";
  let modelId = trimmed;
  if (slash >= 0) {
    embeddedProvider = trimmed.slice(0, slash);
    modelId = trimmed.slice(slash + 1);
  }
  let providerId = (providerOverride ?? embeddedProvider).trim();
  if (slash < 0 && !providerOverride && MINIMAX_PROVIDERS[trimmed]) {
    providerId = trimmed;
    modelId = MINIMAX_PROVIDERS[trimmed]!.defaultModel;
  }
  if (!providerId) {
    throw new Error(
      `minimax(): model must be <providerId>/<modelId> (for example ${DEFAULT_MINIMAX_MODEL})`,
    );
  }
  const preset = MINIMAX_PROVIDERS[providerId];
  if (!preset) {
    throw new Error(
      `minimax(): unknown provider "${providerId}" (known: ${Object.keys(MINIMAX_PROVIDERS).join(", ")})`,
    );
  }
  if (!modelId.trim()) {
    throw new Error(`minimax(): model must include a model id after "/"`);
  }
  if (!preset.models[modelId]) {
    throw new Error(
      `minimax(): provider "${providerId}" has no model "${modelId}" (known: ${Object.keys(preset.models).join(", ")})`,
    );
  }
  return { providerId, modelId, preset };
};

const defaultRunnerPath = (): string =>
  fileURLToPath(new URL("./minimax-runner.mjs", import.meta.url));

const toolArgs = (toolCall: Record<string, unknown>): string => {
  const input = toolCall["input"];
  if (typeof input === "string") return input;
  if (typeof input !== "object" || input === null) return "";
  for (const field of [
    "command",
    "path",
    "file_path",
    "query",
    "url",
    "skill",
    "description",
    "code",
  ]) {
    const value = Reflect.get(input, field);
    if (typeof value === "string") return value;
  }
  try {
    return JSON.stringify(input);
  } catch {
    return "";
  }
};

const extractErrorMessage = (value: unknown): string | null => {
  if (typeof value === "string") return nonEmpty(value);
  if (typeof value !== "object" || value === null) return null;
  const error = Reflect.get(value, "error");
  if (typeof error === "string") return nonEmpty(error);
  if (typeof error === "object" && error !== null) {
    for (const candidate of [
      Reflect.get(error, "message"),
      Reflect.get(error, "error"),
    ]) {
      if (typeof candidate === "string" && candidate.trim()) {
        return candidate.trim();
      }
    }
  }
  for (const candidate of [
    Reflect.get(value, "message"),
    Reflect.get(value, "detail"),
  ]) {
    if (typeof candidate === "string" && candidate.trim()) {
      return candidate.trim();
    }
  }
  return null;
};

const toUsage = (usage: unknown): IterationUsage | null => {
  if (typeof usage !== "object" || usage === null) return null;
  const numberAt = (keys: readonly string[]): number => {
    for (const key of keys) {
      const value = Reflect.get(usage, key);
      if (typeof value === "number" && Number.isFinite(value)) return value;
    }
    return 0;
  };
  return {
    inputTokens: numberAt(["inputTokens"]),
    cacheCreationInputTokens: numberAt([
      "cacheCreationInputTokens",
      "cacheCreationTokens",
      "cacheWriteTokens",
    ]),
    cacheReadInputTokens: numberAt(["cacheReadInputTokens", "cacheReadTokens"]),
    outputTokens: numberAt(["outputTokens"]),
  };
};

/**
 * Parse one line of `mcode exec --output-format stream-json`.
 *
 * Verified against mcode's actual stream:
 * - assistant text: item.started / item.updated with item.type "agent_message"
 *   and item.contentDelta;
 * - tool calls: item.completed with item.type "tool_call" and item.toolCall;
 * - final output: exec.completed.result.output (or a bare exec.result.output);
 * - failures: turn.failed / exec.failed / error and a non-succeeded result;
 * - session id and usage ride on the events that carry them.
 */
export const parseMinimaxStreamLine = (line: string): ParsedStreamEvent[] => {
  if (!line.startsWith("{")) return [];
  let record: Record<string, unknown>;
  try {
    const parsed: unknown = JSON.parse(line);
    if (typeof parsed !== "object" || parsed === null) return [];
    record = parsed as Record<string, unknown>;
  } catch {
    return [];
  }
  const type = record["type"];
  if (typeof type !== "string") return [];

  const result =
    typeof record["result"] === "object" && record["result"] !== null
      ? (record["result"] as Record<string, unknown>)
      : null;
  const rawSessionId =
    record["sessionId"] ??
    record["session_id"] ??
    (result ? (result["sessionId"] ?? result["session_id"]) : undefined);
  const events: ParsedStreamEvent[] = [];
  if (typeof rawSessionId === "string" && rawSessionId !== "") {
    events.push({ type: "session_id", sessionId: rawSessionId });
  }
  const usage = toUsage(record["usage"] ?? result?.["usage"]);

  if (type === "exec.completed" || type === "exec.result") {
    const target = type === "exec.completed" ? result : record;
    if (!target) {
      // Still surface usage/session metadata when a result is absent.
      if (usage) events.push({ type: "usage", usage });
      return events;
    }
    const status = target["status"];
    if (status !== undefined && status !== "succeeded") {
      const message =
        extractErrorMessage(target) ??
        "MiniMax exec failed without an error message";
      events.push({ type: "error", message });
    } else if (status === "succeeded" && typeof target["output"] === "string") {
      events.push({ type: "result", result: target["output"] });
    }
    if (usage) events.push({ type: "usage", usage });
    return events;
  }

  if (type === "turn.failed" || type === "exec.failed" || type === "error") {
    const message = extractErrorMessage(record) ?? "MiniMax reported a failure";
    events.push({ type: "error", message });
    if (usage) events.push({ type: "usage", usage });
    return events;
  }

  if (type === "turn.completed") {
    if (usage) events.push({ type: "usage", usage });
    return events;
  }

  if (
    type === "exec.started" ||
    type === "session.started" ||
    type === "turn.started"
  ) {
    return events;
  }

  if (
    type === "item.started" ||
    type === "item.updated" ||
    type === "item.completed"
  ) {
    const item =
      typeof record["item"] === "object" && record["item"] !== null
        ? (record["item"] as Record<string, unknown>)
        : null;
    if (!item) return events;
    const itemType = item["type"];
    if (
      (type === "item.started" || type === "item.updated") &&
      itemType === "agent_message" &&
      typeof item["contentDelta"] === "string" &&
      item["contentDelta"] !== ""
    ) {
      events.push({ type: "text", text: item["contentDelta"] });
    }
    if (type === "item.completed" && itemType === "tool_call") {
      const toolCall =
        typeof item["toolCall"] === "object" && item["toolCall"] !== null
          ? (item["toolCall"] as Record<string, unknown>)
          : null;
      const name = toolCall?.["name"];
      if (typeof name === "string" && name !== "") {
        events.push({
          type: "tool_call",
          name,
          args: toolCall ? toolArgs(toolCall) : "",
        });
      }
    }
    if (usage) events.push({ type: "usage", usage });
    return events;
  }

  // Unrecognised event types are ignored.
  return [];
};

/**
 * The agent provider for MiniMax Code, running the given
 * `<providerId>/<modelId>` through the bundled host runner.
 */
export const minimax = (
  model: string,
  options?: MinimaxOptions,
): AgentProvider => {
  const parsed = parseMinimaxModel(model, options?.provider);
  const dataDirMode = options?.dataDirMode ?? "shared";
  if (!MINIMAX_DATA_DIR_MODES.includes(dataDirMode)) {
    throw new Error(
      `minimax(): dataDirMode must be one of ${MINIMAX_DATA_DIR_MODES.join(", ")} (received "${String(dataDirMode)}")`,
    );
  }
  const maxSteps = options?.maxSteps;
  if (
    maxSteps !== undefined &&
    (!Number.isInteger(maxSteps) || maxSteps <= 0)
  ) {
    throw new Error(
      `minimax(): maxSteps must be a positive integer (received ${String(maxSteps)})`,
    );
  }
  const timeout = options?.timeout;
  if (timeout !== undefined && timeout !== "") {
    if (
      typeof timeout === "number" &&
      (!Number.isFinite(timeout) || timeout <= 0)
    ) {
      throw new Error(
        `minimax(): timeout must be a positive duration (received ${String(timeout)})`,
      );
    }
    if (typeof timeout !== "number" && !String(timeout).trim()) {
      throw new Error("minimax(): timeout must not be empty");
    }
  }
  const permission = options?.readOnly
    ? "smart"
    : (options?.permission ?? "full");
  const noPtc = options?.noPtc === true || options?.readOnly === true;
  const explicitDataDir = nonEmpty(options?.dataDir);
  const runnerPath = options?.runner
    ? resolve(options.runner)
    : defaultRunnerPath();

  return {
    name: "minimax",
    env: {},
    captureSessions: false,

    buildPrintCommand(commandOptions: AgentCommandOptions): PrintCommand {
      if (commandOptions.forkSession === true) {
        throw new ForkNotSupportedError({
          message:
            "MiniMax cannot fork a session: its CLI resumes with --session but has no fork. Use resume() to continue the session in place.",
          agentProvider: "minimax",
        });
      }
      pruneOrphanedMinimaxConfigs();
      const credential = resolveProviderCredential(parsed.providerId);
      if (!credential?.key) {
        throw new Error(
          `MiniMax Code 的 ${parsed.providerId} 找不到 API key：DSH 凭据 refs 里没有 ${credential?.refName ?? "(未配置)"}（在 DSH 里配好该 key 后重试）`,
        );
      }
      const configText = buildMcodeConfig({
        providerId: parsed.providerId,
        model: parsed.modelId,
        apiKey: credential.key,
        readOnly: options?.readOnly === true,
      });
      const configFile = writeTempConfig(configText);
      try {
        const cli = options?.cli ?? resolveMcode();
        const nodeBinary = options?.node ?? resolveMcodeNode();
        const runnerArgs = [
          runnerPath,
          "--config",
          configFile,
          "--provider",
          parsed.providerId,
          "--model",
          parsed.modelId,
          "--cli",
          cli,
          "--data-dir-mode",
          dataDirMode,
          ...(explicitDataDir ? ["--data-dir", resolve(explicitDataDir)] : []),
          ...(timeout !== undefined && timeout !== ""
            ? ["--timeout", String(timeout)]
            : []),
          ...(maxSteps !== undefined ? ["--max-steps", String(maxSteps)] : []),
          ...(commandOptions.resumeSession
            ? ["--session", commandOptions.resumeSession]
            : []),
          "--permission",
          permission,
          ...(noPtc ? ["--no-ptc"] : []),
        ];
        return {
          command: [
            shellEscape(nodeBinary),
            ...runnerArgs.map(shellEscape),
          ].join(" "),
          stdin: commandOptions.prompt,
        };
      } catch (error) {
        rmSync(dirname(configFile), { recursive: true, force: true });
        throw error;
      }
    },

    parseStreamLine(line: string): ParsedStreamEvent[] {
      return parseMinimaxStreamLine(line);
    },
  };
};
