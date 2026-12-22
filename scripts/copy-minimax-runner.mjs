#!/usr/bin/env node
/**
 * Copy the MiniMax host runner from src/minimax-runner.mjs to
 * dist/minimax-runner.mjs after the build. It is a plain ESM script so it
 * does not add a tsup entry point to the package's public API.
 */
import { copyFileSync } from "node:fs";
import { join } from "node:path";

const here = import.meta.dirname;
const src = join(here, "..", "src", "minimax-runner.mjs");
const dest = join(here, "..", "dist", "minimax-runner.mjs");

copyFileSync(src, dest);

console.log("✓ MiniMax runner copied to dist/minimax-runner.mjs");
