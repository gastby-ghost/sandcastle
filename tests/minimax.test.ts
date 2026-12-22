import { describe, expect, it } from "vitest";
import { minimax } from "@ai-hero/sandcastle";

describe("minimax public export", () => {
  it("is exported from the package root as a host-only provider", () => {
    const provider = minimax("qianwen/deepseek-v4.1-flash-1214");
    expect(provider.name).toBe("minimax");
    expect(provider.captureSessions).toBe(false);
    expect(provider.sessionStorage).toBeUndefined();
  });
});
