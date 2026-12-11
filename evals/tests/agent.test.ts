import { describe, expect, it } from "vitest";

import {
  AGENT_OUTPUT_LIMIT,
  contentText,
  finalAnswer,
  joinRun,
  looksInformal,
  usedWholeBudget,
} from "../src/agent.ts";
import { fakeApi } from "./fake-api.ts";

describe("finalAnswer", () => {
  it("reads the last AI message's text and output tokens from blocks or strings", () => {
    const messages = [
      { type: "human", content: "hi" },
      {
        type: "ai",
        content: [
          { type: "text", text: "Hey " },
          { type: "text", text: "there" },
        ],
        usage_metadata: { output_tokens: 12 },
      },
    ];
    expect(finalAnswer(messages)).toEqual({ text: "Hey there", outputTokens: 12 });
    expect(contentText("plain")).toBe("plain");
  });
});

describe("usedWholeBudget / looksInformal", () => {
  it("flags a reply that used the whole output budget", () => {
    expect(usedWholeBudget({ text: "", outputTokens: 900 }, 900)).toBe(true);
    expect(usedWholeBudget({ text: "", outputTokens: 640 }, 900)).toBe(false);
  });

  it("measures replies against the agent's 4096-token output budget", () => {
    expect(usedWholeBudget({ text: "", outputTokens: 900 }, AGENT_OUTPUT_LIMIT)).toBe(false);
    expect(usedWholeBudget({ text: "", outputTokens: 4096 }, AGENT_OUTPUT_LIMIT)).toBe(true);
  });

  it("flags emoji as informal", () => {
    expect(looksInformal("Have fun! 🚀")).toBe(true);
    expect(looksInformal("A checkpointer saves state.")).toBe(false);
  });
});

describe("joinRun", () => {
  it("returns the final state, and throws when the run failed even though the join answered 200", async () => {
    const api = fakeApi(({ path }) =>
      path.includes("/runs/ok/")
        ? { messages: [] }
        : { __error__: { error: "RuntimeError", message: "model call failed" } },
    );
    await expect(joinRun(api, "t", "ok")).resolves.toEqual({ messages: [] });
    await expect(joinRun(api, "t", "bad")).rejects.toThrow(/model call failed/);
  });
});
