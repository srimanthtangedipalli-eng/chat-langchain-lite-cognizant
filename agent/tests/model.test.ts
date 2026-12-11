import { ChatAnthropic } from "@langchain/anthropic";
import { AIMessage } from "@langchain/core/messages";
import { ChatOpenAI } from "@langchain/openai";
import { describe, expect, it } from "vitest";

import {
  chooseModel,
  createModel,
  DEFAULT_MODEL,
  GATEWAY_ANTHROPIC_URL,
  GATEWAY_OPENAI_URL,
  gatewayApiKey,
  gptLunaOptions,
  modelOptions,
  TRUNCATION_NOTICE,
  truncationNoticeMiddleware,
  withTruncationNotice,
} from "../model.js";

describe("gatewayApiKey", () => {
  it("returns the gateway key", () => {
    expect(gatewayApiKey({ LANGSMITH_GATEWAY_API_KEY: "g" })).toBe("g");
  });

  it("rejects a missing or blank key instead of falling back to the LangSmith key", () => {
    expect(() => gatewayApiKey({ LANGSMITH_API_KEY: "l" })).toThrow(/LANGSMITH_GATEWAY_API_KEY/);
    expect(() =>
      gatewayApiKey({ LANGSMITH_GATEWAY_API_KEY: "", LANGSMITH_API_KEY: "l" }),
    ).toThrow();
  });
});

describe("modelOptions", () => {
  const options = modelOptions({ LANGSMITH_GATEWAY_API_KEY: "g" });

  it("routes Haiku 5.5 through the LangChain Inc Gateway", () => {
    expect(options.model).toBe("claude-haiku-5-5");
    expect(options.anthropicApiUrl).toBe(GATEWAY_ANTHROPIC_URL);
  });

  it("disables extended thinking", () => {
    expect(options.thinking).toEqual({ type: "disabled" });
  });

  it("leaves room for long multi-section answers", () => {
    expect(options.maxTokens).toBe(4096);
  });
});

describe("chooseModel", () => {
  it("accepts allowlisted models and falls back to Haiku for anything else", () => {
    expect(chooseModel("gpt-6-luna")).toBe("gpt-6-luna");
    expect(chooseModel("claude-haiku-5-5")).toBe("claude-haiku-5-5");
    expect(chooseModel("gpt-4o")).toBe(DEFAULT_MODEL);
    expect(chooseModel(undefined)).toBe(DEFAULT_MODEL);
  });
});

describe("gptLunaOptions", () => {
  const options = gptLunaOptions({ LANGSMITH_GATEWAY_API_KEY: "g" });

  it("routes gpt-6-luna through the Gateway's Chat Completions route", () => {
    expect(options.configuration.baseURL).toBe(GATEWAY_OPENAI_URL);
    expect(options.useResponsesApi).toBe(false);
  });

  it("matches the Anthropic model's output budget with reasoning off", () => {
    expect(options.maxTokens).toBe(4096);
    expect(options.maxTokens).toBe(modelOptions({ LANGSMITH_GATEWAY_API_KEY: "g" }).maxTokens);
    expect(options.reasoning).toEqual({ effort: "none" });
  });
});

describe("createModel", () => {
  const env = { LANGSMITH_GATEWAY_API_KEY: "g" };

  it("builds the chosen provider's chat model", () => {
    expect(createModel(env)).toBeInstanceOf(ChatAnthropic);
    expect(createModel(env, "gpt-6-luna")).toBeInstanceOf(ChatOpenAI);
  });
});

describe("withTruncationNotice", () => {
  it("flags an Anthropic answer that stopped at max_tokens, streamed or not", () => {
    const streamed = new AIMessage({
      content: "```python\nagent = create_agent(",
      additional_kwargs: { stop_reason: "max_tokens" },
    });
    const invoked = new AIMessage({
      content: [{ type: "text", text: "Step 1" }],
      response_metadata: { stop_reason: "max_tokens" },
    });
    expect(withTruncationNotice(streamed).text).toBe(
      "```python\nagent = create_agent(" + TRUNCATION_NOTICE,
    );
    expect(withTruncationNotice(invoked).text).toBe("Step 1" + TRUNCATION_NOTICE);
  });

  it("flags an OpenAI answer that stopped at length", () => {
    const message = new AIMessage({
      content: "Step 1",
      response_metadata: { finish_reason: "length" },
    });
    expect(withTruncationNotice(message).text).toBe("Step 1" + TRUNCATION_NOTICE);
  });

  it("leaves completed answers and tool calls alone", () => {
    const done = new AIMessage({
      content: "All done",
      response_metadata: { stop_reason: "end_turn" },
    });
    const openaiDone = new AIMessage({
      content: "All done",
      response_metadata: { finish_reason: "stop" },
    });
    const toolCall = new AIMessage({
      content: "",
      tool_calls: [{ id: "1", name: "search", args: {} }],
      response_metadata: { stop_reason: "max_tokens" },
    });
    expect(withTruncationNotice(done).text).toBe("All done");
    expect(withTruncationNotice(openaiDone).text).toBe("All done");
    expect(withTruncationNotice(toolCall)).toBe(toolCall);
  });

  it("is applied to every model response by the middleware", async () => {
    type Hook = (request: unknown, handler: () => Promise<AIMessage>) => Promise<AIMessage>;
    const { wrapModelCall } = truncationNoticeMiddleware() as unknown as { wrapModelCall: Hook };
    const cut = new AIMessage({
      content: "Step 1",
      additional_kwargs: { stop_reason: "max_tokens" },
    });
    expect((await wrapModelCall({}, async () => cut)).text).toBe("Step 1" + TRUNCATION_NOTICE);
  });
});
