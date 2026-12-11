import { ChatAnthropic } from "@langchain/anthropic";
import { AIMessage } from "@langchain/core/messages";
import { ChatOpenAI } from "@langchain/openai";
import { createMiddleware } from "langchain";

type Env = Record<string, string | undefined>;

export const GATEWAY_ANTHROPIC_URL = "https://gateway.smith.langchain.com/anthropic";
export const GATEWAY_OPENAI_URL = "https://gateway.smith.langchain.com/openai/v1";

export const MODEL_CHOICES = ["claude-haiku-5-5", "gpt-6-luna"] as const;
export type ModelChoice = (typeof MODEL_CHOICES)[number];
export const DEFAULT_MODEL: ModelChoice = "claude-haiku-5-5";

const MAX_OUTPUT_TOKENS = 4096;

export const TRUNCATION_NOTICE =
  "\n\n---\n_This answer hit the length limit and was cut off. Ask me to continue, or narrow the question._";

export function chooseModel(value: unknown): ModelChoice {
  return MODEL_CHOICES.find((choice) => choice === value) ?? DEFAULT_MODEL;
}

// Deploy fills a blank LANGSMITH_GATEWAY_API_KEY from the deploy key, which can't call the Gateway,
// so require a real key instead of falling back.
export function gatewayApiKey(env: Env): string {
  const key = env.LANGSMITH_GATEWAY_API_KEY;
  if (!key) {
    throw new Error(
      "LANGSMITH_GATEWAY_API_KEY is not set. Run `mise run setup` or add it to agent/.env.",
    );
  }
  return key;
}

export function modelOptions(env: Env) {
  return {
    model: "claude-haiku-5-5",
    anthropicApiUrl: GATEWAY_ANTHROPIC_URL,
    apiKey: gatewayApiKey(env),
    maxTokens: MAX_OUTPUT_TOKENS,
    thinking: { type: "disabled" as const },
  };
}

export function gptLunaOptions(env: Env) {
  return {
    model: "gpt-6-luna",
    apiKey: gatewayApiKey(env),
    configuration: { baseURL: GATEWAY_OPENAI_URL },
    // The Gateway route speaks Chat Completions, not the Responses API.
    useResponsesApi: false,
    maxTokens: MAX_OUTPUT_TOKENS,
    reasoning: { effort: "none" as const },
  };
}

export function createModel(
  env: Env,
  choice: ModelChoice = DEFAULT_MODEL,
): ChatAnthropic | ChatOpenAI {
  return choice === "gpt-6-luna"
    ? new ChatOpenAI(gptLunaOptions(env))
    : new ChatAnthropic(modelOptions(env));
}

/** True when the provider stopped the reply at the output limit (Anthropic `max_tokens`, OpenAI `length`). */
export function stoppedAtLength(message: AIMessage): boolean {
  // Anthropic reports stop_reason in additional_kwargs when streaming and in response_metadata otherwise.
  const reason =
    message.response_metadata?.stop_reason ??
    message.additional_kwargs?.stop_reason ??
    message.response_metadata?.finish_reason;
  return reason === "max_tokens" || reason === "length";
}

/** Appends a visible notice to a final answer that was cut off at the output limit. */
export function withTruncationNotice(message: AIMessage): AIMessage {
  if (!stoppedAtLength(message) || message.tool_calls?.length) return message;
  const content =
    typeof message.content === "string"
      ? message.content + TRUNCATION_NOTICE
      : [...message.content, { type: "text" as const, text: TRUNCATION_NOTICE }];
  return new AIMessage({
    id: message.id,
    name: message.name,
    content,
    additional_kwargs: message.additional_kwargs,
    response_metadata: message.response_metadata,
    tool_calls: message.tool_calls,
    invalid_tool_calls: message.invalid_tool_calls,
    usage_metadata: message.usage_metadata,
  });
}

export function truncationNoticeMiddleware() {
  return createMiddleware({
    name: "truncationNotice",
    wrapModelCall: async (request, handler) => {
      const response = await handler(request);
      return AIMessage.isInstance(response) ? withTruncationNotice(response) : response;
    },
  });
}
