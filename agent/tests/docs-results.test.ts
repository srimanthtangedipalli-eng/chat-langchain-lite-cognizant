import { HumanMessage, ToolMessage } from "langchain";
import { describe, expect, it } from "vitest";

import {
  docsResultsMiddleware,
  EXCERPT_CHARS,
  EXCERPT_NOTE,
  SEARCH_TOOL,
} from "../docs-results.js";

const section = (page: string, anchor: string, body: string) =>
  [
    `Title: ${anchor}`,
    `Link: https://docs.langchain.com/${page}#${anchor}`,
    `Page: ${page}`,
    `Content: ${body}`,
  ].join("\n");

const searchMessage = (content: ToolMessage["content"], id = "call-1", status?: "error") =>
  new ToolMessage({ content, tool_call_id: id, name: SEARCH_TOOL, status });

type Hook = (
  request: unknown,
  handler: (request: unknown) => unknown,
) => Promise<ToolMessage | unknown>;
const { wrapToolCall } = docsResultsMiddleware() as unknown as { wrapToolCall: Hook };

const call = async (name: string, result: unknown, messages: unknown[] = []) =>
  (await wrapToolCall(
    { toolCall: { name, id: "call-2", args: {} }, state: { messages }, runtime: {} },
    () => result,
  )) as ToolMessage;

const text = (message: ToolMessage) =>
  typeof message.content === "string"
    ? message.content
    : message.content.map((block) => (block.type === "text" ? block.text : "")).join("\n");

describe("docsResultsMiddleware", () => {
  const long = section("oss/python/langchain/agents", "structured-output", "x".repeat(5000));
  const short = section("oss/python/langchain/tools", "create-tools", "short body");

  it("trims long sections to an excerpt and keeps their Title, Link and Page lines", async () => {
    const out = text(await call(SEARCH_TOOL, searchMessage(`${long}\n\n${short}`)));
    expect(out).toContain("Title: structured-output");
    expect(out).toContain(
      "Link: https://docs.langchain.com/oss/python/langchain/agents#structured-output",
    );
    expect(out).toContain("Page: oss/python/langchain/agents");
    expect(out).toContain(EXCERPT_NOTE);
    expect(out).not.toContain("x".repeat(EXCERPT_CHARS + 1));
    expect(out).toContain(short);
    expect(out.length).toBeLessThan(EXCERPT_CHARS * 2);
  });

  it("compacts text-block arrays and keeps one block per remaining section", async () => {
    const out = await call(
      SEARCH_TOOL,
      searchMessage([
        { type: "text", text: long },
        { type: "text", text: short },
      ]),
    );
    expect(Array.isArray(out.content)).toBe(true);
    expect(out.content).toHaveLength(2);
    expect(text(out)).toContain(EXCERPT_NOTE);
    expect(out.tool_call_id).toBe("call-1");
    expect(out.name).toBe(SEARCH_TOOL);
  });

  it("drops sections whose link an earlier search returned, or that repeat within a result", async () => {
    const earlier = searchMessage([{ type: "text", text: short }], "call-0");
    const other = section("oss/python/langchain/tools", "tool-runtime", "different anchor");
    const out = await call(
      SEARCH_TOOL,
      searchMessage([
        { type: "text", text: short },
        { type: "text", text: other },
        { type: "text", text: other },
      ]),
      [new HumanMessage("question"), earlier],
    );
    expect(out.content).toHaveLength(1);
    expect(text(out)).toContain("#tool-runtime");
    expect(text(out)).not.toContain("#create-tools");
  });

  it("says so when every section was already returned", async () => {
    const earlier = searchMessage(short, "call-0");
    const out = await call(SEARCH_TOOL, searchMessage(short), [earlier]);
    expect(text(out)).toMatch(/already returned/);
  });

  it("leaves other tools' results and failed searches unchanged", async () => {
    const page = new ToolMessage({
      content: long,
      tool_call_id: "call-1",
      name: "langchainDocs_query_docs_filesystem_docs_by_lang_chain",
    });
    expect(await call(page.name!, page)).toBe(page);
    const failed = searchMessage(long, "call-1", "error");
    expect(await call(SEARCH_TOOL, failed)).toBe(failed);
  });
});
