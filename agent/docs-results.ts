import { createMiddleware, ToolMessage } from "langchain";

export const SEARCH_TOOL = "langchainDocs_search_docs_by_lang_chain";
export const EXCERPT_CHARS = 1200;
export const EXCERPT_NOTE =
  "… [excerpt; read the full page with langchainDocs_query_docs_filesystem_docs_by_lang_chain]";
const ALL_SEEN = "Every result was already returned by an earlier search.";
const HEADER = /^(Title|Link|Page): /;
const LINK = /^Link: (.+)$/gm;

const textOf = (content: unknown): string =>
  typeof content === "string"
    ? content
    : Array.isArray(content)
      ? content
          .map((block) =>
            block?.type === "text" && typeof block.text === "string" ? block.text : "",
          )
          .join("\n")
      : "";

/** Shortens each `Title:` section to an excerpt and drops sections whose link is in `seen`. */
export function compactSearchText(text: string, seen: Set<string>): string {
  return text
    .split(/^(?=Title: )/m)
    .map((section) => {
      if (!section.startsWith("Title: ")) return section.trim();
      const lines = section.trimEnd().split("\n");
      let headerEnd = 0;
      while (headerEnd < lines.length && HEADER.test(lines[headerEnd])) headerEnd++;
      const headers = lines.slice(0, headerEnd);
      const link = headers
        .find((line) => line.startsWith("Link: "))
        ?.slice("Link: ".length)
        .trim();
      if (link) {
        if (seen.has(link)) return "";
        seen.add(link);
      }
      const body = lines.slice(headerEnd).join("\n");
      const excerpt =
        body.length > EXCERPT_CHARS
          ? `${body.slice(0, EXCERPT_CHARS).trimEnd()}\n${EXCERPT_NOTE}`
          : body;
      return [...headers, excerpt].filter(Boolean).join("\n");
    })
    .filter(Boolean)
    .join("\n\n");
}

/** Trims docs search results to excerpts and drops sections an earlier search already returned. */
// Header lines stay verbatim: the cites_retrieved_docs evaluator matches answer links against them.
export function docsResultsMiddleware() {
  return createMiddleware({
    name: "docsResults",
    wrapToolCall: async (request, handler) => {
      if (request.toolCall.name !== SEARCH_TOOL) return handler(request);
      const result = await handler(request);
      if (!ToolMessage.isInstance(result) || result.status === "error") return result;
      const seen = new Set(
        request.state.messages
          .filter((message) => ToolMessage.isInstance(message) && message.name === SEARCH_TOOL)
          .flatMap((message) =>
            [...textOf(message.content).matchAll(LINK)].map((m) => m[1].trim()),
          ),
      );
      let content: ToolMessage["content"];
      if (typeof result.content === "string") {
        content = compactSearchText(result.content, seen) || ALL_SEEN;
      } else {
        const blocks = result.content
          .map((block) =>
            block.type === "text" && typeof block.text === "string"
              ? { ...block, text: compactSearchText(block.text, seen) }
              : block,
          )
          .filter((block) => block.type !== "text" || block.text);
        content = blocks.length > 0 ? blocks : [{ type: "text", text: ALL_SEEN }];
      }
      return new ToolMessage({
        content,
        tool_call_id: result.tool_call_id,
        name: result.name,
        id: result.id,
        status: result.status,
        artifact: result.artifact,
        metadata: result.metadata,
        additional_kwargs: result.additional_kwargs,
        response_metadata: result.response_metadata,
      });
    },
  });
}
