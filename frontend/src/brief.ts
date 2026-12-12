/**
 * Split the brief's Markdown around its "Insights" section, which the page shows with
 * coloured badges instead. Without that section, everything is in `before`.
 */
export function splitMarkdown(markdown: string): { before: string; after: string } {
  const start = markdown.search(/^## Insights[ \t]*$/m);
  if (start === -1) return { before: markdown, after: "" };
  const section = markdown.slice(start);
  const next = section.indexOf("\n## ");
  return {
    before: markdown.slice(0, start),
    after: next === -1 ? "" : section.slice(next + 1),
  };
}

/** Let the browser save a text as a file. */
export function downloadFile(name: string, content: string, type: string): void {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  // Later, because some browsers only start reading the file after the click has finished.
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
