import { expect, test, vi } from "vitest";
import { downloadFile, splitMarkdown } from "./brief";

test("splitMarkdown cuts out the outlook and the insights", () => {
  const markdown =
    "# Title\n\nText\n\n## Hiring outlook: Competitive **[Low]**\n\nWhy\n\n## Insights\n\n- one\n\n## Run notes\n\n- two\n";
  expect(splitMarkdown(markdown)).toEqual({
    before: "# Title\n\nText\n\n",
    after: "## Run notes\n\n- two\n",
  });
});

test("splitMarkdown keeps everything without an insights section", () => {
  expect(splitMarkdown("# Title\n\nText")).toEqual({ before: "# Title\n\nText", after: "" });
});

test("splitMarkdown accepts insights as the last section", () => {
  expect(splitMarkdown("# Title\n## Insights\n- one")).toEqual({ before: "# Title\n", after: "" });
});

test("downloadFile saves the content under the name", () => {
  vi.useFakeTimers();
  // jsdom has neither of these.
  const create = vi.fn((_blob: Blob) => "blob:1");
  const revoke = vi.fn();
  Object.assign(URL, { createObjectURL: create, revokeObjectURL: revoke });
  let name = "";
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (
    this: HTMLAnchorElement,
  ) {
    name = this.download;
  });

  downloadFile("brief.md", "# Title", "text/markdown");
  expect(name).toBe("brief.md");
  expect(create.mock.calls[0][0].type).toBe("text/markdown");
  expect(create.mock.calls[0][0].size).toBe("# Title".length);
  expect(revoke).not.toHaveBeenCalled();
  vi.runAllTimers();
  expect(revoke).toHaveBeenCalledWith("blob:1");
  vi.useRealTimers();
});
