import { expect, test, vi } from "vitest";
import { resumeRun, startRun, UNEXPECTED, UNREACHABLE } from "./api";
import type { Answer } from "./types";

function mockFetch(body: string, status = 200) {
  const mock = vi.fn(async (_url: string, _options: RequestInit) => new Response(body, { status }));
  vi.stubGlobal("fetch", mock);
  return mock;
}

const DONE = JSON.stringify({ thread_id: "t1", status: "done" });

test("startRun posts the request", async () => {
  const mock = mockFetch(DONE);
  expect(await startRun("Data Analyst")).toEqual(JSON.parse(DONE));
  const [url, options] = mock.mock.calls[0];
  expect(url).toBe("http://api.test/runs");
  expect(options.method).toBe("POST");
  expect(options.body).toBe('{"request":"Data Analyst"}');
});

test.each<{ answer: Answer }>([{ answer: "approve" }, { answer: ["Data", "Bangalore"] }])(
  "resumeRun posts $answer",
  async ({ answer }) => {
    const mock = mockFetch(DONE);
    await resumeRun("t1", answer);
    const [url, options] = mock.mock.calls[0];
    expect(url).toBe("http://api.test/runs/t1/resume");
    expect(JSON.parse(options.body as string)).toEqual({ answer });
  },
);

test("a refusal keeps its status", async () => {
  mockFetch('{"detail":"Come back tomorrow."}', 429);
  await expect(startRun("x")).rejects.toMatchObject({
    message: "Come back tomorrow.",
    status: 429,
  });
});

test.each([
  ['{"detail":"This run was not found."}', 404, "This run was not found."],
  ['{"detail":[{"msg":"technical"}]}', 422, UNEXPECTED],
  ["<html>Bad gateway</html>", 502, UNEXPECTED],
  ["<html>Wrong address</html>", 200, UNEXPECTED],
  ["{}", 200, UNEXPECTED],
])("reply %s with status %i is explained", async (body, status, message) => {
  mockFetch(body, status);
  await expect(startRun("x")).rejects.toThrow(message);
});

test("an unreachable server is explained", async () => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
  await expect(startRun("x")).rejects.toThrow(UNREACHABLE);
});
