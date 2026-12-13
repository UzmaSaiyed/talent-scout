import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
// Real output of the agent, so the page is tested with what the API sends.
import sample from "../../samples/clear_data_analyst_bangalore/brief.json";
import markdown from "../../samples/clear_data_analyst_bangalore/brief.md?raw";
import App from "./App";
import * as brief from "./brief";

// The sample was saved before the outlook had a confidence.
const json = { ...sample, hiring_outlook: { ...sample.hiring_outlook, confidence: "Low" } };

const CLARIFY = {
  thread_id: "t1",
  status: "paused",
  pause_type: "clarify",
  payload: ["Which discipline?", "Which city?"],
};
const PLAN = {
  thread_id: "t1",
  status: "paused",
  pause_type: "approve_plan",
  payload: {
    plan: {
      title_variants: ["data analyst", "bi analyst"],
      country: "in",
      where: null,
      max_days_old: 30,
      target_count: 40,
    },
    message: "Approve, or describe changes",
  },
};
const DONE = { thread_id: "t1", status: "done", brief: { json, markdown } };

// As if the code was entered earlier in this tab.
beforeEach(() => sessionStorage.setItem("accessCode", "my-code"));
afterEach(cleanup);

/** Answer the calls in order. A number is an HTTP error with that status. */
function mockReplies(...replies: (object | number)[]) {
  const mock = vi.fn(async (_url: string, _options: RequestInit) => {
    const reply = replies.shift();
    return typeof reply === "number"
      ? Response.json({ detail: "Please correct this." }, { status: reply })
      : Response.json(reply);
  });
  vi.stubGlobal("fetch", mock);
  return mock;
}

/** Return the JSON body of the latest call. */
function lastBody(mock: ReturnType<typeof mockReplies>) {
  return JSON.parse(mock.mock.lastCall![1].body as string);
}

/** Open the page and send a request. */
async function startApp() {
  const user = userEvent.setup();
  render(<App />);
  await user.type(screen.getByLabelText("Hiring request"), "Engineer");
  await user.click(screen.getByRole("button", { name: "Run" }));
  return user;
}

const button = (name: string) => screen.getByRole<HTMLButtonElement>("button", { name });
const field = (name: string) => screen.getByLabelText<HTMLInputElement>(name);

test("Run needs a request and an access code", async () => {
  sessionStorage.clear();
  const user = userEvent.setup();
  render(<App />);
  expect(button("Run").disabled).toBe(true);
  await user.type(field("Hiring request"), "Engineer");
  expect(button("Run").disabled).toBe(true);
  await user.type(field("Access code"), "new-code");
  expect(button("Run").disabled).toBe(false);
  expect(sessionStorage.getItem("accessCode")).toBe("new-code");
});

test("the access code is hidden, and kept after a reload", () => {
  render(<App />);
  expect(field("Access code").value).toBe("my-code");
  expect(field("Access code").type).toBe("password");
});

test("a rejected access code can be corrected without losing the run", async () => {
  const mock = mockReplies(PLAN, 401, DONE);
  const user = await startApp();
  await user.click(await screen.findByRole("button", { name: "Approve" }));
  const alert = await screen.findByRole("alert");
  expect(alert.textContent).toBe("Please check the access code. Please correct this.");
  expect(field("Access code").getAttribute("aria-invalid")).toBe("true");
  await user.clear(field("Access code"));
  await user.type(field("Access code"), "right-code");
  await user.click(button("Approve"));
  await screen.findByText("Market brief: Data Analyst");
  const headers = new Headers(mock.mock.lastCall![1].headers);
  expect(headers.get("X-Access-Code")).toBe("right-code");
  expect(field("Access code").getAttribute("aria-invalid")).toBe("false");
});

test("the daily limit is shown as a notice", async () => {
  mockReplies(429);
  await startApp();
  const alert = await screen.findByRole("alert");
  expect(alert.textContent).toContain("The demo has reached its limit for today.");
  expect(alert.className).toBe("error notice");
});

test("a spinner shows and the form is disabled while waiting", async () => {
  let answer = (_response: Response) => {};
  vi.stubGlobal("fetch", () => new Promise<Response>((resolve) => (answer = resolve)));
  await startApp();
  expect(screen.getByRole("status")).toBeTruthy();
  expect(field("Hiring request").matches(":disabled")).toBe(true);
  answer(Response.json(CLARIFY));
  await screen.findByLabelText("Which city?");
  expect(screen.queryByRole("status")).toBeNull();
});

test("answers are sent as a list in the order of the questions", async () => {
  const mock = mockReplies(CLARIFY, PLAN);
  const user = await startApp();
  await user.type(await screen.findByLabelText("Which city?"), "Austin");
  await user.type(field("Which discipline?"), "Data");
  await user.click(button("Submit answers"));
  await screen.findByText("Proposed search plan");
  expect(mock.mock.lastCall![0]).toBe("http://api.test/runs/t1/resume");
  expect(lastBody(mock)).toEqual({ answer: ["Data", "Austin"] });
});

test("a second round of questions starts with empty inputs", async () => {
  mockReplies(CLARIFY, { ...CLARIFY, payload: ["Which discipline?", "Which level?"] });
  const user = await startApp();
  await user.type(await screen.findByLabelText("Which discipline?"), "Data");
  await user.click(button("Submit answers"));
  await screen.findByLabelText("Which level?");
  expect(field("Which discipline?").value).toBe("");
});

test("the plan is readable and can be approved", async () => {
  const mock = mockReplies(PLAN, DONE);
  const user = await startApp();
  expect(await screen.findByText("data analyst, bi analyst")).toBeTruthy();
  expect(screen.getByText("the whole country")).toBeTruthy();
  expect(screen.getByText("30 days")).toBeTruthy();
  await user.click(button("Approve"));
  await screen.findByText("Market brief: Data Analyst");
  expect(lastBody(mock)).toEqual({ answer: "approve" });
});

test("an edit is sent as text, but not when it is blank", async () => {
  const edited = { ...PLAN, payload: { ...PLAN.payload, message: "edit 1: applied" } };
  const mock = mockReplies(PLAN, edited);
  const user = await startApp();
  await user.type(await screen.findByLabelText("Edit"), "  ");
  expect(button("Send edit").disabled).toBe(true);
  await user.type(field("Edit"), "use 45 days");
  await user.click(button("Send edit"));
  await screen.findByText("edit 1: applied");
  expect(lastBody(mock)).toEqual({ answer: "use 45 days" });
  expect(field("Edit").value).toBe("");
});

test("the brief shows each insight once, with a coloured badge", async () => {
  mockReplies(DONE);
  await startApp();
  await screen.findByText("Market brief: Data Analyst");
  expect(screen.getAllByText("Insights")).toHaveLength(1);
  const badges = [...document.querySelectorAll(".insights .badge")];
  expect(badges.map((badge) => badge.textContent)).toEqual(
    json.insights.map((insight) => insight.confidence),
  );
  expect(badges[0].className).toBe("badge badge-medium");
  expect(screen.getAllByText(json.insights[3].text)).toHaveLength(1);
  expect(screen.getByText("Run notes")).toBeTruthy();
});

test("the outlook shows once, with its confidence badge and reason", async () => {
  mockReplies(DONE);
  await startApp();
  const heading = await screen.findByText(`Hiring outlook: ${json.hiring_outlook.label}`);
  const badge = heading.parentElement!.querySelector(".badge")!;
  expect([badge.textContent, badge.className]).toEqual(["Low", "badge badge-low"]);
  expect(screen.getAllByText(/^Hiring outlook/)).toHaveLength(1);
  expect(screen.getAllByText(json.hiring_outlook.reason)).toHaveLength(1);
});

test("both files can be downloaded in full", async () => {
  const download = vi.spyOn(brief, "downloadFile").mockImplementation(() => {});
  mockReplies(DONE);
  const user = await startApp();
  await user.click(await screen.findByRole("button", { name: "Download brief.json" }));
  await user.click(button("Download brief.md"));
  const [[jsonName, jsonContent], [mdName, mdContent]] = download.mock.calls;
  expect([jsonName, mdName]).toEqual(["brief.json", "brief.md"]);
  expect(JSON.parse(jsonContent)).toEqual(json);
  expect(mdContent).toBe(markdown);
});

test("a rejected answer can be corrected", async () => {
  mockReplies(CLARIFY, 422, PLAN);
  const user = await startApp();
  await user.type(await screen.findByLabelText("Which city?"), "Austin");
  await user.click(button("Submit answers"));
  expect((await screen.findByRole("alert")).textContent).toContain("Please correct this.");
  expect(field("Which city?").value).toBe("Austin");
  await user.click(button("Submit answers"));
  await screen.findByText("Proposed search plan");
  expect(screen.queryByRole("alert")).toBeNull();
});

test("a failed run shows the error and keeps the request", async () => {
  mockReplies(CLARIFY, { thread_id: "t1", status: "error", error: "Please start a new run." });
  const user = await startApp();
  await user.click(await screen.findByRole("button", { name: "Submit answers" }));
  expect((await screen.findByRole("alert")).textContent).toContain("Please start a new run.");
  expect(screen.queryByText("Submit answers")).toBeNull();
  expect(field("Hiring request").value).toBe("Engineer");
});
