import type { Answer, RunResponse } from "./types";

// Without a final slash, so that the paths below can be appended.
const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/+$/, "");

/** The API rejects longer texts; see MAX_TEXT_LENGTH in src/api.py. */
export const MAX_TEXT_LENGTH = 1000;

export const UNREACHABLE =
  "Could not get an answer from the server. Please check that it is running, and try again.";
export const UNEXPECTED = "Something went wrong on the server. Please try again.";

export const INVALID_CODE =
  "The access code contains a character that cannot be sent. Please type it in again.";

const CODE_KEY = "accessCode";

/** Return the access code entered earlier in this browser tab, or "". */
export function getAccessCode(): string {
  return sessionStorage.getItem(CODE_KEY) ?? "";
}

/** Remember the access code until the browser tab is closed. */
export function saveAccessCode(code: string): void {
  // A copied code often has a space at the end.
  sessionStorage.setItem(CODE_KEY, code.trim());
}

/** A refused request. The page explains some of the statuses in its own way. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

/** Send a JSON body. Every failure becomes an Error with a message for the user. */
async function post(path: string, body: object): Promise<RunResponse> {
  const code = getAccessCode();
  // Browsers refuse to send such a header, which would look like an unreachable server.
  if (/[^\x20-\x7e]/.test(code)) throw new ApiError(INVALID_CODE, 401);
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Access-Code": code },
      body: JSON.stringify(body),
    });
  } catch {
    // The browser's own message ("Failed to fetch") would not help the user.
    throw new Error(UNREACHABLE);
  }
  // A proxy in front of the API may answer with an HTML page instead of JSON.
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const message = typeof data?.detail === "string" ? data.detail : UNEXPECTED;
    throw new ApiError(message, response.status);
  }
  if (!data?.status) throw new Error(UNEXPECTED);
  return data as RunResponse;
}

export function startRun(request: string): Promise<RunResponse> {
  return post("/runs", { request });
}

export function resumeRun(threadId: string, answer: Answer): Promise<RunResponse> {
  return post(`/runs/${encodeURIComponent(threadId)}/resume`, { answer });
}
