import type { Answer, RunResponse } from "./types";

// Without a final slash, so that the paths below can be appended.
const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/+$/, "");

/** The API rejects longer texts; see MAX_TEXT_LENGTH in src/api.py. */
export const MAX_TEXT_LENGTH = 1000;

export const UNREACHABLE =
  "Could not get an answer from the server. Please check that it is running, and try again.";
export const UNEXPECTED = "Something went wrong on the server. Please try again.";

const USER_ID_KEY = "talent-scout-user-id";
const DEMO_USER = "demo-user";

/** Whose saved preferences to use. The demo has no login, so everyone starts as the same user. */
export function getUserId(): string {
  try {
    const saved = localStorage.getItem(USER_ID_KEY);
    if (saved) return saved;
    localStorage.setItem(USER_ID_KEY, DEMO_USER);
  } catch {
    // Some browsers block storage, for example in private windows. The run works without it.
  }
  return DEMO_USER;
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
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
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
  return post("/runs", { request, user_id: getUserId() });
}

export function resumeRun(threadId: string, answer: Answer): Promise<RunResponse> {
  return post(`/runs/${encodeURIComponent(threadId)}/resume`, { answer });
}
