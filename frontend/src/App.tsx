import { useState, type FormEvent } from "react";
import { ApiError, MAX_TEXT_LENGTH, resumeRun, startRun } from "./api";
import { BriefView } from "./components/BriefView";
import { ClarifyForm } from "./components/ClarifyForm";
import { PlanReview } from "./components/PlanReview";
import type { Answer, RunResponse } from "./types";

interface Problem {
  message: string;
  /** The HTTP status, if the API refused the request. */
  status?: number;
}

/** Headings for the refusals that are not a fault of the server. */
const HEADINGS: Record<number, string> = {
  429: "The demo has reached its limit for today.",
};

export default function App() {
  const [request, setRequest] = useState("");
  const [run, setRun] = useState<RunResponse | null>(null);
  // Counts the responses. Used as a key, so that each new pause starts with empty inputs.
  const [step, setStep] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<Problem | null>(null);

  async function send(call: Promise<RunResponse>) {
    setLoading(true);
    setError(null);
    try {
      const response = await call;
      setRun(response);
      setStep((current) => current + 1);
      if (response.status === "error") setError({ message: response.error });
    } catch (problem) {
      // The run is kept, so that the user can correct the answer and send it again.
      setError({
        message: (problem as Error).message,
        status: problem instanceof ApiError ? problem.status : undefined,
      });
    } finally {
      setLoading(false);
    }
  }

  function start(event: FormEvent) {
    event.preventDefault();
    if (!request.trim()) return;
    // Otherwise the old brief would look like the answer to the new request.
    setRun(null);
    void send(startRun(request.trim()));
  }

  function resume(threadId: string, answer: Answer) {
    void send(resumeRun(threadId, answer));
  }

  return (
    <main>
      <header>
        <h1>Talent Market Scout</h1>
        <p>Describe who you want to hire, and get a market brief based on job postings.</p>
      </header>

      <form className="card" onSubmit={start}>
        <fieldset disabled={loading}>
          <label>
            Hiring request
            <input
              value={request}
              maxLength={MAX_TEXT_LENGTH}
              placeholder="e.g. Data Analyst, Bangalore"
              onChange={(event) => setRequest(event.target.value)}
            />
          </label>
          <button type="submit" disabled={!request.trim()}>
            Run
          </button>
        </fieldset>
      </form>

      {run?.status === "paused" && run.pause_type === "clarify" && (
        <ClarifyForm
          key={step}
          questions={run.payload}
          disabled={loading}
          onSubmit={(answers) => resume(run.thread_id, answers)}
        />
      )}
      {run?.status === "paused" && run.pause_type === "approve_plan" && (
        <PlanReview
          key={step}
          payload={run.payload}
          disabled={loading}
          onReply={(reply) => resume(run.thread_id, reply)}
        />
      )}

      {loading && (
        <div className="loading" role="status">
          <span className="spinner" aria-hidden="true" />
          Working on it. This can take a minute or so, and a minute more if the server was asleep.
        </div>
      )}
      {error && (
        <div className={error.status === 429 ? "error notice" : "error"} role="alert">
          <strong>{HEADINGS[error.status ?? 0] ?? "Sorry, that did not work."}</strong>{" "}
          {error.message}
        </div>
      )}

      {run?.status === "done" && <BriefView brief={run.brief} />}
    </main>
  );
}
