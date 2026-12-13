// The API's responses. Keep in step with src/api.py, src/brief.py and src/state.py.

export type Confidence = "High" | "Medium" | "Low";

export interface Insight {
  text: string;
  confidence: Confidence;
  n_postings: number;
  evidence: "demand" | "salary" | "recency" | "employers" | "skew" | "skills";
}

export interface SalaryBand {
  min: number | null;
  max: number | null;
  currency: string | null;
  period: string;
}

export interface RunNotes {
  questions_asked: string[];
  answers_given: string[];
  plan_review: string[];
  /** Both are missing in briefs saved before preferences were added. */
  preferences_saved?: string[];
  preferences_used?: string[];
  data_source: string;
  time_window: string;
  postings_analysed: number;
  /** Counts by reason. Missing in briefs saved before it was added. */
  postings_dropped?: string[];
  api_calls: number;
  served_from_cache: boolean;
  assumptions: string[];
  problems: string[];
}

export interface MarketBrief {
  summary: string;
  insights: Insight[];
  recommendations: { job_title: string; salary_band: SalaryBand; top_skills: string[] };
  hiring_outlook: {
    label: "Favourable" | "Competitive" | "Hard to fill";
    confidence: Confidence;
    reason: string;
  };
  run_notes: RunNotes;
}

export interface BriefResponse {
  json: MarketBrief;
  markdown: string;
}

export interface SearchPlan {
  title_variants: string[];
  country: string;
  /** null searches the whole country. */
  where: string | null;
  max_days_old: number;
  target_count: number;
}

export interface PlanPayload {
  plan: SearchPlan;
  /** Also says what became of the last edit. */
  message: string;
}

interface RunBase {
  thread_id: string;
}

export interface ClarifyRun extends RunBase {
  status: "paused";
  pause_type: "clarify";
  payload: string[];
}

export interface ApprovePlanRun extends RunBase {
  status: "paused";
  pause_type: "approve_plan";
  payload: PlanPayload;
}

export interface DoneRun extends RunBase {
  status: "done";
  brief: BriefResponse;
}

export interface FailedRun extends RunBase {
  status: "error";
  error: string;
}

export type RunResponse = ClarifyRun | ApprovePlanRun | DoneRun | FailedRun;

/** A list answers the clarifying questions in order; a string answers the plan approval. */
export type Answer = string | string[];
