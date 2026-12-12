import { useState, type FormEvent } from "react";
import { MAX_TEXT_LENGTH } from "../api";
import type { PlanPayload } from "../types";

interface Props {
  payload: PlanPayload;
  disabled: boolean;
  onReply: (reply: string) => void;
}

export function PlanReview({ payload, disabled, onReply }: Props) {
  const [edit, setEdit] = useState("");
  const { plan, message } = payload;

  function sendEdit(event: FormEvent) {
    event.preventDefault();
    // The API takes an empty reply as an approval, which is not what this button means.
    if (edit.trim()) onReply(edit.trim());
  }

  return (
    <section className="card">
      <h2>Proposed search plan</h2>
      <dl className="plan">
        <dt>Job titles, in search order</dt>
        <dd>{plan.title_variants.join(", ")}</dd>
        <dt>Country</dt>
        <dd>{plan.country.toUpperCase()}</dd>
        <dt>Place</dt>
        <dd>{plan.where ?? "the whole country"}</dd>
        <dt>Maximum age of postings</dt>
        <dd>{plan.max_days_old} days</dd>
        <dt>Postings wanted</dt>
        <dd>{plan.target_count}</dd>
      </dl>
      <p>{message}</p>
      <form onSubmit={sendEdit}>
        <fieldset disabled={disabled}>
          <button type="button" onClick={() => onReply("approve")}>
            Approve
          </button>
          <label>
            Edit
            <textarea
              rows={2}
              value={edit}
              maxLength={MAX_TEXT_LENGTH}
              placeholder="e.g. use 45 days and add BI analyst"
              onChange={(event) => setEdit(event.target.value)}
            />
          </label>
          <button type="submit" className="secondary" disabled={!edit.trim()}>
            Send edit
          </button>
        </fieldset>
      </form>
    </section>
  );
}
