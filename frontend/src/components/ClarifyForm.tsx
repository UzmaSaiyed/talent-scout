import { useState, type FormEvent } from "react";
import { MAX_TEXT_LENGTH } from "../api";

interface Props {
  questions: string[];
  disabled: boolean;
  onSubmit: (answers: string[]) => void;
}

export function ClarifyForm({ questions, disabled, onSubmit }: Props) {
  const [answers, setAnswers] = useState(() => questions.map(() => ""));

  function change(index: number, value: string) {
    setAnswers(answers.map((answer, i) => (i === index ? value : answer)));
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    onSubmit(answers);
  }

  return (
    <form className="card" onSubmit={submit}>
      <h2>A few details would help</h2>
      <fieldset disabled={disabled}>
        {questions.map((question, index) => (
          <label key={index}>
            {question}
            <input
              value={answers[index]}
              maxLength={MAX_TEXT_LENGTH}
              onChange={(event) => change(index, event.target.value)}
            />
          </label>
        ))}
        <p className="hint">Leave a question blank if you are not sure.</p>
        <button type="submit">Submit answers</button>
      </fieldset>
    </form>
  );
}
