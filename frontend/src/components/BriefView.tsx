import Markdown from "react-markdown";
import { downloadFile, splitMarkdown } from "../brief";
import type { BriefResponse, Confidence, Insight } from "../types";

function Badge({ confidence }: { confidence: Confidence }) {
  return <span className={`badge badge-${confidence.toLowerCase()}`}>{confidence}</span>;
}

function InsightItem({ insight }: { insight: Insight }) {
  return (
    <li>
      <Badge confidence={insight.confidence} />
      <div>
        <div>{insight.text}</div>
        <div className="hint">
          {insight.evidence} · n={insight.n_postings.toLocaleString("en")}
        </div>
      </div>
    </li>
  );
}

export function BriefView({ brief }: { brief: BriefResponse }) {
  const { before, after } = splitMarkdown(brief.markdown);
  const outlook = brief.json.hiring_outlook;

  function downloadJson() {
    const content = JSON.stringify(brief.json, null, 2) + "\n";
    downloadFile("brief.json", content, "application/json");
  }

  return (
    <article className="card brief">
      <div className="downloads">
        <button type="button" className="secondary" onClick={downloadJson}>
          Download brief.json
        </button>
        <button
          type="button"
          className="secondary"
          onClick={() => downloadFile("brief.md", brief.markdown, "text/markdown")}
        >
          Download brief.md
        </button>
      </div>
      <Markdown>{before}</Markdown>
      <div className="outlook">
        <h2>Hiring outlook: {outlook.label}</h2>
        <Badge confidence={outlook.confidence} />
      </div>
      <p>{outlook.reason}</p>
      <h2>Insights</h2>
      <p className="hint">
        Badges show the confidence. Below each insight are its source and the number of postings
        behind it (n).
      </p>
      <ul className="insights">
        {brief.json.insights.map((insight, index) => (
          <InsightItem key={index} insight={insight} />
        ))}
      </ul>
      <Markdown>{after}</Markdown>
    </article>
  );
}
