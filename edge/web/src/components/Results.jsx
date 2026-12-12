import { INFO } from "../lib/info.js";

const LOW_CONFIDENCE = 0.6;

export default function Results({ result }) {
  const { top, modelMs, totalMs } = result;
  return (
    <section aria-live="polite">
      <h2 className="verdict">{top[0].label === "not_weather" ? "Not a weather photo" : top[0].label}</h2>
      <p>{INFO[top[0].label]}</p>
      {top.map((item, i) => (
        <div className={`row ${i === 0 ? "best" : ""}`} key={item.label}>
          <div className="row-head">
            <strong>{item.label}</strong>
            <span>{(item.prob * 100).toFixed(1)}%</span>
          </div>
          <div className="bar" role="meter" aria-valuenow={Math.round(item.prob * 100)} aria-valuemin={0} aria-valuemax={100}>
            <div className="fill" style={{ width: `${item.prob * 100}%` }} />
          </div>
        </div>
      ))}
      {top[0].prob < LOW_CONFIDENCE && <p className="warn">Low confidence: treat this as a guess.</p>}
      <p className="small">
        Model {modelMs.toFixed(0)} ms, total {totalMs.toFixed(0)} ms, all on your device
      </p>
    </section>
  );
}
