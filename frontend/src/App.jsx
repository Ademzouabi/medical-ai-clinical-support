import { useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";
const MODEL_SCOPE = { symptoms: 47, conditions: 36 };

async function callApi(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: { "Content-Type": "application/json", ...options.headers },
  });
  const result = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = result.detail;
    throw new Error(typeof detail === "string" ? detail : detail?.message ?? `Request failed (${response.status}).`);
  }
  return result;
}

function Icon({ name }) {
  const p = { fill: "none", stroke: "currentColor", strokeWidth: 1.8, strokeLinecap: "round", strokeLinejoin: "round" };
  const icons = {
    spark: <><path {...p} d="m12 3 1.7 5.3L19 10l-5.3 1.7L12 17l-1.7-5.3L5 10l5.3-1.7L12 3Z" /><path {...p} d="m18.5 16 .8 2.6L22 19.5l-2.7.9-.8 2.6-.9-2.6-2.6-.9 2.6-.9.9-2.6Z" /></>,
    heart: <path {...p} d="M20.8 4.6a5.4 5.4 0 0 0-7.6 0L12 5.8l-1.2-1.2a5.4 5.4 0 0 0-7.6 7.6L12 21l8.8-8.8a5.4 5.4 0 0 0 0-7.6Z" />,
    arrow: <><path {...p} d="M5 12h14" /><path {...p} d="m14 6 6 6-6 6" /></>,
    check: <path {...p} d="m5 12 4.2 4.2L19.5 6" />,
  };
  return <svg className="icon" viewBox="0 0 24 24" aria-hidden="true">{icons[name]}</svg>;
}

function Brand() {
  return <a className="brand" href="#top" aria-label="Pulsecare home"><span className="brand-symbol"><Icon name="heart" /></span><span>pulse<span>care</span></span></a>;
}

function readableFeatureName(feature) {
  return feature.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function scrollToTop() {
  window.scrollTo({ top: 0, behavior: "smooth" });
}

export default function App() {
  const [description, setDescription] = useState("");
  const [session, setSession] = useState(null);
  const [fullRanking, setFullRanking] = useState(null);
  const [showAllConditions, setShowAllConditions] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function startSession(event) {
    event.preventDefault(); setBusy(true); setError(""); setFullRanking(null); setShowAllConditions(false);
    try {
      setSession(await callApi("/v2/sessions", { method: "POST", body: JSON.stringify({ text: description }) }));
      scrollToTop();
    }
    catch (requestError) { setError(requestError.message); } finally { setBusy(false); }
  }
  async function submitAnswer(answer) {
    setBusy(true); setError(""); setFullRanking(null); setShowAllConditions(false);
    try { setSession(await callApi(`/v2/sessions/${session.session_id}/answers`, { method: "POST", body: JSON.stringify({ answer }) })); }
    catch (requestError) { setError(requestError.message); } finally { setBusy(false); }
  }
  async function toggleAllConditions() {
    if (showAllConditions) {
      setShowAllConditions(false);
      return;
    }
    if (fullRanking) {
      setShowAllConditions(true);
      return;
    }
    setBusy(true); setError("");
    try {
      setFullRanking(await callApi(`/v2/sessions/${session.session_id}/predict`, { method: "POST" }));
      setShowAllConditions(true);
    } catch (requestError) { setError(requestError.message); } finally { setBusy(false); }
  }
  async function startOver() {
    const activeSessionId = session?.session_id;
    setDescription(""); setSession(null); setFullRanking(null); setShowAllConditions(false); setError("");
    scrollToTop();

    if (!activeSessionId) return;

    try {
      await callApi(`/v2/sessions/${activeSessionId}`, { method: "DELETE" });
    } catch (requestError) {
      setError(
        `This page was cleared, but the saved session could not be deleted. ` +
        `It will expire automatically. ${requestError.message}`
      );
    }
  }

  const knownFeatures = session ? Object.entries(session.feature_states).filter(([, value]) => value !== null) : [];

  return <main className="site-shell" id="top">
    <div className="ambient-orb orb-one" aria-hidden="true" /><div className="ambient-orb orb-two" aria-hidden="true" />
    <header className="site-header content-width">
      <Brand /><nav className="site-nav" aria-label="Main navigation"><a href="#about">About this tool</a></nav>
      <a className="header-button" href="#symptom-review">Start review <Icon name="arrow" /></a>
    </header>

    {!session ? <>
      <section className="hero content-width">
        <p className="overline"><span /> A GUIDED SYMPTOM REVIEW</p>
        <h1>Let’s start with<br /><em>what you’re feeling.</em></h1>
        <p className="hero-copy">Describe what’s bothering you. We’ll help organize it and ask a few short follow-up questions.</p>
        <div className="review-scope" aria-label={`Model coverage: ${MODEL_SCOPE.symptoms} symptom areas, ${MODEL_SCOPE.conditions} conditions`}>
          <span><strong>{MODEL_SCOPE.symptoms}</strong> symptom areas</span>
          <span><strong>{MODEL_SCOPE.conditions}</strong> conditions covered</span>
        </div>
      </section>
      <section className="showcase content-width" id="symptom-review" aria-labelledby="symptom-heading">
        <div className="showcase-header">
          <div><p className="section-tag">START HERE</p><h2 id="symptom-heading">What have you been experiencing?</h2></div>
          <span className="showcase-status"><i /> For learning and discussion</span>
        </div>
        <div className="showcase-inner single-column">
          <form className="symptom-form" onSubmit={startSession}>
            <label className="visually-hidden" htmlFor="symptom-description">Describe what you have been experiencing</label>
            <textarea id="symptom-description" value={description} onChange={(event) => setDescription(event.target.value)} maxLength={10_000} rows={5} placeholder="For example: I’ve had a cough and fever for two days. I’m not sure about my breathing." />
            <div className="form-action-row">
              <span>Please don’t include your name or other identifying details.</span>
              <button className="primary-button" type="submit" disabled={busy}>{busy ? "Preparing your review…" : "Review my symptoms"}<Icon name="arrow" /></button>
            </div>
            <p className="form-footnote"><Icon name="check" /> It’s okay to be unsure. We won’t assume that an unmentioned symptom is absent.</p>
          </form>
        </div>
      </section>
    </> : <section className="workspace content-width" id="symptom-review" aria-labelledby="workspace-title">
      <div className="workspace-topline">
        <div><p className="section-tag">YOUR REVIEW</p><h1 id="workspace-title">Your summary</h1></div>
        <button className="text-button" onClick={startOver} disabled={busy}>Start a new review <Icon name="arrow" /></button>
      </div>
      <p className="workspace-lede">{session.evidence_status === "no_known_symptom_evidence"
        ? "We couldn’t identify a clear symptom yet. This list is only a starting point; you can answer the question below or try again with more detail."
        : "These are possible matches based on what you shared. They are not a diagnosis."}</p>
      <div className="review-scope result-scope" aria-label={`Model coverage: ${session.model_scope.symptom_count} symptom areas, ${session.model_scope.condition_count} conditions`}>
        <span><strong>{session.model_scope.symptom_count}</strong> symptom areas</span>
        <span><strong>{session.model_scope.condition_count}</strong> conditions covered</span>
      </div>
      <div className="workspace-grid">
        <section className="glass-card ranking-card" aria-labelledby="ranking-heading">
          <div className="card-topline"><span className="section-tag">POSSIBLE MATCHES</span></div>
          <h2 id="ranking-heading">Conditions to explore</h2>
          <ol className="ranking-list">{session.differential.map((item, index) => <li key={item.disease}>
            <span className="rank-badge">{index + 1}</span>
            <div className="match-content">
              <div className="match-heading">
                <strong>{item.display_name}</strong>
                <span className="match-score">Model score {item.score.toFixed(3)}</span>
              </div>
              <p className="condition-definition">{item.definition}</p>
              <a className="learn-more" href={item.source_url} target="_blank" rel="noreferrer" aria-label={`Learn more about ${item.display_name} on MedlinePlus`}>Learn more at MedlinePlus<Icon name="arrow" /></a>
            </div>
          </li>)}</ol>
          <p className="score-notice">{session.score_notice}</p>
          <details className="evidence-panel">
            <summary><span>Symptoms included in this review</span></summary>
            {knownFeatures.length ? <ul>{knownFeatures.map(([feature, value]) => <li key={feature}><span>{readableFeatureName(feature)}</span><b className={value === 1 ? "yes" : "no"}>{value === 1 ? "Marked present" : "Marked absent"}</b></li>)}</ul> : <p>No clear yes-or-no symptoms were recorded yet.</p>}
          </details>
          <details className="evidence-panel explanation-details">
            <summary><span>How were these suggestions made?</span></summary>
            <p>{session.explanation}</p>
          </details>
        </section>
        {session.next_question ? <section className="glass-card question-card" aria-labelledby="question-heading">
          <div className="question-progress"><span>A QUICK FOLLOW-UP</span><b>Question {session.questions_used + 1} of {session.question_limit}</b></div>
          <div className="question-symbol"><Icon name="spark" /></div>
          <h2 id="question-heading">{session.next_question.text}</h2>
          <p>Your answer can help refine the list. If you’re unsure, choose “Not sure.”</p>
          <div className="answer-row">
            <button onClick={() => submitAnswer("yes")} disabled={busy}>Yes <Icon name="check" /></button>
            <button className="answer-no" onClick={() => submitAnswer("no")} disabled={busy}>No</button>
            <button className="answer-unsure" onClick={() => submitAnswer("unsure")} disabled={busy}>Not sure</button>
          </div>
        </section> : <section className="glass-card question-card completed-card" aria-live="polite">
          <div className="question-symbol"><Icon name="check" /></div>
          <p className="section-tag">FOLLOW-UP COMPLETE</p>
          <h2>That’s all the questions for now.</h2>
          <p>Your summary is ready above. You can start a new review at any time.</p>
        </section>}
      </div>
      <section className="all-results glass-card" aria-labelledby="all-conditions-heading">
        <div>
          <p className="section-tag">OPTIONAL DETAILS</p>
          <h2 id="all-conditions-heading">Explore all {session.model_scope.condition_count} conditions</h2>
          <p>Each condition includes a plain-language definition and a trusted source.</p>
        </div>
        <button className="outline-button" onClick={toggleAllConditions} disabled={busy} aria-expanded={showAllConditions}>
          {busy ? "Loading…" : showAllConditions ? "Hide full list" : `Show all ${session.model_scope.condition_count}`}
          <Icon name="arrow" />
        </button>
        {showAllConditions && fullRanking && <ol className="all-ranking-list" id="all-condition-list">{fullRanking.differential.map((item, index) => <li key={item.disease}>
          <span className="rank-badge">{index + 1}</span>
          <div className="match-content">
            <div className="match-heading"><strong>{item.display_name}</strong><span className="match-score">Model score {item.score.toFixed(3)}</span></div>
            <p className="condition-definition">{item.definition}</p>
            <a className="learn-more" href={item.source_url} target="_blank" rel="noreferrer" aria-label={`Learn more about ${item.display_name} on MedlinePlus`}>Learn more at MedlinePlus<Icon name="arrow" /></a>
          </div>
        </li>)}</ol>}
      </section>
    </section>}
    {error && <p className="error-message content-width" role="alert">{error}</p>}
    <footer className="site-footer content-width" id="about">
      <div><Brand /><p>A tool for learning and discussion.</p></div>
      <p><b>Important</b><br />This tool is not a diagnosis and does not replace advice from a qualified healthcare professional.</p>
    </footer>
  </main>;
}
