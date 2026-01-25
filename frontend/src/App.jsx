import { useState } from "react";

const initialCustomer = {
  gender: "Female",
  SeniorCitizen: 0,
  Partner: "Yes",
  Dependents: "No",
  tenure: 12,
  PhoneService: "Yes",
  MultipleLines: "No",
  InternetService: "Fiber optic",
  OnlineSecurity: "No",
  OnlineBackup: "Yes",
  DeviceProtection: "No",
  TechSupport: "No",
  StreamingTV: "Yes",
  StreamingMovies: "Yes",
  Contract: "Month-to-month",
  PaperlessBilling: "Yes",
  PaymentMethod: "Electronic check",
  MonthlyCharges: 79.85,
  TotalCharges: 958.2,
};

const fields = [
  ["gender", "Gender", ["Female", "Male"]],
  ["SeniorCitizen", "Senior citizen", ["0", "1"]],
  ["Partner", "Partner", ["Yes", "No"]],
  ["Dependents", "Dependents", ["Yes", "No"]],
  ["tenure", "Tenure (months)", "number"],
  ["PhoneService", "Phone service", ["Yes", "No"]],
  ["MultipleLines", "Multiple lines", ["Yes", "No", "No phone service"]],
  ["InternetService", "Internet service", ["DSL", "Fiber optic", "No"]],
  ["OnlineSecurity", "Online security", ["Yes", "No", "No internet service"]],
  ["OnlineBackup", "Online backup", ["Yes", "No", "No internet service"]],
  ["DeviceProtection", "Device protection", ["Yes", "No", "No internet service"]],
  ["TechSupport", "Tech support", ["Yes", "No", "No internet service"]],
  ["StreamingTV", "Streaming TV", ["Yes", "No", "No internet service"]],
  ["StreamingMovies", "Streaming movies", ["Yes", "No", "No internet service"]],
  ["Contract", "Contract", ["Month-to-month", "One year", "Two year"]],
  ["PaperlessBilling", "Paperless billing", ["Yes", "No"]],
  ["PaymentMethod", "Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]],
  ["MonthlyCharges", "Monthly charges ($)", "number"],
  ["TotalCharges", "Total charges ($)", "number"],
];

function App() {
  const [customer, setCustomer] = useState(initialCustomer);
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState("idle");
  const [error, setError] = useState("");

  const updateField = (name, value) => {
    const numberFields = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"];
    setCustomer((current) => ({
      ...current,
      [name]: numberFields.includes(name) ? Number(value) : value,
    }));
  };

  const predict = async (event) => {
    event.preventDefault();
    setStatus("loading");
    setError("");
    setResult(null);
    const startedAt = Date.now();
    try {
      const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(customer),
      });
      if (!response.ok) throw new Error("The prediction service could not process this customer.");
      const prediction = await response.json();
      const remainingAnimation = Math.max(0, 1000 - (Date.now() - startedAt));
      if (remainingAnimation) await new Promise((resolve) => setTimeout(resolve, remainingAnimation));
      setResult(prediction);
      setStatus("complete");
    } catch (requestError) {
      setError(requestError.message || "Unable to reach the API. Start the FastAPI server and try again.");
      setStatus("error");
    }
  };

  const isHighRisk = result?.prediction === "Yes";
  const probability = result ? Math.round(result.probability * 100) : 0;

  return (
    <main className="shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="CloudPilot home">
          <span className="brand-mark">CP</span>
          <span>CloudPilot <em>Intelligence</em></span>
        </a>
        <div className="api-status"><span /> Live prediction API</div>
      </header>

      <section className="hero" id="top">
        <div>
          <p className="eyebrow">ML-POWERED RETENTION</p>
          <h1>See churn risk<br /><i>before</i> it happens.</h1>
          <p className="intro">Explore churn risk with a local demo model, then use the result to guide a human retention decision.</p>
        </div>
        <div className="hero-stat">
          <span>Model selection metric</span>
          <strong>F1 <b>0.619</b></strong>
          <small>Random Forest classifier</small>
        </div>
      </section>

      <section className="workspace">
        <form className="customer-card" onSubmit={predict}>
          <div className="card-heading">
            <div><p className="eyebrow">CUSTOMER PROFILE</p><h2>Evaluate a customer</h2></div>
            <button className="reset" type="button" onClick={() => { setCustomer(initialCustomer); setResult(null); setError(""); }}>Reset</button>
          </div>
          <div className="field-grid">
            {fields.map(([name, label, options]) => (
              <label key={name} className={name === "PaymentMethod" ? "wide" : ""}>
                <span>{label}</span>
                {Array.isArray(options) ? (
                  <select value={customer[name]} onChange={(event) => updateField(name, event.target.value)}>
                    {options.map((option) => <option key={option} value={option}>{option === "0" ? "No" : option === "1" ? "Yes" : option}</option>)}
                  </select>
                ) : (
                  <input type="number" min="0" step="any" value={customer[name]} onChange={(event) => updateField(name, event.target.value)} required />
                )}
              </label>
            ))}
          </div>
          <button className="predict-button" type="submit" disabled={status === "loading"}>
            {status === "loading" ? "Analyzing customer…" : "Run churn prediction"}
            <span>→</span>
          </button>
        </form>

        <aside className={`result-card ${status === "loading" ? "loading" : result ? (isHighRisk ? "risk" : "safe") : "empty"}`} aria-live="polite" aria-busy={status === "loading"}>
          <p className="eyebrow">PREDICTION OUTPUT</p>
          {status === "loading" ? (
            <div className="analysis-state" role="status">
              <div className="analysis-spinner" aria-hidden="true" />
              <h2>Analyzing customer</h2>
              <p>Reviewing the customer profile and estimating churn risk…</p>
              <div className="analysis-progress" aria-hidden="true"><i /></div>
              <span className="analysis-caption">RUNNING RANDOM FOREST MODEL</span>
            </div>
          ) : result ? (
            <>
              <div className="risk-label"><span className="signal" /> {isHighRisk ? "HIGH RETENTION RISK" : "LOW RETENTION RISK"}</div>
              <h2>{isHighRisk ? "Likely to churn" : "Likely to stay"}</h2>
              <div className="probability"><strong>{probability}<small>%</small></strong><span>churn probability</span></div>
              <div className="meter"><i style={{ width: `${probability}%` }} /></div>
              <p className="action">{isHighRisk ? "Recommended action: offer proactive support or a targeted retention incentive." : "Recommended action: maintain engagement and monitor future service changes."}</p>
              <footer>Model: {result.model_name}</footer>
            </>
          ) : (
            <>
              <div className="empty-orb">✦</div>
              <h2>Ready when you are</h2>
              <p>Complete the customer profile and run the model to receive an instant retention-risk assessment.</p>
              {error && <p className="error">{error}</p>}
            </>
          )}
        </aside>
      </section>
      <footer className="page-footer">Designed &amp; developed by Shevin Rukshan Rathnasinghe</footer>
    </main>
  );
}

export default App;
