import React, { useState } from "react";
import axios from "axios";
import "./App.css";

const ProgressDisplay = ({ percent, status }) => {
  // Style objects for a modern, self-contained look
  const styles = {
    progressSection: {
      maxWidth: '500px', // More compact width
      margin: '0 auto 2rem auto', // Centered with bottom margin
      background: 'rgba(30, 33, 42, 0.7)',
      borderRadius: '12px',
      padding: '1.5rem',
      border: '1px solid rgba(59, 130, 246, 0.2)',
      backdropFilter: 'blur(10px)',
      boxShadow: '0 0 30px rgba(59, 130, 246, 0.1)',
      textAlign: 'left',
    },
    header: {
      display: 'flex',
      justifyContent: 'space-between',
      alignItems: 'center',
      marginBottom: '0.5rem',
    },
    title: {
      color: '#E5E7EB',
      fontSize: '1rem',
      fontWeight: '600',
    },
    percentText: {
      color: '#3b82f6', // Matching UI blue
      fontSize: '1rem',
      fontWeight: '700',
      fontFamily: '"Courier New", Courier, monospace',
    },
    statusText: {
      color: '#9CA3AF',
      fontSize: '0.85rem',
      marginBottom: '1rem',
      fontFamily: '"Courier New", Courier, monospace',
      whiteSpace: 'nowrap',
      overflow: 'hidden',
      textOverflow: 'ellipsis',
    },
    progressContainer: {
      height: '8px',
      width: '100%',
      backgroundColor: 'rgba(15, 17, 23, 0.5)',
      borderRadius: '4px',
      overflow: 'hidden',
    },
    progressBar: {
      height: '100%',
      width: `${percent}%`,
      backgroundColor: '#3b82f6', // Matching UI blue
      borderRadius: '4px',
      transition: 'width 0.4s ease-in-out',
      position: 'relative',
      overflow: 'hidden',
    },
    // This creates the subtle "shimmer" animation
    shimmer: {
      position: 'absolute',
      top: '0',
      left: '0',
      width: '100%',
      height: '100%',
      background: 'linear-gradient(90deg, rgba(255,255,255,0) 0%, rgba(255,255,255,0.2) 50%, rgba(255,255,255,0) 100%)',
      animation: 'shimmer 2s infinite',
    }
  };
  return (
    <div style={styles.progressSection}>
      <div style={styles.header}>
        <h3 style={styles.title}>System Status</h3>
        <span style={styles.percentText}>{percent}%</span>
      </div>
      <p style={styles.statusText}>{status}</p>
      <div style={styles.progressContainer}>
        <div style={styles.progressBar}>
          <div style={styles.shimmer}></div>
        </div>
      </div>
    </div>
  );
}
const LOCATION_OPTIONS = [
  "United States",
  "India",
  "United Kingdom",
  "Australia",
  "Canada",
];

function App() {
  const [step, setStep] = useState(1);
  const [formData, setFormData] = useState({
    brand_website: "",
    brand_landing_page_url: "",
    google_ads_client_id: "",
    service_locations: "United States",
    search_volume: 1000,
    cvr: 0.02,
    cost: 0,
    high_bid: 2,
    start_date: "",
    end_date: "",
    competitors: "",
    n: 10,
    login_customer_id: "",
  });
  const [historicalFile, setHistoricalFile] = useState(null);
  const [keywords, setKeywords] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [historicalGenerated, setHistoricalGenerated] = useState(false);
  const [isAugmentedKeywords, setIsAugmentedKeywords] = useState(false);
  const [progressPercent, setProgressPercent] = useState(0);
  const [progressStatus, setProgressStatus] = useState("Idle");
  const [isAugmenting, setIsAugmenting] = useState(false)

  const SEEDWORDS_LIMIT_MSG = " note that no of seedwords must be les than equal to 20";

  const validateUrl = (url) => {
    try {
      new URL(url);
      return true;
    } catch {
      return false;
    }
  };

  const handleChange = (e) => {
    const { name, value } = e.target;

    if (name === "n") {
      const numeric = Number(value);
      if (!Number.isNaN(numeric)) {
        if (numeric > 20) {
          setError(SEEDWORDS_LIMIT_MSG);
          setFormData({ ...formData, n: 20 });
          return;
        } else if (error === SEEDWORDS_LIMIT_MSG) {
          setError("");
        }
        setFormData({ ...formData, n: numeric });
        return;
      }
    }

    if (name === "google_ads_client_id") {
      const digitsOnly = value.replace(/\D/g, "");
      setFormData({ ...formData, google_ads_client_id: digitsOnly });
      return;
    }

    if (name === "competitors") {
      setFormData({ ...formData, competitors: value });
      // Clear URL validation error if user is typing
      if (error === "Please enter a valid competitor URL") {
        setError("");
      }
      return;
    }

    setFormData({ ...formData, [name]: value });
  };

  const handleGetHistoricalData = () => {
    if (!formData.brand_website || !formData.brand_landing_page_url || !formData.google_ads_client_id || !formData.service_locations) {
      setError("Please fill in all required fields");
      return;
    }
    setError("");
    setStep(2);
  };

  const downloadAndPreviewCSV = async (blob, fileName, markHistorical = false) => {
    const csvText = await new Response(blob).text();
    const lines = csvText.split("\n").filter((line) => line.trim());

    if (lines.length <= 1) {
      setKeywords([]);
      setError("no keywords generated , change configurabole paramters ");
      return false;
    }

    const downloadUrl = window.URL.createObjectURL(new Blob([blob]));
    const link = document.createElement("a");
    link.href = downloadUrl;
    link.setAttribute("download", fileName);
    document.body.appendChild(link);
    link.click();
    link.remove();

    const headers = lines[0].split(",").map((h) => h.trim());
    const data = lines.slice(1, 11).map((line) => {
      const values = line.split(",");
      const row = {};
      headers.forEach((header, index) => {
        row[header] = values[index] ? values[index].trim() : "";
      });
      return row;
    });
    setKeywords(data);
    if (markHistorical) {
      setHistoricalGenerated(true);
      setIsAugmentedKeywords(false);
    }
    else {
      setIsAugmentedKeywords(true); // This now correctly sets the state for the augmented view
    }
    return true;
  };

    const sendAugmentedRequest = async () => {
    // --- 1. All initial validations remain the same ---
    if (!historicalFile) {
      setError("Please upload the historical keywords CSV");
      return;
    }
    // ... other validations ...
    setIsAugmenting(true);
    setError("");
    setKeywords([]);
    setProgressPercent(0);
    setProgressStatus("Step 1/2: Uploading historical keywords file...");

    // --- 2. First, upload the file to the NON-streaming endpoint ---
    const uploadFormData = new FormData();
    uploadFormData.append("historical_file", historicalFile);
    uploadFormData.append("google_ads_client_id", formData.google_ads_client_id);

    try {
        await axios.post(process.env.REACT_APP_BACKEND_URL + "get-augmented-keywords", uploadFormData);
    } catch (err) {
        console.error("File upload failed:", err);
        setError("Failed to upload the historical keywords file. Please try again.");
        setIsAugmenting(false);
        return;
    }
    
    // --- 3. If upload succeeds, open the EventSource connection for streaming ---
    setProgressStatus("Step 2/2: Starting keyword processing stream...");

    // Prepare query parameters for the streaming GET request
    const params = new URLSearchParams({
        brand_website: formData.brand_website,
        brand_landing_page_url: formData.brand_landing_page_url,
        google_ads_client_id: formData.google_ads_client_id,
        login_customer_id: formData.google_ads_client_id, // Or use a different field if needed
        service_locations: formData.service_locations,
        competitors: formData.competitors || "",
        n: Math.min(Number(formData.n) || 10, 20),
    });

    const streamUrl = `${process.env.REACT_APP_BACKEND_URL}get-augmented-keywords-stream?${params.toString()}`;
    const eventSource = new EventSource(streamUrl);

    eventSource.onopen = () => {
        setProgressStatus("Connection established. Starting pipeline...");
    };

    eventSource.onmessage = (event) => {
        const data = JSON.parse(event.data);
        
        // Handle progress updates
        if (data.stage !== 'Complete' && data.stage !== 'Error') {
            setProgressStatus(data.stage);
            setProgressPercent(data.percent);
        }
        
        // Handle the final successful message
        if (data.stage === 'Complete') {
          setProgressStatus("Finished!");
          setProgressPercent(100);
          // This is passing a STRING, which causes the issue
          downloadAndPreviewCSV(data.data, `augmented_keywords_${formData.google_ads_client_id}.csv`);
          setIsAugmenting(false);
          eventSource.close();
      }
        
        // Handle an error message sent from the backend
        if (data.stage === 'Error') {
            setError(`An error occurred during processing: ${data.error}`);
            setIsAugmenting(false);
            eventSource.close();
        }
    };

    eventSource.onerror = (err) => {
        console.error("EventSource failed:", err);
        setError("A network error occurred. The connection to the server was lost.");
        setIsAugmenting(false);
        eventSource.close();
    };
  };

  const validateNumbers = () => {
    const numericFields = {
      search_volume: formData.search_volume,
      cvr: formData.cvr,
      cost: formData.cost,
      high_bid: formData.high_bid,
    };
    for (const [key, value] of Object.entries(numericFields)) {
      if (value === "" || value === null || Number.isNaN(Number(value))) {
        setError(`Please provide a valid number for ${key.replace(/_/g, " ")}`);
        return false;
      }
    }
    return true;
  };

  const sendKeywordsRequest = async () => {
    if (!validateNumbers()) return;

    setLoading(true);
    setError("");

    const fd = new FormData();
    fd.append("brand_website", formData.brand_website);
    fd.append("brand_landing_page_url", formData.brand_landing_page_url);
    fd.append("google_ads_client_id", formData.google_ads_client_id);
    fd.append("service_locations", formData.service_locations);
    fd.append("search_volume", String(formData.search_volume));
    fd.append("cvr", String(formData.cvr));
    fd.append("cost", String(formData.cost));
    fd.append("high_bid", String(formData.high_bid));
    fd.append("start_date", formData.start_date || "");
    fd.append("end_date", formData.end_date || "");

    try {
      const response = await axios.post( process.env.REACT_APP_BACKEND_URL+"get-keywords", fd, {
        responseType: "blob",
      });
      await downloadAndPreviewCSV(response.data, "historical_keywords.csv", true);
    } catch (err) {
      console.error("Error fetching keywords:", err);
      setError("Error fetching keywords. Please check inputs and try again.");
    } finally {
      setLoading(false);
    }
  };

  

  const handleGetKeywords = () => {
    sendKeywordsRequest();
  };

  const handleGetAugmentedKeywords = () => {
    sendAugmentedRequest();
  };

  const goBack = () => {
    setStep(step - 1);
    if (step === 1) {
      setKeywords([]);
      setError("");
      setIsAugmentedKeywords(false);
  }
};

  return (
    <div className="app">
      <div className="background-grid"></div>
      <div className="container">
        <div className="header">
          <h1>Keyword Planner Agent</h1>
          <p>Generate high-performing keywords for your campaigns</p>
        </div>

        {/* Step Indicator */}
        <div className="step-indicator">
          <div className={`step ${step >= 1 ? "active" : ""}`}>
            <div className="step-number">1</div>
            <span>Basic Info</span>
          </div>
          <div className="step-line"></div>
          <div className={`step ${step >= 2 ? "active" : ""}`}>
            <div className="step-number">2</div>
            <span>Parameters</span>
          </div>
          <div className="step-line"></div>
          <div className={`step ${step >= 3 ? "active" : ""}`}>
            <div className="step-number">3</div>
            <span>Augmentation</span>
          </div>
        </div>
        {/* =============================================================== */}
        {/* THE FIX: ADD THIS ENTIRE BLOCK OF CODE RIGHT HERE               */}
        {isAugmenting && (
          <div className="form-section">
            <ProgressDisplay 
              percent={progressPercent} 
              status={progressStatus} 
            />
          </div>
        )}
        {/* =============================================================== */}

        {error && <div className="error-message">{error}</div>}

        {/* Step 1: Basic Info */}
        {step === 1 && (
          <div className="form-section">
            <h2>Brand Information</h2>
            <p>Enter your basic brand details to get started</p>
            <div className="input-group">
              <label>Brand Website</label>
              <input type="url" name="brand_website" value={formData.brand_website} onChange={handleChange} placeholder="https://yourwebsite.com" required />
            </div>
            <div className="input-group">
              <label>Brand Landing Page URL</label>
              <input type="url" name="brand_landing_page_url" value={formData.brand_landing_page_url} onChange={handleChange} placeholder="https://yourwebsite.com/landing-page" required />
            </div>
            <div className="input-group">
              <label>Google Ads Client ID</label>
              <input type="text" inputMode="numeric" name="google_ads_client_id" value={formData.google_ads_client_id} onChange={handleChange} placeholder="1234567890" required />
            </div>
            <div className="input-group">
              <label>Service Locations</label>
              <select name="service_locations" value={formData.service_locations} onChange={handleChange}>
                {LOCATION_OPTIONS.map((loc) => (
                  <option key={loc} value={loc}>{loc}</option>
                ))}
              </select>
            </div>
            <button className="btn-primary" onClick={handleGetHistoricalData}>
              Next
            </button>
          </div>
        )}

        {/* Step 2: Parameters */}
        {step === 2 && (
          <div className="form-section">
            <h2>Campaign Parameters</h2>
            <p>Configure your campaign settings for optimal results</p>
            <div className="form-grid">
              <div className="input-group">
                <label>Minimum Search Volume</label>
                <input type="number" name="search_volume" value={formData.search_volume} onChange={handleChange} />
              </div>
              <div className="input-group">
                <label>Minimum CVR</label>
                <input type="number" step="0.01" name="cvr" value={formData.cvr} onChange={handleChange} />
              </div>
              <div className="input-group">
                <label>Minimum Cost</label>
                <input type="number" step="0.01" name="cost" value={formData.cost} onChange={handleChange} />
              </div>
              <div className="input-group">
                <label>High Bid</label>
                <input type="number" step="0.01" name="high_bid" value={formData.high_bid} onChange={handleChange} />
              </div>
              <div className="input-group">
                <label>Start Date (optional)</label>
                <input type="date" name="start_date" value={formData.start_date} onChange={handleChange} />
              </div>
              <div className="input-group">
                <label>End Date (optional)</label>
                <input type="date" name="end_date" value={formData.end_date} onChange={handleChange} />
              </div>
            </div>
            <div className="button-group">
              <button className="btn-secondary" onClick={() => setStep(1)}>Back</button>
              <button className="btn-primary" onClick={sendKeywordsRequest} disabled={loading}>
                {loading ? "Processing..." : "Generate Historical Keywords"}
              </button>
              {historicalGenerated && (
                <button className="btn-primary" onClick={() => setStep(3)}>Generate Augmented Keywords</button>
              )}
            </div>
          </div>
        )}

        {/* Step 3: Augmentation */}
        {step === 3 && (
          <div className="form-section">
            <h2>Augmentation Settings</h2>
            <p>Upload your historical CSV and add competitor details (optional)</p>

            <div className="input-group">
              <label>Historical Keywords CSV</label>
              <input type="file" accept=".csv" onChange={(e) => setHistoricalFile(e.target.files && e.target.files[0] ? e.target.files[0] : null)} />
            </div>

            <div className="input-group">
              <label>Competitor URL (optional)</label>
              <input type="text" name="competitors" value={formData.competitors} onChange={handleChange} placeholder="https://competitor.com" />
            </div>

            <div className="input-group">
              <label>Top N Keywords to Seed</label>
              <input type="number" name="n" min="1" max="20" value={formData.n} onChange={handleChange} placeholder="10" />
            </div>

            <div className="button-group">
              <button className="btn-secondary" onClick={() => setStep(2)}>Back</button>
              <button className="btn-primary" onClick={sendAugmentedRequest} disabled={loading}>
                {loading ? "Processing..." : "Get Augmented Keywords"}
              </button>
            </div>
          </div>
        )}

        {/* Results */}
        {keywords.length > 0 && (
          <div className="results-section">
            <h2>Generated Keywords</h2>
            <p>Top 10 keywords from your analysis {isAugmentedKeywords ? "(sorted by search volume)" : ""}</p>
            <div className="table-container">
              <table className="keywords-table">
                <thead>
                  <tr>
                    {/* ...inside your <thead> for augmented keywords... */}
                    {isAugmentedKeywords ? (
                          <>
                            <th>Keyword</th>
                            <th>Search Volume</th>
                            <th>High Bid</th>
                            <th>Low Bid</th>
                            <th>Landing Page Relevancy</th>
                            <th>Overall Site Relevance</th>
                            <th>P Score</th> {/* <--- CORRECTED */}
                            <th>Confidence Level</th> {/* <--- CORRECTED */}
                          </>
                      ) : (
                    <>
                      <th>Keyword</th>
                      <th>Search Volume</th>
                      <th>Low Bid</th>
                      <th>High Bid</th>
                      <th>CVR</th>
                      <th>Cost</th>
                    </>
                  )}

                  </tr>
                </thead>
                <tbody>
                  {keywords.map((row, rowIndex) => (
                    <tr key={rowIndex}>
                      {isAugmentedKeywords ? (
                        <>
                          <td className="bold">{row.Keyword || ""}</td>
                          <td>{row.search_volume ?? ""}</td>
                          <td>${row.high_bid ?? ""}</td>
                          <td>${row.low_bid ?? ""}</td>
                          <td>
                            {Number.isFinite(parseFloat(row.landing_page_relevancy))
                              ? `${(parseFloat(row.landing_page_relevancy) * 100).toFixed(1)}%`
                              : ""}
                          </td>
                          <td>
                            {Number.isFinite(parseFloat(row.overall_site_relevance))
                              ? `${(parseFloat(row.overall_site_relevance) * 100).toFixed(1)}%`
                              : ""}
                          </td>
                          {/* Score: prefer llm_cvr_score, else p_score */}
                          <td>{row.llm_cvr_score ?? row.p_score ?? ""}</td>
                          {/* Confidence: prefer single merged level, else show GPT/Claude if present */}
                          <td>
                            {row.confidence_level
                              ? row.confidence_level
                              : [row.gpt_conf_level, row.claude_conf_level].filter(Boolean).join(" / ")}
                          </td>
                        </>
                      ) : (
                        <>
                          <td className="bold">{row.Keyword || ""}</td>
                          <td>{row.search_volume || ""}</td>
                          <td>${row.low_bid || ""}</td>
                          <td>${row.high_bid || ""}</td>
                          <td>{(row.cvr * 100 || 0).toFixed(2)}%</td>
                          <td>${row.cost || ""}</td>
                        </>
                      )}

                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="download-info">
              <p>📥 CSV file has been downloaded to your device</p>
              {isAugmentedKeywords && (
                <p className="note">Note: The full CSV contains additional columns including GPT/Claude analysis and reasoning</p>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
