import React, { useState } from "react";
import axios from "axios";
import "./App.css";

const ProgressDisplay = ({ percent, status }) => {
  // Style objects for a modern, self-contained look
  const styles = {
    progressSection: {
       maxWidth: '500px',
      width: '100%', // Ensures it takes up space within its container
      margin: '0 auto 2rem auto',
      background: 'rgba(30, 33, 42, 0.7)',
      borderRadius: '12px',
      padding: '1.5rem',
      border: '1px solid rgba(59, 130, 246, 0.2)',
      backdropFilter: 'blur(10px)',
      boxShadow: '0 0 30px rgba(59, 130, 246, 0.1)',
      textAlign: 'left',
      // FIX: Set a minimum height to prevent resizing
      minHeight: '110px', 
      display: 'flex',
      flexDirection: 'column',
      justifyContent: 'center',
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
      // FIX: Set a height to ensure consistent layout
      height: '1.2em',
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

const fmtPct01 = (v) => {
    if (v === undefined || v === null || v === "") return "";
    const n = Number(v);
    if (!Number.isFinite(n)) return "";
    return `${(n * 100).toFixed(1)}%`;
  };

  const fmtPct100 = (v) => {
    if (v === undefined || v === null || v === "") return "";
    const n = Number(v);
    if (!Number.isFinite(n)) return "";
    return `${n.toFixed(0)}%`;
  };

  const fmtMoney = (v) => {
    if (v === undefined || v === null || v === "") return "";
    const n = Number(v);
    if (!Number.isFinite(n)) return "";
    return `$${n.toFixed(2)}`;
  };

function App() {
  const [keywordSource, setKeywordSource] = useState('generate');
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
  const [landingPages, setLandingPages] = useState([""]);
  const [useHistoricalData, setUseHistoricalData] = useState(true);
  const [historicalFile, setHistoricalFile] = useState(null);
  const [keywords, setKeywords] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [historicalGenerated, setHistoricalGenerated] = useState(false);
  const [isAugmentedKeywords, setIsAugmentedKeywords] = useState(false);
  const [progressPercent, setProgressPercent] = useState(0);
  const [progressStatus, setProgressStatus] = useState("Idle");
  const [isAugmenting, setIsAugmenting] = useState(false)
  const [processCompleted, setProcessCompleted] = useState(false);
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
  };

  const downloadAndPreviewCSV = async (blob, fileName, isAugmented = false) => {
    try {
      // FIX #1: Use the standard and correct method to read text from a blob
      const csvText = await blob.text();
      const lines = csvText.split("\n").filter(line => line.trim());

      if (lines.length <= 1) {
        setKeywords([]);
        setError("No keywords were generated. Please try adjusting the parameters.");
        return; // Simplified early exit
      }

      // FIX #2: Correctly create the download URL directly from the blob
      const downloadUrl = window.URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = downloadUrl;
      link.setAttribute("download", fileName);
      document.body.appendChild(link);
      link.click();
      link.remove();

      const headers = lines[0].split(",").map(h => h.trim().replaceAll('"', ''));
      const data = lines.slice(1, 11).map(line => {
        const values = line.split(",");
        let row = {};
        headers.forEach((header, i) => { row[header] = values[i] ? values[i].trim().replaceAll('"', '') : "" });
        return row;
      });

      setKeywords(data);

      // FIX #3: Use the 'isAugmented' parameter consistently
      if (isAugmented) {
        setIsAugmentedKeywords(true); // This tells the UI to show the new headers
      } else {
        setHistoricalGenerated(true); // This is for the historical keywords
        setIsAugmentedKeywords(false);
      }
    } catch (e) {
      console.error("Failed to read or process blob:", e);
      setError("An error occurred while processing the final keywords file.");
    }
  };
  const handleLandingPageChange = (index, value) => {
    const updatedPages = [...landingPages];
    updatedPages[index] = value;
    setLandingPages(updatedPages);
  };

  const addLandingPageInput = () => {
    setLandingPages([...landingPages, ""]); // Add a new empty string to the array
  };

  const removeLandingPageInput = (index) => {
    if (landingPages.length > 1) { // Prevent removing the last input
      const updatedPages = landingPages.filter((_, i) => i !== index);
      setLandingPages(updatedPages);
    }
  };

  const handleGetAugmentedKeywords = async () => {
      // --- Initial Setup ---
      setError("");
      setProcessCompleted(false);
      setIsAugmenting(true);
      setKeywords([]);
      setProgressPercent(0);
      setProgressStatus("Initializing process...");

      // --- A new helper function to run the second half of the process ---

      const runAugmentationStream = async (fileToProcess) => {
        try {
          // 1. Upload the file to the first endpoint
          setProgressStatus("Preparing for augmentation...");
          setProgressPercent(25);
          const uploadFormData = new FormData();
          uploadFormData.append("historical_file", fileToProcess);
          uploadFormData.append("google_ads_client_id", formData.google_ads_client_id);
          await axios.post(process.env.REACT_APP_BACKEND_URL + "get-augmented-keywords", uploadFormData);

          // 2. Connect to the streaming endpoint
          setProgressStatus("Connecting to processing stream...");
          const params = new URLSearchParams();

          // Loop through the landingPages state array and append each URL
          landingPages.filter(url => url.trim() !== "").forEach(url => {
            params.append('brand_landing_page_url', url);
          });

          // Append all other necessary parameters
          params.append('brand_website', formData.brand_website);
          params.append('google_ads_client_id', formData.google_ads_client_id);
          params.append('login_customer_id', formData.google_ads_client_id);
          params.append('service_locations', formData.service_locations);
          params.append('competitors', formData.competitors || "");
          params.append('n', formData.n);
          const streamUrl = `${process.env.REACT_APP_BACKEND_URL}get-augmented-keywords-stream?${params.toString()}`;
          const eventSource = new EventSource(streamUrl);
          
          // THE FIX: Added the complete logic for the event handlers
          eventSource.onmessage = (event) => {
            const data = JSON.parse(event.data);
            if (data.stage === 'Complete') {
              const blob = new Blob([data.data], { type: 'text/csv' });
              downloadAndPreviewCSV(blob, `augmented_keywords_${formData.google_ads_client_id}.csv`, true);
              setIsAugmenting(false);
              setProcessCompleted(true);
              eventSource.close();
            } else if (data.stage === 'Error') {
              setError(`An error occurred: ${data.error}`);
              setIsAugmenting(false);
              setProcessCompleted(true);
              eventSource.close();
            } else {
              setProgressStatus(data.stage);
              setProgressPercent(data.percent);
            }
          };
          eventSource.onerror = () => {
            setError("A network error occurred with the stream. The connection was lost.");
            setIsAugmenting(false);
            setProcessCompleted(true);
            eventSource.close();
          };

        } catch (err) {
          setError("An error occurred while preparing the augmentation process.");
          setIsAugmenting(false);
          setProcessCompleted(true);
        }
      };

      // --- Main Logic: Choose one of three distinct paths ---

      // Path 1: User unchecked the box, wants to use Brand URL
      if (!useHistoricalData) {
        setProgressStatus("Preparing to generate keywords from Brand URL...");
        setProgressPercent(5);
        const emptyBlob = new Blob([""], { type: 'text/csv' });
        await runAugmentationStream(emptyBlob);
        return;
      }

      // Path 2: User checked the box and wants to upload a file
      if (useHistoricalData && keywordSource === 'upload') {
        if (!historicalFile) {
          setError("Please upload a historical keywords file to proceed.");
          setIsAugmenting(false);
          setProcessCompleted(true);
          return;
        }
        await runAugmentationStream(historicalFile);
        return;
      }

      // Path 3: User checked the box and wants to generate a file
      if (useHistoricalData && keywordSource === 'generate') {
        try {
          setProgressStatus("Generating historical keywords...");
          setProgressPercent(10);
          const fd = new FormData();
          // ... append all form data for historical generation ...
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

          const response = await axios.post(process.env.REACT_APP_BACKEND_URL + "get-keywords", fd, { responseType: "blob" });
          
          if (response.data.size < 50) {
            setError("No historical data found in Google Ads. Please try a wider date range or uncheck 'Use Historical Keywords'.");
            setIsAugmenting(false);
            setProcessCompleted(true);
            return;
          }
          await runAugmentationStream(response.data);
        } catch (err) {
          setError("Failed to generate historical keywords. Please check parameters and try again.");
          setIsAugmenting(false);
          setProcessCompleted(true);
        }
        return;
      }
    };

  const handleStartNewAnalysis = () => {
    setProcessCompleted(false);
    setKeywords([]);
    setError("");
    setIsAugmentedKeywords(false);
  };

  return (
    <div className="app">
      <div className="background-grid"></div>
      <div className="container">
        <div className="header">
          <h1>Keyword Planner Agent</h1>
          <p>AI-powered keyword research assistant</p>
        </div>

        {isAugmenting && <ProgressDisplay percent={progressPercent} status={progressStatus} />}
        
        {/* Show error only when the process is complete */}
        {processCompleted && error && <div className="error-message">{error}</div>}

        {/* MODIFIED: The form is now hidden when the process is complete */}
        {!isAugmenting && !processCompleted && (
          <div className="form-section">
            {/* All of your form content (Brand Info, Radios, Inputs, etc.) goes here */}
            <h2>Brand Information</h2>
            <div className="form-grid">
              <div className="input-group"><label>Brand Website URL *</label><input type="url" name="brand_website" value={formData.brand_website} onChange={handleChange} placeholder="https://yourwebsite.com" required /></div>
            <div className="input-group">
              <label>Brand Landing Page URLs *</label>
              
              {landingPages.map((url, index) => (
                <div key={index} className="dynamic-url-input">
                  <span>{index + 1})</span>
                  <input
                    type="url"
                    value={url}
                    onChange={(e) => handleLandingPageChange(index, e.target.value)}
                    placeholder="https://yourwebsite.com/page"
                    required
                  />
                  {landingPages.length > 1 && (
                    <button type="button" className="btn-subtle remove" onClick={() => removeLandingPageInput(index)}>
                      {/* Using an SVG for the remove icon */}
                      <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" style={{width: '16px', height: '16px'}}>
                        <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 12h-15" />
                      </svg>
                    </button>
                  )}
                </div>
              ))}

              {/* MODIFIED: Replaced the old button with the new action bar */}
              <button type="button" className="add-url-action" onClick={addLandingPageInput}>
                <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" d="M12 4.5v15m7.5-7.5h-15" />
                </svg>
                Add Another URL
              </button>
            </div>
              <div className="input-group"><label>Google Ads Client ID *</label><input type="text" name="google_ads_client_id" value={formData.google_ads_client_id} onChange={handleChange} placeholder="123-456-7890" required /></div>
              <div className="input-group"><label>Service Location *</label><select name="service_locations" value={formData.service_locations} onChange={handleChange}>{LOCATION_OPTIONS.map(loc => <option key={loc} value={loc}>{loc}</option>)}</select></div>
            </div>
            <div className="input-group" style={{marginBottom: '2.5rem'}}><label>Competitor URL (Optional)</label><input type="text" name="competitors" value={formData.competitors} onChange={handleChange} placeholder="https://competitor.com" /></div>
            <h2>Historical Keywords</h2>
            <div className="checkbox-container" >
              <input type="checkbox" id="useHistorical" checked={useHistoricalData} onChange={(e) => setUseHistoricalData(e.target.checked)} />
              <label htmlFor="useHistorical">Use Historical Keywords</label>
            </div>
            {useHistoricalData && (
              <div className="fade-in">
                <div className="keyword-source-container">
                  <div className="keyword-source-option">
                    <input type="radio" id="generate" name="keywordSource" value="generate" checked={keywordSource === 'generate'} onChange={() => setKeywordSource('generate')} />
                    <label htmlFor="generate">Generate Historical Keywords</label>
                  </div>
                  <div className="keyword-source-option">
                    <input type="radio" id="upload" name="keywordSource" value="upload" checked={keywordSource === 'upload'} onChange={() => setKeywordSource('upload')} />
                    <label htmlFor="upload">Upload Historical Keywords (CSV)</label>
                  </div>
                </div>
                {keywordSource === 'generate' && (
                  <div className="form-grid">
                    <div className="input-group"><label>Minimum Search Volume *</label><input type="number" name="search_volume" value={formData.search_volume} onChange={handleChange} /></div>
                    <div className="input-group"><label>Minimum CVR *</label><input type="number" step="0.01" name="cvr" value={formData.cvr} onChange={handleChange} /></div>
                    <div className="input-group"><label>Minimum Cost *</label><input type="number" step="0.01" name="cost" value={formData.cost} onChange={handleChange} /></div>
                    <div className="input-group"><label>High Bid *</label><input type="number" step="0.01" name="high_bid" value={formData.high_bid} onChange={handleChange} /></div>
                    <div className="input-group"><label>Top N Seed Keywords (max 20) *</label><input type="number" name="n" min="1" max="20" value={formData.n} onChange={handleChange} /></div>
                    <div className="input-group"><label>Start Date (Optional)</label><input type="date" name="start_date" value={formData.start_date} onChange={handleChange} /></div>
                    <div className="input-group"><label>End Date (Optional)</label><input type="date" name="end_date" value={formData.end_date} onChange={handleChange} /></div>
                  </div>
                )}
                {keywordSource === 'upload' && (
                  <div className="input-group" style={{marginTop: '1rem'}}>
                    <label>Upload Historical Keywords CSV</label>
                    <input type="file" accept=".csv" onChange={(e) => setHistoricalFile(e.target.files[0])} />
                  </div>
                )}
              </div>
            )}
            
            <div className="button-group">
              <button className="btn-primary" onClick={handleGetAugmentedKeywords} disabled={isAugmenting}>
                {isAugmenting ? "Processing..." : "Get Augmented Keywords"}
              </button>
            </div>
          </div>
        )}

        {/* MODIFIED: Results now show only when the process is complete */}
        {!isAugmenting && processCompleted && keywords.length > 0 && (
          <div className="results-section">
            {/* Your results table JSX goes here */}
            <h2>Generated Keywords</h2>
            <p>Top 10 keywords from your analysis</p>
            <div className="table-container">
              <table className="keywords-table">
                <thead>
                  <tr>
                    {isAugmentedKeywords ? (
                      <>
                        <th>Keyword</th>
                        <th>Search Volume</th>
                        <th>High Bid</th>
                        <th>Low Bid</th>
                        <th>LP Relevancy</th>
                        <th>Site Relevance</th>
                        <th>CTR Score</th>
                        <th>CVR Score</th>
                        <th>CPC</th>
                        <th>TOPSIS</th>
                        <th>Rank</th>
                      </>       ) : (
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
                          <td>{fmtMoney(row.high_bid)}</td>
                          <td>{fmtMoney(row.low_bid)}</td>
                          <td>{row.landing_page_relevancy}</td>
                          <td>{row.overall_site_relevance}</td>
                          <td>{row.ctr_score}</td>
                          <td>{row.cvr_score}</td>
                          <td>{fmtMoney(row.cpc)}</td>
                          <td>{row.topsis_score !== undefined && row.topsis_score !== null && row.topsis_score !== "" ? Number(row.topsis_score).toFixed(3) : ""}</td>
                          <td>{row.topsis_rank ?? ""}</td>
                        </>
                      ) : (
                         <>
                          <td className="bold">{row.Keyword || ""}</td>
                          <td>{row.search_volume || ""}</td>
                          <td>{fmtMoney(row.low_bid)}</td>
                          <td>{fmtMoney(row.high_bid)}</td>
                          <td>{((row.cvr ?? 0) * 100).toFixed(2)}%</td>
                          <td>{fmtMoney(row.cost)}</td>
                        </>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="download-info">
              <p>📥 CSV file has been downloaded to your device</p>
            </div>
          </div>
        )}

        {/* NEW: Button to start a new analysis, appears with the results */}
        {!isAugmenting && processCompleted && (
          <div className="button-group" style={{ justifyContent: 'center', marginTop: '2rem' }}>
            <button className="btn-primary" onClick={handleStartNewAnalysis}>
              Start New Analysis
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;





