import React, { useState } from "react";
import axios from "axios";
import "./App.css";

const ProgressDisplay = ({ percent, status }) => {
  // Style objects for a modern, self-contained look
  const styles = {
    progressSection: {
      maxWidth: '500px',
      width: '100%',
      margin: '0 auto 2rem auto',
      background: 'rgba(30, 33, 42, 0.7)',
      borderRadius: '12px',
      padding: '1.5rem',
      border: '1px solid rgba(59, 130, 246, 0.2)',
      backdropFilter: 'blur(10px)',
      boxShadow: '0 0 30px rgba(59, 130, 246, 0.1)',
      textAlign: 'left',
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
      color: '#3b82f6',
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
      backgroundColor: '#3b82f6',
      borderRadius: '4px',
      transition: 'width 0.4s ease-in-out',
      position: 'relative',
      overflow: 'hidden',
    },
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
  const apiBase = (process.env.REACT_APP_BACKEND_URL || "").replace(/\/?$/, "/");

  const [keywordSource, setKeywordSource] = useState('generate');
  const [formData, setFormData] = useState({
    brand_website: "",
    brand_landing_page_url: "", // used for historical generation fallback (single LP)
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
  const [zipDownloaded, setZipDownloaded] = useState(false); // kept for backward-compat
  const [receivedFiles, setReceivedFiles] = useState([]); // [{filename, landing_url, rows}, ...]
  const SEEDWORDS_LIMIT_MSG = " note that no of seedwords must be les than equal to 20";

  const validateUrl = (url) => {
    try {
      new URL(url);
      return true;
    } catch {
      return false;
    }
  };

  const saveTextAsFile = (text, filename, mime = "text/csv") => {
    const blob = new Blob([text], { type: mime });
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.setAttribute("download", filename);
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => window.URL.revokeObjectURL(url), 0);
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
      const csvText = await blob.text();
      const lines = csvText.split("\n").filter(line => line.trim());

      if (lines.length <= 1) {
        setKeywords([]);
        setError("No keywords were generated. Please try adjusting the parameters.");
        return;
      }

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

      if (isAugmented) {
        setIsAugmentedKeywords(true);
      } else {
        setHistoricalGenerated(true);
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
    setLandingPages([...landingPages, ""]);
  };

  const removeLandingPageInput = (index) => {
    if (landingPages.length > 1) {
      const updatedPages = landingPages.filter((_, i) => i !== index);
      setLandingPages(updatedPages);
    }
  };

  const b64ToBlob = (b64, contentType) => {
    const byteCharacters = atob(b64);
    const byteArrays = [];
    const sliceSize = 1024;
    for (let offset = 0; offset < byteCharacters.length; offset += sliceSize) {
      const slice = byteCharacters.slice(offset, offset + sliceSize);
      const byteNumbers = new Array(slice.length);
      for (let i = 0; i < slice.length; i++) byteNumbers[i] = slice.charCodeAt(i);
      byteArrays.push(new Uint8Array(byteNumbers));
    }
    return new Blob(byteArrays, { type: contentType });
  };

  const handleGetAugmentedKeywords = async () => {
    setError("");
    setZipDownloaded(false);
    setProcessCompleted(false);
    setIsAugmenting(true);
    setKeywords([]);
    setReceivedFiles([]);
    setProgressPercent(0);
    setProgressStatus("Initializing process...");

    // Basic validation: need at least one LP and a brand website + client ID
    const lpListPre = landingPages.map(u => u.trim()).filter(Boolean);
    if (!formData.brand_website || lpListPre.length === 0 || !formData.google_ads_client_id) {
      setIsAugmenting(false);
      setProcessCompleted(true);
      setError("Please provide brand website, Google Ads Client ID, and at least one landing page URL.");
      return;
    }

    const runAugmentationStream = async (fileToProcess) => {
      try {
        setProgressStatus("Preparing for augmentation...");
        setProgressPercent(25);
        const uploadFormData = new FormData();
        uploadFormData.append("historical_file", fileToProcess);
        uploadFormData.append("google_ads_client_id", formData.google_ads_client_id);
        await axios.post(apiBase + "get-augmented-keywords", uploadFormData);

        setProgressStatus("Connecting to processing stream...");
        const params = new URLSearchParams();

        // Repeated keys for FastAPI List[...] parsing (prevents 422)
        const lpList = landingPages.map(u => u.trim()).filter(Boolean);
        if (lpList.length === 0) {
          setError("Please add at least one landing page URL.");
          setIsAugmenting(false);
          setProcessCompleted(true);
          return;
        }
        lpList.forEach(u => params.append('brand_landing_page_urls', u));

        params.append('brand_website', String(formData.brand_website || ""));
        params.append('google_ads_client_id', String(formData.google_ads_client_id || ""));
        // Prefer a distinct login customer id if provided; else fallback to client id
        params.append('login_customer_id', String(formData.login_customer_id || formData.google_ads_client_id || ""));
        params.append('service_locations', String(formData.service_locations || ""));
        params.append('competitors', String(formData.competitors || ""));
        params.append('n', String(formData.n || 10));

        const streamUrl = `${apiBase}/get-augmented-keywords-stream?${params.toString()}`;
        const eventSource = new EventSource(streamUrl);

        eventSource.onmessage = (event) => {
          try {
            const data = JSON.parse(event.data);

            // Optional: show LP assignment distribution if backend emits it
            if (data.counts && typeof data.counts === 'object') {
              const summary = Object.entries(data.counts)
                .map(([url, n]) => `${n} → ${url}`)
                .join('  |  ');
              setProgressStatus(`LP assignment: ${summary}`);
              setProgressPercent(prev => Math.max(prev, data.percent ?? prev ?? 46));
              return;
            }

            // Store FileReady data for later download when process completes
            if (data.stage === 'FileReady') {
              if (typeof data.data === 'string' && data.filename) {
                // Track in UI and store data for download
                setReceivedFiles(prev => {
                // Deduplicate based on filename
                const newFile = { 
                  filename: data.filename, 
                  landing_url: data.landing_url, 
                  rows: Number(data.rows || 0),
                  data: data.data // Store the CSV data
                };
                
                // Remove any existing file with the same filename
                const filtered = prev.filter(f => f.filename !== data.filename);
                
                return [...filtered, newFile];
              });

                // Switch UI to augmented columns
                setIsAugmentedKeywords(true);

                // Preview the first file received (top 10 rows)
                if (keywords.length === 0) {
                  const lines = data.data.split("\n").filter(line => line.trim());
                  if (lines.length > 1) {
                    const headers = lines[0].split(",").map(h => h.trim().replaceAll('"', ''));
                    const rows = lines.slice(1, 11).map(line => {
                      const values = line.split(",");
                      const row = {};
                      headers.forEach((h, i) => {
                        row[h] = values[i] ? values[i].trim().replaceAll('"', '') : "";
                      });
                      return row;
                    });
                    setKeywords(rows);
                  }
                }

                setProgressStatus(`Saved ${data.filename} (${data.rows ?? "?"} rows)`);
                setProgressPercent(prev => Math.max(prev, data.percent ?? 90));
              }
              return; // don't fall through
            }

            if (data.stage === 'Complete') {
              // Process is complete, now download all files
              setProgressStatus("Starting downloads...");
              
              // Only handle new-style files, ignore legacy data
              const downloadPromises = [];
              
              // Use a Set to track filenames we've already processed
              const processedFiles = new Set();
              
              setReceivedFiles(prevFiles => {
                // Queue up downloads in order, but only once per unique filename
                prevFiles.forEach((file, index) => {
                  if (file.data && !processedFiles.has(file.filename)) {
                    processedFiles.add(file.filename);
                    const promise = new Promise((resolve, reject) => {
                      try {
                        setTimeout(() => {
                          saveTextAsFile(file.data, file.filename, 'text/csv');
                          setProgressStatus(`Downloaded ${processedFiles.size} of ${new Set(prevFiles.map(f => f.filename)).size}: ${file.filename}`);
                          resolve();
                        }, processedFiles.size * 500); // Stagger downloads by 500ms
                      } catch (err) {
                        reject(err);
                      }
                    });
                    downloadPromises.push(promise);
                  }
                });
                return prevFiles;
              });

              // Wait for all downloads to complete
              Promise.all(downloadPromises)
                .then(() => {
                  setProgressStatus("All downloads completed successfully!");
                  setProgressPercent(100);
                })
                .catch(err => {
                  console.error("Download error:", err);
                  setError("Some downloads failed. Please try again.");
                });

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
              setProgressPercent(data.percent ?? progressPercent);
            }
          } catch (e) {
            console.error("Stream parse error:", e);
            setError("Malformed progress message from server.");
            setIsAugmenting(false);
            setProcessCompleted(true);
            eventSource.close();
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

    // Path 1: No historical file; use brand URL only
    if (!useHistoricalData) {
      setProgressStatus("Preparing to generate keywords from Brand URL...");
      setProgressPercent(5);
      const emptyBlob = new Blob([""], { type: 'text/csv' });
      await runAugmentationStream(emptyBlob);
      return;
    }

    // Path 2: Upload provided CSV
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

    // Path 3: Generate historical CSV via backend first
    if (useHistoricalData && keywordSource === 'generate') {
      try {
        setProgressStatus("Generating historical keywords...");
        setProgressPercent(10);

        // Use first landing page as the single LP for historical generation
        const firstLP = landingPages.map(u => u.trim()).filter(Boolean)[0] || formData.brand_landing_page_url;
        if (!firstLP) {
          setError("Please provide at least one landing page URL for historical generation.");
          setIsAugmenting(false);
          setProcessCompleted(true);
          return;
        }

        const fd = new FormData();
        fd.append("brand_website", formData.brand_website);
        fd.append("brand_landing_page_url", firstLP); // backend /get-keywords expects single param
        fd.append("google_ads_client_id", formData.google_ads_client_id);
        fd.append("service_locations", formData.service_locations);
        fd.append("search_volume", String(formData.search_volume));
        fd.append("cvr", String(formData.cvr));
        fd.append("cost", String(formData.cost));
        fd.append("high_bid", String(formData.high_bid));
        fd.append("start_date", formData.start_date || "");
        fd.append("end_date", formData.end_date || "");

        const response = await axios.post(apiBase + "/get-keywords", fd, { responseType: "blob" });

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
    setZipDownloaded(false);
    setIsAugmentedKeywords(false);
    setReceivedFiles([]);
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

        {processCompleted && error && <div className="error-message">{error}</div>}

        {!isAugmenting && !processCompleted && (
          <div className="form-section">
            <h2>Brand Information</h2>
            <div className="form-grid">
              <div className="input-group" style={{ gridColumn: '1 / -1' }}>
                <label>Brand Website URL *</label>
                <input
                  type="url"
                  name="brand_website"
                  value={formData.brand_website}
                  onChange={handleChange}
                  placeholder="https://yourwebsite.com"
                  required
                />
              </div>

              <div className="input-group" style={{ gridColumn: '1 / -1' }}>
              <div className="input-group-header">
                <label>Brand Landing Page URLs *</label>
                <button type="button" className="btn-icon add" onClick={addLandingPageInput} title="Add another URL">
                    <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={2} stroke="currentColor">
                      <path strokeLinecap="round" strokeLinejoin="round" d="M12 4.5v15m7.5-7.5h-15" />
                    </svg>
                  </button>
                  </div>

                {landingPages.map((url, index) => (
                  <div key={index} className="dynamic-url-input">
                    <input
                      type="url"
                      value={url}
                      onChange={(e) => handleLandingPageChange(index, e.target.value)}
                      placeholder={`https://yourwebsite.com/page-${index + 1}`}
                      required
                    />
                    {landingPages.length > 1 && (
                      <button type="button" className="btn-subtle remove" onClick={() => removeLandingPageInput(index)}>
                        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" style={{width: '16px', height: '16px'}}>
                          <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 12h-15" />
                        </svg>
                      </button>
                    )}
                  </div>
                ))}
              </div>

              <div className="input-group">
                <label>Google Ads Client ID *</label>
                <input
                  type="text"
                  name="google_ads_client_id"
                  value={formData.google_ads_client_id}
                  onChange={handleChange}
                  placeholder="123-456-7890"
                  required
                />
              </div>

              <div className="input-group">
                <label>Service Location *</label>
                <select name="service_locations" value={formData.service_locations} onChange={handleChange}>
                  {LOCATION_OPTIONS.map(loc => <option key={loc} value={loc}>{loc}</option>)}
                </select>
              </div>
            </div>

            <div className="input-group" style={{marginBottom: '2.5rem'}}>
              <label>Competitor URL (Optional)</label>
              <input
                type="text"
                name="competitors"
                value={formData.competitors}
                onChange={handleChange}
                placeholder="https://competitor.com"
              />
            </div>

            <h2>Historical Keywords</h2>
            <div className="checkbox-container" >
              <input
                type="checkbox"
                id="useHistorical"
                checked={useHistoricalData}
                onChange={(e) => setUseHistoricalData(e.target.checked)}
              />
              <label htmlFor="useHistorical">Use Historical Keywords</label>
            </div>

            {useHistoricalData && (
              <div className="fade-in">
                <div className="keyword-source-container">
                  <div className="keyword-source-option">
                    <input
                      type="radio"
                      id="generate"
                      name="keywordSource"
                      value="generate"
                      checked={keywordSource === 'generate'}
                      onChange={() => setKeywordSource('generate')}
                    />
                    <label htmlFor="generate">Generate Historical Keywords</label>
                  </div>
                  <div className="keyword-source-option">
                    <input
                      type="radio"
                      id="upload"
                      name="keywordSource"
                      value="upload"
                      checked={keywordSource === 'upload'}
                      onChange={() => setKeywordSource('upload')}
                    />
                    <label htmlFor="upload">Upload Historical Keywords (CSV)</label>
                  </div>
                </div>

                {keywordSource === 'generate' && (
                  <div className="form-grid">
                    <div className="input-group">
                      <label>Minimum Search Volume *</label>
                      <input type="number" name="search_volume" value={formData.search_volume} onChange={handleChange} />
                    </div>
                    <div className="input-group">
                      <label>Minimum CVR *</label>
                      <input type="number" step="0.01" name="cvr" value={formData.cvr} onChange={handleChange} />
                    </div>
                    <div className="input-group">
                      <label>Minimum Cost *</label>
                      <input type="number" step="0.01" name="cost" value={formData.cost} onChange={handleChange} />
                    </div>
                    <div className="input-group">
                      <label>High Bid *</label>
                      <input type="number" step="0.01" name="high_bid" value={formData.high_bid} onChange={handleChange} />
                    </div>
                    <div className="input-group">
                      <label>Top N Seed Keywords (max 20) *</label>
                      <input type="number" name="n" min="1" max="20" value={formData.n} onChange={handleChange} />
                    </div>
                    <div className="input-group">
                      <label>Start Date (Optional)</label>
                      <input type="date" name="start_date" value={formData.start_date} onChange={handleChange} />
                    </div>
                    <div className="input-group">
                      <label>End Date (Optional)</label>
                      <input type="date" name="end_date" value={formData.end_date} onChange={handleChange} />
                    </div>
                  </div>
                )}

                {keywordSource === 'upload' && (
                  <div className="input-group" style={{marginTop: '1rem'}}>
                    <label>Upload Historical Keywords (CSV)</label>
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

        {!isAugmenting && processCompleted && keywords.length > 0 && (
          <div className="results-section">
            <h2>Generated Keywords</h2>
            <p>Top 10 keywords from your analysis</p>
            <div className="table-container">
              <table className="keywords-table">
                <thead>
                  <tr>
                    <th>Keyword</th>
                    <th>Search Volume</th>
                    <th>Competition</th>
                    <th>CTR Score</th>
                    <th>CTR Confidence</th>
                    <th>CVR Score</th>
                    <th>CVR Confidence</th>
                    <th>LP Relevancy</th>
                    <th>TOPSIS Score</th>
                    <th>Rank</th>
                    <th>Reasoning</th>
                  </tr>
                </thead>
                <tbody>
                  {keywords.map((row, rowIndex) => (
                    <tr key={rowIndex}>
                      <td className="bold">{row.Keyword || ""}</td>
                      <td>{row.search_volume || ""}</td>
                      <td>{row.competition_index ? ["Unknown", "Low", "Medium", "High"][row.competition_index] || row.competition_index : ""}</td>
                      <td>{row.ctr_score || ""}</td>
                      <td>{row.ctr_confidence || ""}</td>
                      <td>{row.cvr_score || ""}</td>
                      <td>{row.cvr_confidence || ""}</td>
                      <td>{row.landing_page_relevancy || ""}</td>
                      <td>{row.topsis_score ? Number(row.topsis_score).toFixed(3) : ""}</td>
                      <td>{row.topsis_rank || ""}</td>
                      <td title={row.reasoning_cvr || row.reasoning_ctr || ""}>
                        {(row.reasoning_cvr || row.reasoning_ctr || "").slice(0, 50)}
                        {(row.reasoning_cvr || row.reasoning_ctr || "").length > 50 ? "…" : ""}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Download summary */}
            <div className="download-info">
              <p>
                📥 {receivedFiles.length > 1
                  ? `${receivedFiles.length} CSV files downloaded (one per landing page)`
                  : "CSV file has been downloaded to your device"}
              </p>

              {receivedFiles.length > 0 && (
                <ul className="file-list">
                  {receivedFiles
                  .sort((a, b) => a.filename.localeCompare(b.filename))
                  .map((f, i) => (
                    <li key={f.filename}>
                      <span className="mono">{f.filename}</span>
                      {f.rows !== undefined ? ` — ${f.rows} rows` : ""}
                      {f.landing_url ? ` — ${f.landing_url}` : ""}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        )}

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
