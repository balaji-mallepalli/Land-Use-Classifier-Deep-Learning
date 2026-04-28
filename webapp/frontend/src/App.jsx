import React, { useState, useCallback } from 'react';
import { Upload, XCircle, Loader2 } from 'lucide-react';
import './App.css';

const API_URL = 'http://localhost:5000';

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [dragActive, setDragActive] = useState(false);

  // Handle drag events
  const handleDrag = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  }, []);

  // Handle drop
  const handleDrop = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);

    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  }, []);

  // Handle file selection
  const handleFile = (file) => {
    if (!file.type.startsWith('image/')) {
      setError('Please select a valid image file (PNG, JPG).');
      return;
    }

    setSelectedFile(file);
    setError(null);
    setResult(null);

    // Create robust local preview URL
    const objectUrl = URL.createObjectURL(file);
    setPreview(objectUrl);
  };

  const handleFileInput = (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0]);
    }
  };

  // Submit for classification
  const handleSubmit = async () => {
    if (!selectedFile) return;

    setLoading(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append('image', selectedFile);

    try {
      const response = await fetch(`${API_URL}/api/predict`, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (data.success) {
        setResult(data);
      } else {
        setError(data.error || 'The system was unable to classify this image.');
      }
    } catch (err) {
      setError('Connection refused. Please ensure the backend service is running locally on port 5000.');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  // Reset state
  const handleReset = () => {
    setSelectedFile(null);
    if (preview) {
      URL.revokeObjectURL(preview);
    }
    setPreview(null);
    setResult(null);
    setError(null);
  };

  return (
    <div className="app">
      {/* Header */}
      <header className="header">
        <div className="header-content">
          <h1>Land Use Classifier</h1>
          <p className="header-subtitle">
            Upload aerial imagery to determine terrain taxonomy with expert-level precision.
          </p>
        </div>
      </header>

      {/* Main Content */}
      <main className="container">
        {/* Upload Section */}
        <section className="clean-card upload-section">
          <h2 className="card-title">
            <Upload size={24} color="var(--accent)" />
            Image Pipeline
          </h2>

          {!preview ? (
            <div
              className={`dropzone ${dragActive ? 'active' : ''}`}
              onDragEnter={handleDrag}
              onDragLeave={handleDrag}
              onDragOver={handleDrag}
              onDrop={handleDrop}
            >
              <Upload className="dropzone-icon" />
              <p className="dropzone-text">Click to upload or drag and drop</p>
              <p className="dropzone-subtext">SVG, PNG, JPG or GIF (max. 5MB)</p>
              <label>
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleFileInput}
                  className="file-input"
                />
                <span className="button button-secondary">Select File</span>
              </label>
            </div>
          ) : (
            <div className="preview-section">
              <div className="preview-image-container">
                <img src={preview} alt="Selected area" className="preview-image" />
              </div>
              <div className="preview-actions">
                <button onClick={handleSubmit} disabled={loading} className="button button-primary button-full">
                  {loading ? (
                    <>
                      <Loader2 className="button-icon spinning" />
                      Processing...
                    </>
                  ) : (
                    'Analyze Image'
                  )}
                </button>
                <button onClick={handleReset} className="button button-secondary button-full">
                  Clear
                </button>
              </div>
            </div>
          )}

          {error && (
            <div className="alert alert-error">
              <XCircle className="alert-icon" />
              <span>{error}</span>
            </div>
          )}
        </section>

        {/* Results Section */}
        <section className="clean-card results-section">
          <h2 className="card-title">
            <Upload size={24} color="var(--accent)" style={{ opacity: 0 }} /> {/* Spacer */}
            Analysis Results
          </h2>

          {!result && !loading && (
            <div className="empty-state">
              <p>Awaiting image input. Upload a file to view the analysis report.</p>
            </div>
          )}

          {loading && (
            <div className="loading-state">
              <Loader2 className="loading-icon spinning" />
              <p>Extracting terrain features...</p>
            </div>
          )}

          {result && (
            <div className="results">
              {/* Main Prediction */}
              <div className="main-prediction">
                <div className="prediction-label">Predicted Match</div>
                <div className="prediction-value-row">
                  <span className="prediction-value">{result.prediction}</span>
                  {result.confidence && (
                    <span className="confidence-badge">
                      {(result.confidence).toFixed(1)}% confidence
                    </span>
                  )}
                </div>
              </div>

              {/* Top Predictions */}
              {result.top_predictions && result.top_predictions.length > 1 && (
                <div className="top-predictions">
                  <h3 className="section-title">Confidence Breakdown</h3>
                  <div className="predictions-list">
                    {result.top_predictions.map((pred, idx) => (
                      <div key={idx} className="prediction-item">
                        <div className="prediction-info">
                          <span className="prediction-name">{pred.class}</span>
                          <span className="prediction-confidence-value">
                            {pred.confidence ? pred.confidence.toFixed(1) + '%' : ''}
                          </span>
                        </div>
                        {pred.confidence && (
                          <div className="prediction-bar-container">
                            <div
                              className="prediction-bar"
                              style={{ width: `${pred.confidence}%` }}
                            />
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Preprocessed Image Output */}
              {result.preprocessed_image && (
                <div className="preprocessed-section">
                  <h3 className="section-title">Processor Output</h3>
                  <img
                    src={result.preprocessed_image}
                    alt="Filtered output"
                    className="preprocessed-image"
                  />
                  <p className="preprocessed-note">
                    Image after standard bilateral filtering and CLAHE application.
                  </p>
                </div>
              )}
            </div>
          )}
        </section>
      </main>

      <footer className="footer">
        <p>System v1.0 • Land Use Classification</p>
      </footer>
    </div>
  );
}

export default App;
