import React, { useState, useEffect, useCallback } from 'react';
import './App.css';

// API calls are relative — works both via Flask (port 5000) and Vite dev proxy (port 5173)
const API_URL = '';

// Embedded SVG icons matching lucide-react styling used in previous webapp
const UploadIcon = ({ className = 'dropzone-icon' }) => (
  <svg
    xmlns="http://www.w3.org/2000/svg"
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="1.5"
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
  >
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
    <polyline points="17 8 12 3 7 8" />
    <line x1="12" y1="3" x2="12" y2="15" />
  </svg>
);

const LoaderIcon = ({ className = 'button-icon spinning' }) => (
  <svg
    xmlns="http://www.w3.org/2000/svg"
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="2"
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
  >
    <path d="M21 12a9 9 0 1 1-6.219-8.56" />
  </svg>
);

const AlertIcon = ({ className = 'alert-icon' }) => (
  <svg
    xmlns="http://www.w3.org/2000/svg"
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="2"
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
  >
    <circle cx="12" cy="12" r="10" />
    <line x1="15" y1="9" x2="9" y2="15" />
    <line x1="9" y1="9" x2="15" y2="15" />
  </svg>
);

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [dragActive, setDragActive] = useState(false);

  // Deep Learning Model Selection
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState('');

  // Fetch models on component mount
  useEffect(() => {
    fetchModels();
  }, []);

  const fetchModels = async () => {
    try {
      const response = await fetch(`${API_URL}/api/models`);
      if (!response.ok) throw new Error('Failed to fetch models');
      const data = await response.json();
      if (data.models && data.models.length > 0) {
        setModels(data.models);
        // Default to ViT if present, otherwise first available
        const defaultMod = data.models.find((m) => m.name === 'vit_b_16') || data.models[0];
        setSelectedModel(defaultMod.name);
      }
    } catch (err) {
      console.warn('Could not connect to /api/models:', err);
    }
  };

  // Handle drag events
  const handleDrag = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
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
    const validExts = ['.jpg', '.jpeg', '.png', '.tif', '.tiff'];
    const ext = file.name.toLowerCase().substring(file.name.lastIndexOf('.'));
    if (!file.type.startsWith('image/') && !validExts.includes(ext)) {
      setError('Please select a valid aerial image file (PNG, JPG, TIF).');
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
    formData.append('file', selectedFile); // Provide both keys for compatibility
    if (selectedModel) {
      formData.append('model', selectedModel);
    }

    try {
      const response = await fetch(`${API_URL}/api/predict`, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (response.ok && !data.error) {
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

  const activeModel = models.find((m) => m.name === selectedModel);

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
            <UploadIcon className="button-icon" />
            Image Pipeline
          </h2>

          {/* Model Selector */}
          {models.length > 0 && (
            <div className="model-selection-wrapper">
              <label className="model-selection-label" htmlFor="model-select">
                Select Model Architecture
              </label>
              <select
                id="model-select"
                className="model-select"
                value={selectedModel}
                onChange={(e) => {
                  setSelectedModel(e.target.value);
                  setResult(null);
                }}
              >
                {models.map((m) => (
                  <option key={m.name} value={m.name}>
                    {m.display_name} {m.val_accuracy ? `(Val Acc: ${(m.val_accuracy * 100).toFixed(1)}%)` : ''}
                  </option>
                ))}
              </select>
              {activeModel && (
                <div className="model-features-row">
                  <span className="badge-tag">
                    {activeModel.supports_gradcam ? '✓ Grad-CAM Explainable AI' : '⚡ Vision Transformer (ViT)'}
                  </span>
                </div>
              )}
            </div>
          )}

          {!preview ? (
            <div
              className={`dropzone ${dragActive ? 'active' : ''}`}
              onDragEnter={handleDrag}
              onDragLeave={handleDrag}
              onDragOver={handleDrag}
              onDrop={handleDrop}
            >
              <UploadIcon className="dropzone-icon" />
              <p className="dropzone-text">Click to upload or drag and drop</p>
              <p className="dropzone-subtext">TIF, PNG, JPG or GIF (max. 10MB)</p>
              <label>
                <input
                  type="file"
                  accept="image/*,.tif,.tiff"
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
                      <LoaderIcon className="button-icon spinning" />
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
              <AlertIcon className="alert-icon" />
              <span>{error}</span>
            </div>
          )}
        </section>

        {/* Results Section */}
        <section className="clean-card results-section">
          <h2 className="card-title">
            Analysis Results
          </h2>

          {!result && !loading && (
            <div className="empty-state">
              <p>Awaiting image input. Upload a file to view the analysis report.</p>
            </div>
          )}

          {loading && (
            <div className="loading-state">
              <LoaderIcon className="loading-icon spinning" />
              <p>Extracting terrain features...</p>
            </div>
          )}

          {result && (
            <div className="results">
              {/* Main Prediction */}
              <div className="main-prediction">
                <div className="prediction-label">Predicted Match</div>
                <div className="prediction-value-row">
                  <span className="prediction-value">
                    {result.prediction || result.predicted_class}
                  </span>
                  {result.confidence !== undefined && (
                    <span className="confidence-badge">
                      {Number(result.confidence).toFixed(1)}% confidence
                    </span>
                  )}
                </div>
              </div>

              {/* Top Predictions / Confidence Breakdown */}
              {(result.top_predictions || result.top3) && (
                <div className="top-predictions">
                  <h3 className="section-title">Confidence Breakdown</h3>
                  <div className="predictions-list">
                    {(result.top_predictions || result.top3).map((pred, idx) => {
                      const className = pred.class || pred.class_name;
                      const conf = Number(pred.confidence);
                      return (
                        <div key={idx} className="prediction-item">
                          <div className="prediction-info">
                            <span className="prediction-name">{className}</span>
                            <span className="prediction-confidence-value">
                              {conf ? conf.toFixed(1) + '%' : ''}
                            </span>
                          </div>
                          {conf !== undefined && (
                            <div className="prediction-bar-container">
                              <div
                                className="prediction-bar"
                                style={{ width: `${conf}%` }}
                              />
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Explainable AI / Preprocessed Output */}
              {(result.gradcam || result.gradcam_image || result.preprocessed_image) && (
                <div className="preprocessed-section">
                  <h3 className="section-title">
                    {result.gradcam || result.gradcam_image ? 'Grad-CAM Explainability Map' : 'Processor Output'}
                  </h3>
                  <img
                    src={
                      result.gradcam
                        ? `data:image/png;base64,${result.gradcam}`
                        : result.gradcam_image
                        ? `data:image/png;base64,${result.gradcam_image}`
                        : result.preprocessed_image
                    }
                    alt="Visualization output"
                    className="preprocessed-image"
                  />
                  <p className="preprocessed-note">
                    {result.gradcam || result.gradcam_image
                      ? 'Grad-CAM activation highlights spatial visual patterns in the terrain influencing the classification decision.'
                      : 'Image after standard bilateral filtering and CLAHE application.'}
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
