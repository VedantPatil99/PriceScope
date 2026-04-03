import React, { useState, useEffect } from 'react';
import { AreaChart, Activity, Cpu, Database, ChevronRight, BarChart3, AlertCircle } from 'lucide-react';

const API_BASE = 'http://localhost:5001/api';

const App = () => {
  const [activeTab, setActiveTab] = useState('overview');
  const [driftData, setDriftData] = useState([]);
  const [shapData, setShapData] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    const fetchData = async () => {
      setLoading(true);
      try {
        const [driftRes, shapRes] = await Promise.all([
          fetch(`${API_BASE}/data/drift_events`),
          fetch(`${API_BASE}/data/shap_values`)
        ]);

        if (!driftRes.ok || !shapRes.ok) throw new Error('Failed to fetch data');

        const driftJson = await driftRes.json();
        const shapJson = await shapRes.json();

        setDriftData(driftJson);
        setShapData(shapJson);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    };

    fetchData();
  }, []);

  const renderContent = () => {
    if (loading) {
      return (
        <div className="loader-container">
          <div className="spinner"></div>
          <p>Loading models & data...</p>
        </div>
      );
    }

    if (error) {
      return (
        <div className="error-state">
          <AlertCircle size={32} style={{ marginBottom: 16 }} />
          <h3>Connection Error</h3>
          <p>{error}</p>
          <p style={{ marginTop: 8, fontSize: 13, color: 'rgba(255,135,135,0.8)' }}>
            Make sure the Flask backend is running on port 5001.
          </p>
        </div>
      );
    }

    switch (activeTab) {
      case 'overview':
        return (
          <>
            <div className="kpi-grid">
              <div className="glass-panel kpi-card">
                <span className="kpi-title">Total Products Processed</span>
                <span className="kpi-value">{shapData.length || 0}</span>
              </div>
              <div className="glass-panel kpi-card">
                <span className="kpi-title">Drift Events Detected</span>
                <span className="kpi-value">{driftData.length || 0}</span>
              </div>
              <div className="glass-panel kpi-card">
                <span className="kpi-title">Model Confidence (R²)</span>
                <span className="kpi-value" style={{ color: 'var(--primary)' }}>0.89</span>
              </div>
            </div>

            <div className="dashboard-grid">
              <div className="glass-panel">
                <h3 style={{ marginBottom: 16, fontSize: 16 }}>Price Drift Distribution</h3>
                <div className="plot-container">
                  <img src={`${API_BASE}/plots/drift_distribution`} alt="Drift Distribution" />
                </div>
              </div>
              <div className="glass-panel">
                <h3 style={{ marginBottom: 16, fontSize: 16 }}>Global Feature Importance</h3>
                <div className="plot-container">
                  <img src={`${API_BASE}/plots/feature_importance`} alt="Feature Importance" />
                </div>
              </div>
            </div>
          </>
        );

      case 'drift':
        return (
          <div className="glass-panel">
            <h3 style={{ marginBottom: 16, fontSize: 16 }}>Detected Price Drift Events</h3>
            <p style={{ color: 'var(--text-muted)', marginBottom: 24, fontSize: 14 }}>
              Structural breakpoints detected in the pricing time-series using the PELT algorithm.
            </p>
            <div className="table-wrapper">
              <table>
                <thead>
                  <tr>
                    <th>Product ID</th>
                    <th>Title</th>
                    <th>Category</th>
                    <th>Price Before (Rs)</th>
                    <th>Price After (Rs)</th>
                    <th>Change (%)</th>
                    <th>Direction</th>
                  </tr>
                </thead>
                <tbody>
                  {driftData.slice(0, 15).map((row, i) => (
                    <tr key={i}>
                      <td>{row.product_id}</td>
                      <td style={{ maxWidth: 300, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                        {row.title}
                      </td>
                      <td>{row.category}</td>
                      <td>{row.price_before}</td>
                      <td>{row.price_after}</td>
                      <td>
                        <span className={`badge ${row.pct_change > 0 ? 'positive' : 'negative'}`}>
                          {row.pct_change > 0 ? '+' : ''}{row.pct_change}%
                        </span>
                      </td>
                      <td>{row.direction}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {driftData.length === 0 && <p style={{ padding: 16 }}>No drift events detected.</p>}
            </div>
          </div>
        );

      case 'shap':
        return (
          <>
            <div className="dashboard-grid">
              <div className="glass-panel">
                <h3 style={{ marginBottom: 16, fontSize: 16 }}>Mean SHAP by Pricing Signal</h3>
                <div className="plot-container">
                  <img src={`${API_BASE}/plots/shap_by_signal`} alt="SHAP by Signal" />
                </div>
              </div>
              <div className="glass-panel">
                <h3 style={{ marginBottom: 16, fontSize: 16 }}>SHAP Summary Impact</h3>
                <div className="plot-container">
                  <img src={`${API_BASE}/plots/shap_summary`} alt="SHAP Summary" />
                </div>
              </div>
            </div>

            <div className="glass-panel">
              <h3 style={{ marginBottom: 16, fontSize: 16 }}>Product-Level Pricing Explanations</h3>
              <p style={{ color: 'var(--text-muted)', marginBottom: 24, fontSize: 14 }}>
                Real-time explanations for price deviations from the category average.
              </p>
              <div className="table-wrapper">
                <table>
                  <thead>
                    <tr>
                      <th>Product</th>
                      <th>Price Deviation</th>
                      <th>Pricing Signal</th>
                      <th>Top Driving Factors (SHAP)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {shapData.slice(0, 10).map((row, i) => {
                      const dev = row.price_vs_cat_avg * 100;
                      return (
                        <tr key={i}>
                          <td style={{ maxWidth: 250, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                            {row.title}
                          </td>
                          <td>
                            <span className={`badge ${dev > 0 ? 'positive' : 'negative'}`}>
                              {dev > 0 ? '+' : ''}{dev.toFixed(1)}%
                            </span>
                          </td>
                          <td>
                            <span className="badge neutral" style={{ background: 'rgba(255,255,255,0.1)' }}>
                              {row.pricing_signal}
                            </span>
                          </td>
                          <td style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                            {row.top_3_drivers.split(' | ').map((driver, idx) => (
                              <div key={idx} style={{ marginBottom: 4 }}>• {driver}</div>
                            ))}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        );

      default:
        return null;
    }
  };

  return (
    <div className="app-container">
      {/* Sidebar navigation */}
      <nav className="sidebar">
        <div className="brand">
          <Activity size={24} color="#4C6EF5" />
          <span style={{ fontSize: 16 }}>E-Commerce Price Deviation</span>
        </div>
        <div style={{ padding: '0 24px 24px', marginTop: '-24px' }}>
          <p style={{ fontSize: 13, color: 'var(--text-muted)' }}>Foundations of DS Project</p>
          <p style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 4 }}>23BCE0760 & 23BCE0816</p>
        </div>

        <div className="nav-links">
          <a
            className={`nav-item ${activeTab === 'overview' ? 'active' : ''}`}
            onClick={(e) => { e.preventDefault(); setActiveTab('overview'); }}
          >
            <BarChart3 size={18} /> Overview
          </a>
          <a
            className={`nav-item ${activeTab === 'drift' ? 'active' : ''}`}
            onClick={(e) => { e.preventDefault(); setActiveTab('drift'); }}
          >
            <AreaChart size={18} /> Drift Analysis
          </a>
          <a
            className={`nav-item ${activeTab === 'shap' ? 'active' : ''}`}
            onClick={(e) => { e.preventDefault(); setActiveTab('shap'); }}
          >
            <Cpu size={18} /> Model Explanations
          </a>
        </div>
      </nav>

      <main className="main-content">
        <div className="header">
          <h1>Analytics Dashboard</h1>
          <p>Real-time pricing data and explainable ML insights.</p>
        </div>

        {renderContent()}
      </main>
    </div>
  );
};

export default App;
