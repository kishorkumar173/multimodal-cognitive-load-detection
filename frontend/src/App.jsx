import { useEffect, useState } from "react";
import {
  Brain,
  Camera,
  Activity,
  Keyboard,
  Mouse,
  Zap,
  Play,
  Square,
  Eye,
  Clock3,
  Gauge,
  ShieldCheck,
  TrendingUp,
  BarChart3,
  History,
} from "lucide-react";

import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";

import "./App.css";

const API = "http://127.0.0.1:8000";

function App() {
  const [monitoring, setMonitoring] = useState(false);

  const [prediction, setPrediction] = useState("WAITING");
  const [confidence, setConfidence] = useState(0);
  const [latency, setLatency] = useState(0);
  const [windowNumber, setWindowNumber] = useState(0);
  const [elapsed, setElapsed] = useState(0);

  const [probabilities, setProbabilities] = useState({
    low: 0,
    medium: 0,
    high: 0,
  });

  const [chartData, setChartData] = useState([]);
  const [sessionHistory, setSessionHistory] = useState([]);

  const [summary, setSummary] = useState({
    total_windows: 0,
    low: 0,
    medium: 0,
    high: 0,
    low_percent: 0,
    medium_percent: 0,
    high_percent: 0,
    mean_confidence: 0,
    median_latency: 0,
    p95_latency: 0,
    transitions: 0,
  });

  const [frameTick, setFrameTick] = useState(Date.now());
  const [hasCameraFrame, setHasCameraFrame] = useState(false);

  // ------------------------------------------------------------
  // API HELPERS
  // ------------------------------------------------------------

  const fetchLatest = async () => {
    try {
      const response = await fetch(`${API}/api/latest`, {
        cache: "no-store",
      });

      if (!response.ok) return;

      const data = await response.json();

      if (!data.available) return;

      setPrediction(String(data.prediction || "WAITING").toUpperCase());
      setConfidence(Number(data.confidence || 0));
      setLatency(Number(data.latency || 0));
      setWindowNumber(Number(data.window_number || 0));
      setElapsed(Number(data.elapsed_seconds || 0));

      setProbabilities({
        low: Number(data.prob_low || 0),
        medium: Number(data.prob_medium || 0),
        high: Number(data.prob_high || 0),
      });
    } catch (error) {
      console.error("Latest prediction error:", error);
    }
  };

  const fetchHistory = async () => {
    try {
      const response = await fetch(`${API}/api/history`, {
        cache: "no-store",
      });

      if (!response.ok) return;

      const result = await response.json();

      const formatted = (result.data || []).map((item) => ({
        time: `${Number(item.time || 0).toFixed(0)}s`,
        low: Number(item.low || 0),
        medium: Number(item.medium || 0),
        high: Number(item.high || 0),
      }));

      setChartData(formatted);
    } catch (error) {
      console.error("History error:", error);
    }
  };

  const fetchSummary = async () => {
    try {
      const response = await fetch(`${API}/api/summary`, {
        cache: "no-store",
      });

      if (!response.ok) return;

      setSummary(await response.json());
    } catch (error) {
      console.error("Summary error:", error);
    }
  };

  const fetchSessionHistory = async () => {
    try {
      const response = await fetch(`${API}/api/sessions`, {
        cache: "no-store",
      });

      if (!response.ok) return;

      const data = await response.json();
      setSessionHistory(data.sessions || []);
    } catch (error) {
      console.error("Session history error:", error);
    }
  };

  // ------------------------------------------------------------
  // DATA POLLING
  // ------------------------------------------------------------

  useEffect(() => {
    fetchLatest();
    fetchHistory();
    fetchSummary();
    fetchSessionHistory();

    const interval = setInterval(() => {
      fetchLatest();
      fetchHistory();
      fetchSummary();
      fetchSessionHistory();
    }, 1000);

    return () => clearInterval(interval);
  }, []);

  // ------------------------------------------------------------
  // CAMERA FRAME REFRESH
  // ------------------------------------------------------------

  useEffect(() => {
    if (!monitoring) return;

    const timer = setInterval(() => {
      setFrameTick(Date.now());
    }, 300);

    return () => clearInterval(timer);
  }, [monitoring]);

  // ------------------------------------------------------------
  // START
  // ------------------------------------------------------------

  const startMonitoring = async () => {
    try {
      const response = await fetch(`${API}/api/start`, {
        method: "POST",
      });

      if (!response.ok) {
        throw new Error(`Start request failed: ${response.status}`);
      }

      await response.json();

      setMonitoring(true);
      setHasCameraFrame(false);
      setFrameTick(Date.now());

      // Clear only the live chart view for the new session.
      setChartData([]);
    } catch (error) {
      console.error("Start error:", error);

      alert(
        "Could not start monitoring.\n\n" +
        "Check that FastAPI is running and the realtime engine is available."
      );
    }
  };

  // ------------------------------------------------------------
  // STOP
  // ------------------------------------------------------------

  const stopMonitoring = async () => {
    try {
      const response = await fetch(`${API}/api/stop`, {
        method: "POST",
      });

      if (!response.ok) {
        throw new Error(`Stop request failed: ${response.status}`);
      }

      await response.json();

      setMonitoring(false);
      setHasCameraFrame(false);

      // Keep the results on screen after stopping.
      await fetchLatest();
      await fetchHistory();
      await fetchSummary();
      await fetchSessionHistory();
    } catch (error) {
      console.error("Stop error:", error);

      setMonitoring(false);
      setHasCameraFrame(false);
    }
  };

  // ------------------------------------------------------------
  // CAMERA URL
  // ------------------------------------------------------------

  const cameraUrl = `${API}/api/frame?t=${frameTick}`;

  // ------------------------------------------------------------
  // HELPERS
  // ------------------------------------------------------------

  const getStateClass = () => {
    if (prediction === "LOW") return "state-low";
    if (prediction === "MEDIUM") return "state-medium";
    if (prediction === "HIGH") return "state-high";
    return "state-waiting";
  };

  const formatTime = (seconds) => {
    const safe = Math.max(0, Number(seconds) || 0);

    const mins = Math.floor(safe / 60)
      .toString()
      .padStart(2, "0");

    const secs = Math.floor(safe % 60)
      .toString()
      .padStart(2, "0");

    return `${mins}:${secs}`;
  };

  const dominantState =
    summary.high >= summary.medium && summary.high >= summary.low
      ? "HIGH"
      : summary.medium >= summary.low
        ? "MEDIUM"
        : "LOW";

  return (
    <div className="app">
      {/* SIDEBAR */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <Brain size={25} />
          </div>

          <div>
            <h2>CognitiveAI</h2>
            <span>Multimodal Intelligence</span>
          </div>
        </div>

        <nav>
          <div className="nav-item active">
            <Activity size={18} />
            Dashboard
          </div>

          <div className="nav-item">
            <Eye size={18} />
            Live Monitoring
          </div>

          <div className="nav-item">
            <Gauge size={18} />
            Analytics
          </div>

          <div className="nav-item">
            <Clock3 size={18} />
            Sessions
          </div>
        </nav>

        <div className="sidebar-bottom">
          <div className="privacy-box">
            <ShieldCheck size={18} />

            <div>
              <strong>Privacy Mode</strong>
              <span>Local processing enabled</span>
            </div>
          </div>
        </div>
      </aside>

      {/* MAIN */}
      <main className="main">
        {/* HEADER */}
        <header className="header">
          <div>
            <p className="eyebrow">
              REAL-TIME COGNITIVE MONITORING
            </p>

            <h1>Cognitive Load Dashboard</h1>

            <p className="subtitle">
              Multimodal behavioural + visual intelligence
            </p>
          </div>

          <div className="header-actions">
            <div className="status">
              <span
                className={
                  monitoring
                    ? "status-dot live"
                    : "status-dot"
                }
              />

              {monitoring
                ? "System Active"
                : "System Ready"}
            </div>

            {!monitoring ? (
              <button
                className="start-button"
                onClick={startMonitoring}
              >
                <Play size={17} />
                Start Monitoring
              </button>
            ) : (
              <button
                className="stop-button"
                onClick={stopMonitoring}
              >
                <Square size={16} />
                Stop Session
              </button>
            )}
          </div>
        </header>

        {/* TOP GRID */}
        <section className="top-grid">
          {/* CAMERA */}
          <div className="card camera-card">
            <div className="card-header">
              <div>
                <span className="section-label">
                  VISUAL SIGNAL
                </span>
                <h3>Live Camera</h3>
              </div>

              <div className="live-badge">
                <span />
                {monitoring ? "LIVE" : "READY"}
              </div>
            </div>

            <div className="camera-placeholder">
              {monitoring ? (
                <img
                  className="camera-feed"
                  src={cameraUrl}
                  alt="Live cognitive monitoring camera"
                  onLoad={() => setHasCameraFrame(true)}
                  onError={() => setHasCameraFrame(false)}
                />
              ) : (
                <div className="camera-idle">
                  <Camera size={46} />
                  <p>Camera Feed</p>
                  <span>Press Start Monitoring</span>
                </div>
              )}

              {monitoring && !hasCameraFrame && (
                <div className="camera-loading">
                  <Camera size={32} />
                  <span>Connecting to camera...</span>
                </div>
              )}

              {monitoring && hasCameraFrame && (
                <div className="camera-overlay">
                  <span className="camera-live-dot" />
                  LIVE
                </div>
              )}
            </div>

            <div className="camera-stats">
              <div>
                <span>Face</span>
                <strong className="green">
                  {monitoring ? "Processing" : "Ready"}
                </strong>
              </div>

              <div>
                <span>Window</span>
                <strong>{windowNumber}</strong>
              </div>

              <div>
                <span>Head Motion</span>
                <strong>{monitoring ? "Active" : "Ready"}</strong>
              </div>
            </div>
          </div>

          {/* CURRENT STATE */}
          <div className="card state-card">
            <span className="section-label">
              CURRENT COGNITIVE STATE
            </span>

            <div className={`state-circle ${getStateClass()}`}>
              <Brain size={34} />
              <strong>{prediction}</strong>
              <span>Cognitive Load</span>
            </div>

            <div className="confidence">
              <div className="confidence-row">
                <span>Model Confidence</span>
                <strong>{confidence.toFixed(1)}%</strong>
              </div>

              <div className="progress">
                <div
                  style={{
                    width: `${Math.min(
                      100,
                      Math.max(0, confidence)
                    )}%`,
                  }}
                />
              </div>
            </div>

            <div className="state-meta">
              <div>
                <span>Inference</span>
                <strong>
                  {latency > 0
                    ? `${latency.toFixed(1)} ms`
                    : "--"}
                </strong>
              </div>

              <div>
                <span>Window</span>
                <strong>10 sec</strong>
              </div>
            </div>
          </div>
        </section>

        {/* MULTIMODAL SIGNAL CARDS */}
        <section className="signal-grid">
          <div className="signal-card">
            <div className="signal-icon visual">
              <Eye size={21} />
            </div>

            <div>
              <span>Visual Signal</span>
              <strong>{monitoring ? "Active" : "Ready"}</strong>
              <small>Face + eye + head features</small>
            </div>
          </div>

          <div className="signal-card">
            <div className="signal-icon keyboard">
              <Keyboard size={21} />
            </div>

            <div>
              <span>Keyboard Activity</span>
              <strong>{monitoring ? "Active" : "Ready"}</strong>
              <small>Typing + key intervals</small>
            </div>
          </div>

          <div className="signal-card">
            <div className="signal-icon mouse">
              <Mouse size={21} />
            </div>

            <div>
              <span>Mouse Activity</span>
              <strong>{monitoring ? "Active" : "Ready"}</strong>
              <small>Movement + clicks</small>
            </div>
          </div>

          <div className="signal-card">
            <div className="signal-icon latency">
              <Zap size={21} />
            </div>

            <div>
              <span>Inference Latency</span>
              <strong>
                {latency > 0
                  ? `${latency.toFixed(1)} ms`
                  : "--"}
              </strong>
              <small>CNN-GRU inference</small>
            </div>
          </div>
        </section>

        {/* LIVE PROBABILITIES */}
        <section className="card probability-card">
          <div className="card-header">
            <div>
              <span className="section-label">
                MODEL OUTPUT
              </span>
              <h3>Live Cognitive Load Probabilities</h3>
            </div>

            <span className="model-chip">
              CNN-GRU · Multimodal
            </span>
          </div>

          <div className="probability-grid">
            <div className="prob-item">
              <div className="prob-heading">
                <span className="prob-name low-text">LOW</span>
                <strong>{probabilities.low.toFixed(1)}%</strong>
              </div>
              <div className="prob-bar">
                <div
                  className="prob-fill low-fill"
                  style={{
                    width: `${Math.min(
                      100,
                      probabilities.low
                    )}%`,
                  }}
                />
              </div>
            </div>

            <div className="prob-item">
              <div className="prob-heading">
                <span className="prob-name medium-text">
                  MEDIUM
                </span>
                <strong>{probabilities.medium.toFixed(1)}%</strong>
              </div>
              <div className="prob-bar">
                <div
                  className="prob-fill medium-fill"
                  style={{
                    width: `${Math.min(
                      100,
                      probabilities.medium
                    )}%`,
                  }}
                />
              </div>
            </div>

            <div className="prob-item">
              <div className="prob-heading">
                <span className="prob-name high-text">HIGH</span>
                <strong>{probabilities.high.toFixed(1)}%</strong>
              </div>
              <div className="prob-bar">
                <div
                  className="prob-fill high-fill"
                  style={{
                    width: `${Math.min(
                      100,
                      probabilities.high
                    )}%`,
                  }}
                />
              </div>
            </div>
          </div>
        </section>

        {/* TEMPORAL ANALYSIS */}
        <section className="card chart-card">
          <div className="card-header">
            <div>
              <span className="section-label">
                TEMPORAL ANALYSIS
              </span>
              <h3>Cognitive Load Probability</h3>
            </div>

            <div className="chart-legend">
              <span>
                <i className="dot low" />
                Low
              </span>

              <span>
                <i className="dot medium" />
                Medium
              </span>

              <span>
                <i className="dot high" />
                High
              </span>
            </div>
          </div>

          <div className="chart">
            {chartData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData}>
                  <CartesianGrid
                    strokeDasharray="3 3"
                    stroke="#263044"
                  />

                  <XAxis
                    dataKey="time"
                    stroke="#7d8799"
                  />

                  <YAxis
                    domain={[0, 1]}
                    stroke="#7d8799"
                    tickFormatter={(value) =>
                      `${Math.round(value * 100)}%`
                    }
                  />

                  <Tooltip
                    formatter={(value) =>
                      `${(Number(value) * 100).toFixed(1)}%`
                    }
                    contentStyle={{
                      background: "#151b28",
                      border: "1px solid #2b3548",
                      borderRadius: "10px",
                    }}
                  />

                  <Line
                    type="monotone"
                    dataKey="low"
                    stroke="#43d17a"
                    strokeWidth={3}
                    dot={false}
                  />

                  <Line
                    type="monotone"
                    dataKey="medium"
                    stroke="#eabf52"
                    strokeWidth={3}
                    dot={false}
                  />

                  <Line
                    type="monotone"
                    dataKey="high"
                    stroke="#ef6262"
                    strokeWidth={3}
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <div className="empty-chart">
                <TrendingUp size={26} />
                <span>
                  Start monitoring to build the probability timeline.
                </span>
              </div>
            )}
          </div>
        </section>

        {/* SESSION ANALYTICS */}
        <section className="card analytics-card">
          <div className="card-header">
            <div>
              <span className="section-label">
                SESSION ANALYTICS
              </span>
              <h3>Current Session Overview</h3>
            </div>

            <BarChart3 size={20} className="muted-icon" />
          </div>

          <div className="analytics-grid">
            <div className="metric-box">
              <span>Session Duration</span>
              <strong>{formatTime(elapsed)}</strong>
              <small>Current monitoring session</small>
            </div>

            <div className="metric-box">
              <span>Windows Processed</span>
              <strong>{summary.total_windows}</strong>
              <small>10-second analysis windows</small>
            </div>

            <div className="metric-box">
              <span>LOW</span>
              <strong>{summary.low_percent.toFixed(1)}%</strong>
              <small>{summary.low} windows</small>
            </div>

            <div className="metric-box">
              <span>MEDIUM</span>
              <strong>{summary.medium_percent.toFixed(1)}%</strong>
              <small>{summary.medium} windows</small>
            </div>

            <div className="metric-box">
              <span>HIGH</span>
              <strong>{summary.high_percent.toFixed(1)}%</strong>
              <small>{summary.high} windows</small>
            </div>

            <div className="metric-box">
              <span>Mean Confidence</span>
              <strong>
                {summary.mean_confidence.toFixed(1)}%
              </strong>
              <small>Across predictions</small>
            </div>

            <div className="metric-box">
              <span>Median Latency</span>
              <strong>
                {summary.median_latency.toFixed(1)} ms
              </strong>
              <small>Inference time</small>
            </div>

            <div className="metric-box">
              <span>P95 Latency</span>
              <strong>
                {summary.p95_latency.toFixed(1)} ms
              </strong>
              <small>Real-time performance</small>
            </div>

            <div className="metric-box">
              <span>State Transitions</span>
              <strong>{summary.transitions}</strong>
              <small>Detected changes</small>
            </div>

            <div className={`metric-box dominant ${dominantState.toLowerCase()}`}>
              <span>Dominant State</span>
              <strong>{summary.total_windows ? dominantState : "--"}</strong>
              <small>Based on window distribution</small>
            </div>
          </div>
        </section>

        {/* SESSION HISTORY */}
        <section className="card session-history-card">
          <div className="card-header">
            <div>
              <span className="section-label">
                SESSION HISTORY
              </span>
              <h3>Previous Monitoring Sessions</h3>
            </div>

            <History size={20} className="muted-icon" />
          </div>

          {sessionHistory.length > 0 ? (
            <div className="history-table-wrap">
              <table className="history-table">
                <thead>
                  <tr>
                    <th>Session</th>
                    <th>Duration</th>
                    <th>Windows</th>
                    <th>LOW</th>
                    <th>MEDIUM</th>
                    <th>HIGH</th>
                    <th>Dominant</th>
                  </tr>
                </thead>

                <tbody>
                  {sessionHistory.map((session) => (
                    <tr key={session.session_id}>
                      <td>
                        <strong>{session.session_id}</strong>
                        <small>{session.created_at}</small>
                      </td>

                      <td>
                        {formatTime(session.duration_seconds)}
                      </td>

                      <td>{session.total_windows}</td>

                      <td className="low-text">
                        {session.low_percent.toFixed(1)}%
                      </td>

                      <td className="medium-text">
                        {session.medium_percent.toFixed(1)}%
                      </td>

                      <td className="high-text">
                        {session.high_percent.toFixed(1)}%
                      </td>

                      <td>
                        <span
                          className={`state-pill ${session.dominant_state.toLowerCase()}`}
                        >
                          {session.dominant_state}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="empty-history">
              <History size={28} />
              <div>
                <strong>No archived sessions yet</strong>
                <span>
                  Completed monitoring sessions will appear here automatically.
                </span>
              </div>
            </div>
          )}
        </section>

        {/* SYSTEM STATUS */}
        <section className="bottom-grid">
          <div className="card session-card">
            <div className="card-header">
              <div>
                <span className="section-label">
                  CURRENT SESSION
                </span>
                <h3>System Configuration</h3>
              </div>
            </div>

            <div className="session-stats">
              <div>
                <span>Duration</span>
                <strong>{formatTime(elapsed)}</strong>
              </div>

              <div>
                <span>Windows</span>
                <strong>{windowNumber}</strong>
              </div>

              <div>
                <span>Model</span>
                <strong>CNN-GRU</strong>
              </div>

              <div>
                <span>Fusion</span>
                <strong>Multimodal</strong>
              </div>
            </div>
          </div>

          <div className="card system-card">
            <span className="section-label">
              SYSTEM STATUS
            </span>

            <div className="system-row">
              <span>● Camera</span>
              <strong>{monitoring ? "Active" : "Ready"}</strong>
            </div>

            <div className="system-row">
              <span>● MediaPipe</span>
              <strong>Loaded</strong>
            </div>

            <div className="system-row">
              <span>● CNN-GRU Model</span>
              <strong>Loaded</strong>
            </div>

            <div className="system-row">
              <span>● Behaviour Monitor</span>
              <strong>{monitoring ? "Active" : "Ready"}</strong>
            </div>
          </div>
        </section>

        <footer>
          <span>Multimodal Deep Learning Framework</span>
          <span>Behavioural + Visual Signals</span>
          <span>Local AI Processing</span>
        </footer>
      </main>
    </div>
  );
}

export default App;
