// App.jsx — Enhanced with Conversational Chat Interface
import React, { useState, useRef, useEffect } from 'react';
import {
  BarChart, Bar, LineChart, Line, PieChart, Pie, AreaChart, Area,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
  Cell, ScatterChart, Scatter
} from 'recharts';
import './App.css';

const COLORS = ['#8884d8', '#82ca9d', '#ffc658', '#ff7300', '#00C49F', '#FFBB28', '#FF6B6B', '#4ECDC4'];

// Chart Renderer Component
const ChartRenderer = ({ config, data, onRemove }) => {
  const { chart_type, title, x_axis, y_axis, category, value, color } = config;

  if (!data || data.length === 0) {
    return (
      <div className="chart-card empty">
        <div className="chart-header">
          <h3>{title}</h3>
          {onRemove && <button className="remove-btn" onClick={onRemove}>×</button>}
        </div>
        <p>No data available for this configuration</p>
      </div>
    );
  }

  const renderChart = () => {
    switch (chart_type) {
      case 'bar':
        return (
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={data} margin={{ top: 5, right: 20, left: 10, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey={x_axis} tick={{ fontSize: 11 }} angle={-15} textAnchor="end" height={60} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip contentStyle={{ borderRadius: 8, border: 'none', boxShadow: '0 4px 12px rgba(0,0,0,0.15)' }} />
              <Legend />
              <Bar dataKey={y_axis} fill={color || COLORS[0]} radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        );

      case 'line':
        return (
          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={data} margin={{ top: 5, right: 20, left: 10, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey={x_axis} tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip contentStyle={{ borderRadius: 8, border: 'none', boxShadow: '0 4px 12px rgba(0,0,0,0.15)' }} />
              <Legend />
              <Line type="monotone" dataKey={y_axis} stroke={color || COLORS[1]} strokeWidth={2.5} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        );

      case 'area':
        return (
          <ResponsiveContainer width="100%" height={280}>
            <AreaChart data={data} margin={{ top: 5, right: 20, left: 10, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey={x_axis} tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip contentStyle={{ borderRadius: 8, border: 'none', boxShadow: '0 4px 12px rgba(0,0,0,0.15)' }} />
              <Legend />
              <Area type="monotone" dataKey={y_axis} stroke={color || COLORS[2]} fill={color || COLORS[2]} fillOpacity={0.3} strokeWidth={2} />
            </AreaChart>
          </ResponsiveContainer>
        );

      case 'pie':
        return (
          <ResponsiveContainer width="100%" height={280}>
            <PieChart>
              <Pie
                data={data}
                cx="50%"
                cy="50%"
                labelLine={false}
                label={({ name, percent }) => `${name}: ${(percent * 100).toFixed(0)}%`}
                outerRadius={90}
                fill="#8884d8"
                dataKey="value"
                nameKey="name"
              >
                {data.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                ))}
              </Pie>
              <Tooltip contentStyle={{ borderRadius: 8, border: 'none', boxShadow: '0 4px 12px rgba(0,0,0,0.15)' }} />
              <Legend />
            </PieChart>
          </ResponsiveContainer>
        );

      case 'scatter':
        return (
          <ResponsiveContainer width="100%" height={280}>
            <ScatterChart margin={{ top: 5, right: 20, left: 10, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis type="number" dataKey={x_axis} name={x_axis} tick={{ fontSize: 11 }} />
              <YAxis type="number" dataKey={y_axis} name={y_axis} tick={{ fontSize: 11 }} />
              <Tooltip cursor={{ strokeDasharray: '3 3' }} contentStyle={{ borderRadius: 8, border: 'none', boxShadow: '0 4px 12px rgba(0,0,0,0.15)' }} />
              <Legend />
              <Scatter name={`${x_axis} vs ${y_axis}`} data={data} fill={color || COLORS[3]} />
            </ScatterChart>
          </ResponsiveContainer>
        );

      default:
        return <p>Unsupported chart type: {chart_type}</p>;
    }
  };

  return (
    <div className="chart-card">
      <div className="chart-header">
        <div>
          <h3 className="chart-title">{title}</h3>
          {config.description && <p className="chart-desc">{config.description}</p>}
        </div>
        {onRemove && <button className="remove-btn" onClick={onRemove} title="Remove chart">×</button>}
      </div>
      {renderChart()}
    </div>
  );
};

// Chat Message Component
const ChatMessage = ({ message, isUser }) => (
  <div className={`chat-message ${isUser ? 'user' : 'ai'}`}>
    <div className="message-bubble">
      <p style={{ whiteSpace: 'pre-wrap' }}>{message.text}</p>
      {message.chart && (
        <div className="chat-chart-preview">
          <ChartRenderer config={message.chart} data={message.data} />
        </div>
      )}
    </div>
  </div>
);

// Main App Component
function App() {
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [datasetId, setDatasetId] = useState(null);
  const [metadata, setMetadata] = useState(null);
  const [charts, setCharts] = useState([]);
  const [chartData, setChartData] = useState({});
  const [error, setError] = useState(null);
  const [preview, setPreview] = useState(null);
  
  // Chat state
  const [chatOpen, setChatOpen] = useState(false);
  const [chatMessages, setChatMessages] = useState([]);
  const [chatInput, setChatInput] = useState('');
  const [chatLoading, setChatLoading] = useState(false);
  const chatEndRef = useRef(null);

  const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';


  useEffect(() => {
    if (chatEndRef.current) {
      chatEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [chatMessages]);

  const handleFileChange = (e) => {
    setFile(e.target.files[0]);
    setError(null);
  };

  const handleUpload = async () => {
    if (!file) {
      setError('Please select a file first');
      return;
    }

    setUploading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch(`${API_URL}/api/upload`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`Upload failed: ${response.statusText}`);
      }

      const result = await response.json();
      setDatasetId(result.dataset_id);
      setMetadata(result.metadata);
      setPreview(result.preview);
      
      // Add welcome message to chat
      setChatMessages([{
        text: `📊 I've loaded your dataset with ${result.row_count} rows and ${result.metadata.length} columns. Ask me anything! For example:\n• "Show me average age by segment"\n• "Plot gender distribution"\n• "Compare sales over time"`,
        isUser: false
      }]);
      
      await generateDashboard(result.dataset_id);
      
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const generateDashboard = async (dsId) => {
    setGenerating(true);
    try {
      const response = await fetch(`${API_URL}/api/generate-dashboard`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataset_id: dsId }),
      });

      if (!response.ok) {
        throw new Error(`Generation failed: ${response.statusText}`);
      }

      const result = await response.json();
      setCharts(result.charts);

      const dataPromises = result.charts.map(async (chart) => {
        const params = new URLSearchParams({
          chart_type: chart.chart_type,
          x_axis: chart.x_axis || '',
          y_axis: chart.y_axis || '',
          category: chart.category || '',
          value: chart.value || '',
        });

        const dataRes = await fetch(`${API_URL}/api/data/${dsId}?${params}`);
        const data = await dataRes.json();
        return { id: chart.title, data };
      });

      const allData = await Promise.all(dataPromises);
      const dataMap = {};
      allData.forEach(item => {
        dataMap[item.id] = item.data;
      });
      setChartData(dataMap);

    } catch (err) {
      setError(err.message);
    } finally {
      setGenerating(false);
    }
  };

  const handleChatSubmit = async (e) => {
    e.preventDefault();
    if (!chatInput.trim() || !datasetId || chatLoading) return;

    const userMessage = chatInput.trim();
    setChatInput('');
    setChatMessages(prev => [...prev, { text: userMessage, isUser: true }]);
    setChatLoading(true);

    try {
      const response = await fetch(`${API_URL}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: datasetId,
          message: userMessage,
          conversation_history: chatMessages.map(m => ({
            role: m.isUser ? 'user' : 'assistant',
            content: m.text
          }))
        }),
      });

      const result = await response.json();
      
      // Add AI response to chat
      setChatMessages(prev => [...prev, {
        text: result.response_text,
        isUser: false,
        chart: result.chart_config,
        data: result.data
      }]);

      // If chart was generated, also add it to the main dashboard
      if (result.chart_config && result.data) {
        const newChart = result.chart_config;
        setCharts(prev => [...prev, newChart]);
        setChartData(prev => ({ ...prev, [newChart.title]: result.data }));
      }

    } catch (err) {
      setChatMessages(prev => [...prev, {
        text: "Sorry, I encountered an error. Please make sure the backend is running.",
        isUser: false
      }]);
    } finally {
      setChatLoading(false);
    }
  };

  const removeChart = (index) => {
    setCharts(prev => prev.filter((_, i) => i !== index));
  };

  const loadDemoData = async () => {
    // Create a demo CSV blob
    const csvContent = `Name,Age,Gender,Segment,Country,Salary,Join_Date
Alice,34,Female,Premium,USA,85000,2023-01-15
Bob,28,Male,Standard,UK,62000,2023-03-22
Charlie,45,Male,Premium,India,95000,2022-11-05
Diana,31,Female,Basic,USA,48000,2024-01-10
Eve,38,Female,Standard,Germany,71000,2023-07-18
Frank,52,Male,Premium,India,120000,2021-05-30
Grace,29,Female,Basic,UK,55000,2024-03-12
Henry,41,Male,Standard,USA,78000,2022-09-14
Ivy,33,Female,Premium,Germany,88000,2023-11-25
Jack,27,Male,Basic,India,42000,2024-06-01`;
    
    const blob = new Blob([csvContent], { type: 'text/csv' });
    const demoFile = new File([blob], 'demo_customers.csv', { type: 'text/csv' });
    setFile(demoFile);
    
    // Auto-upload
    const formData = new FormData();
    formData.append('file', demoFile);
    
    setUploading(true);
    try {
      const response = await fetch(`${API_URL}/api/upload`, {
        method: 'POST',
        body: formData,
      });
      const result = await response.json();
      setDatasetId(result.dataset_id);
      setMetadata(result.metadata);
      setPreview(result.preview);
      setChatMessages([{
        text: `📊 Demo dataset loaded! ${result.row_count} rows, ${result.metadata.length} columns. Try asking me to create charts!`,
        isUser: false
      }]);
      await generateDashboard(result.dataset_id);
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="app">
      <header className="app-header">
        <h1>🤖 Conversational BI Tool</h1>
        <p>Upload data, then chat with your dashboard</p>
      </header>

      <main className="app-main">
        <section className="upload-section">
          <div className="upload-card">
            <h2>📁 Upload Dataset</h2>
            <input
              type="file"
              accept=".csv,.xlsx,.xls"
              onChange={handleFileChange}
              className="file-input"
            />
            <div className="upload-actions">
              <button 
                onClick={handleUpload} 
                disabled={uploading || !file}
                className="upload-btn"
              >
                {uploading ? '⏳ Processing...' : '🚀 Upload & Generate Dashboard'}
              </button>
              <button 
                onClick={loadDemoData}
                disabled={uploading}
                className="demo-btn"
              >
                📊 Load Demo Data
              </button>
            </div>
            {error && <div className="error-message">❌ {error}</div>}
          </div>
        </section>

        {(uploading || generating) && (
          <div className="loading-section">
            <div className="spinner"></div>
            <p>{uploading ? 'Cleaning data with AI...' : 'AI is designing your dashboard...'}</p>
          </div>
        )}

        {preview && !uploading && (
          <section className="preview-section">
            <h2>🔍 Data Preview (Cleaned)</h2>
            <div className="table-container">
              <table>
                <thead>
                  <tr>
                    {Object.keys(preview[0]).map(col => (
                      <th key={col}>{col}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {preview.map((row, i) => (
                    <tr key={i}>
                      {Object.values(row).map((val, j) => (
                        <td key={j}>{val?.toString().substring(0, 30)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {charts.length > 0 && !generating && (
          <section className="dashboard-section">
            <div className="dashboard-header">
              <h2>📊 AI-Generated Dashboard</h2>
              <button 
                className="chat-toggle-btn"
                onClick={() => setChatOpen(!chatOpen)}
              >
                {chatOpen ? '❌ Close Chat' : '💬 Ask AI'}
              </button>
            </div>
            <div className="dashboard-grid">
              {charts.map((chart, index) => (
                <ChartRenderer
                  key={`${chart.title}-${index}`}
                  config={chart}
                  data={chartData[chart.title] || []}
                  onRemove={() => removeChart(index)}
                />
              ))}
            </div>
          </section>
        )}

        {metadata && (
          <section className="metadata-section">
            <h2>📋 Dataset Metadata</h2>
            <div className="metadata-grid">
              {metadata.map((col, i) => (
                <div key={i} className="metadata-card">
                  <h4>{col.name}</h4>
                  <span className={`badge ${col.dtype.replace(/[^a-zA-Z]/g, '')}`}>{col.dtype}</span>
                  <p>{col.unique_count} unique values</p>
                  <small>Samples: {col.sample_values?.slice(0, 3).join(', ')}</small>
                </div>
              ))}
            </div>
          </section>
        )}
      </main>

      {/* Chat Sidebar */}
      <div className={`chat-sidebar ${chatOpen ? 'open' : ''}`}>
        <div className="chat-header">
          <h3>💬 Conversational BI</h3>
          <button className="close-chat" onClick={() => setChatOpen(false)}>×</button>
        </div>
        <div className="chat-messages">
          {chatMessages.length === 0 && (
            <div className="chat-empty">
              <p>Upload a dataset to start chatting!</p>
            </div>
          )}
          {chatMessages.map((msg, i) => (
            <ChatMessage key={i} message={msg} isUser={msg.isUser} />
          ))}
          {chatLoading && (
            <div className="chat-message ai">
              <div className="message-bubble loading">
                <span className="dot">.</span><span className="dot">.</span><span className="dot">.</span>
              </div>
            </div>
          )}
          <div ref={chatEndRef} />
        </div>
        <form className="chat-input-form" onSubmit={handleChatSubmit}>
          <input
            type="text"
            value={chatInput}
            onChange={(e) => setChatInput(e.target.value)}
            placeholder="Ask about your data..."
            disabled={!datasetId || chatLoading}
          />
          <button type="submit" disabled={!datasetId || chatLoading || !chatInput.trim()}>
            ➤
          </button>
        </form>
      </div>
    </div>
  );
}

export default App;
