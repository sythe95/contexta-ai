import React, { useState, useEffect, useRef } from 'react'
import {
  LayoutDashboard,
  MessageSquare,
  Database,
  LineChart,
  Download,
  Settings,
  Shield,
  Share2,
  Bookmark,
  LogOut,
  UploadCloud,
  FileText,
  Search,
  Trash2,
  ChevronRight,
  Menu,
  X,
  Eye,
  Send,
  Paperclip,
  Mic,
  HelpCircle,
  Loader2,
  Clock,
  RefreshCw,
  BarChart3,
  CheckCircle2,
  Info,
  Calendar,
  AlertCircle
} from 'lucide-react'

// Types based on backend schemas
interface FileItem {
  filename: string
  stored_path: string
  size_bytes: number
  updated_at: string
  num_chunks: number
  status: string
  summary?: string
}

interface QueryLog {
  id: number
  created_at: string
  query: string
  answer: string
  score: number
  latency_ms: number
  prompt_version: string
  retries_used: number
}

interface SourceChunk {
  content: string
  source: string
  metadata: {
    stored_path?: string
    page?: number
    Header_1?: string
    Header_2?: string
    Header_3?: string
    [key: string]: any
  }
}

interface ChatMessage {
  id: string
  sender: 'user' | 'bot'
  text: string
  confidence?: number
  latency_ms?: number
  prompt_version?: string
  retries_used?: number
  source_context?: SourceChunk[]
  timestamp: string
}

interface Stats {
  total_files: number
  total_chunks: number
  total_queries: number
  avg_latency_ms: number
  avg_confidence: number
}

const parseInline = (text: string) => {
  // Replace bold **text** -> <strong>text</strong>
  let formatted = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
  // Replace italic *text* -> <em>text</em>
  formatted = formatted.replace(/\*(.*?)\*/g, '<em>$1</em>');
  // Replace inline code `code` -> <code>code</code>
  formatted = formatted.replace(/`(.*?)`/g, '<code style="background: rgba(0,0,0,0.06); padding: 2px 6px; border-radius: 4px; font-size: 0.9em; font-family: monospace;">$1</code>');
  return formatted;
};

const parseMarkdown = (text: string) => {
  if (!text) return "";
  
  // Remove (Source: ...) patterns first
  let cleaned = text.replace(/\(Source:\s[^)]+\)/g, '').trim();

  // Split into lines
  const lines = cleaned.split('\n');
  let inList = false;
  let inTable = false;
  const result: string[] = [];

  lines.forEach((line) => {
    let trimmed = line.trim();

    // Handle Table Rows
    const isTableRow = trimmed.startsWith('|');
    if (isTableRow) {
      if (inList) { result.push('</ul>'); inList = false; }
      
      const rawCells = line.split('|');
      let cells = rawCells.slice(1, rawCells.length - 1);
      if (rawCells.length <= 2) {
        cells = rawCells;
      }
      
      const isSeparator = cells.every(c => {
        const clean = c.trim().replace(/-+/g, '').replace(/:+/g, '');
        return clean === '';
      });
      
      if (isSeparator && cells.length > 0) {
        return; // Skip separator line
      }
      
      if (!inTable) {
        result.push('<table style="width: 100%; border-collapse: collapse; margin: 12px 0; border: 1px solid var(--border-color); font-size: 13px;"><thead>');
        const headerCells = cells.map(c => `<th style="border: 1px solid var(--border-color); padding: 8px; background: rgba(247, 112, 98, 0.05); text-align: left; font-weight: 600; color: var(--text-primary);">${parseInline(c.trim())}</th>`).join('');
        result.push(`<tr>${headerCells}</tr>`);
        result.push('</thead><tbody>');
        inTable = true;
      } else {
        const bodyCells = cells.map(c => `<td style="border: 1px solid var(--border-color); padding: 8px; color: var(--text-primary);">${parseInline(c.trim())}</td>`).join('');
        result.push(`<tr>${bodyCells}</tr>`);
      }
      return;
    }

    if (inTable && !isTableRow) {
      result.push('</tbody></table>');
      inTable = false;
    }

    // Handle Headers
    if (trimmed.startsWith('### ')) {
      if (inList) { result.push('</ul>'); inList = false; }
      result.push(`<h3 style="font-size: 15px; font-weight: 600; margin-top: 14px; margin-bottom: 6px; color: var(--text-primary);">${parseInline(trimmed.substring(4))}</h3>`);
      return;
    }
    if (trimmed.startsWith('## ')) {
      if (inList) { result.push('</ul>'); inList = false; }
      result.push(`<h2 style="font-size: 17px; font-weight: 600; margin-top: 16px; margin-bottom: 8px; color: var(--text-primary);">${parseInline(trimmed.substring(3))}</h2>`);
      return;
    }
    if (trimmed.startsWith('# ')) {
      if (inList) { result.push('</ul>'); inList = false; }
      result.push(`<h1 style="font-size: 20px; font-weight: 700; margin-top: 18px; margin-bottom: 10px; color: var(--text-primary);">${parseInline(trimmed.substring(2))}</h1>`);
      return;
    }

    // Handle Bullet Lists
    const isBullet = trimmed.startsWith('- ') || trimmed.startsWith('* ') || trimmed.startsWith('• ');
    if (isBullet) {
      if (!inList) {
        result.push('<ul style="margin-left: 20px; margin-bottom: 12px; list-style-type: disc;">');
        inList = true;
      }
      const content = trimmed.substring(2);
      result.push(`<li style="margin-bottom: 6px; line-height: 1.6;">${parseInline(content)}</li>`);
      return;
    }

    // If it was in list but this line is not a bullet
    if (inList && trimmed !== "") {
      result.push('</ul>');
      inList = false;
    }

    // Empty lines
    if (trimmed === "") {
      if (inList) {
        result.push('</ul>');
        inList = false;
      }
      result.push('<div style="height: 8px;"></div>');
      return;
    }

    // Regular paragraph line
    result.push(`<p style="margin-bottom: 8px; line-height: 1.6;">${parseInline(line)}</p>`);
  });

  if (inList) {
    result.push('</ul>');
  }
  if (inTable) {
    result.push('</tbody></table>');
  }

  return result.join('');
};

function App() {
  // Navigation & UI state
  const [activeTab, setActiveTab] = useState<'dashboard' | 'chat' | 'datamgmt'>('dashboard')
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)

  // Backend data state
  const [files, setFiles] = useState<FileItem[]>([])
  const [stats, setStats] = useState<Stats>({
    total_files: 0,
    total_chunks: 0,
    total_queries: 0,
    avg_latency_ms: 0,
    avg_confidence: 0
  })
  const [logs, setLogs] = useState<QueryLog[]>([])

  // Selection states
  const [selectedFile, setSelectedFile] = useState<FileItem | null>(null)
  const [fileSummary, setFileSummary] = useState<string>('')
  const [fileSummaryLoading, setFileSummaryLoading] = useState<boolean>(false)

  // Source preview slide-out state
  const [previewOpen, setPreviewOpen] = useState(false)
  const [previewFilename, setPreviewFilename] = useState('')
  const [previewContent, setPreviewContent] = useState('')
  const [previewSections, setPreviewSections] = useState<any[]>([])
  const [previewHighlightText, setPreviewHighlightText] = useState('')
  const [previewLoading, setPreviewLoading] = useState(false)

  // Chat state
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>(() => {
    const saved = localStorage.getItem('contexta_chat_history')
    if (saved) {
      try {
        const parsed = JSON.parse(saved)
        return parsed.map((m: any) => ({
          ...m,
          text: m.text.replace(/Hi! I am Sense/g, "Hi! I am Contexta AI").replace(/Sense/g, "Contexta AI").replace(/RAG/g, "document")
        }))
      } catch (e) {
        // Fallback below
      }
    }
    return [
      {
        id: 'welcome',
        sender: 'bot',
        text: "Hi! I am Contexta AI, your intelligent document assistant. Ask me anything about your indexed knowledge bases, and I will find the answers with strict citations.",
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      }
    ]
  })
  const [chatInput, setChatInput] = useState('')
  const [chatLoading, setChatLoading] = useState(false)

  // File upload state
  const [uploadProgress, setUploadProgress] = useState<number | null>(null)
  const [uploadStatusMsg, setUploadStatusMsg] = useState('')
  const [uploadError, setUploadError] = useState(false)
  const [uploadSource, setUploadSource] = useState<'dashboard' | 'datamgmt' | null>(null)

  const chatEndRef = useRef<HTMLDivElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  // Fetch file list, statistics, and query history logs
  const fetchData = async () => {
    try {
      const filesRes = await fetch('/api/files')
      if (filesRes.ok) {
        const filesData = await filesRes.json()
        setFiles(filesData)
      }

      const statsRes = await fetch('/api/stats')
      if (statsRes.ok) {
        const statsData = await statsRes.json()
        setStats(statsData)
      }

      const logsRes = await fetch('/api/logs?limit=30')
      if (logsRes.ok) {
        const logsData = await logsRes.json()
        setLogs(logsData)
      }
    } catch (err) {
      console.error('Error fetching backend data:', err)
    }
  }

  useEffect(() => {
    fetchData()
    // Poll data every 10 seconds for real-time dashboard updates
    const interval = setInterval(fetchData, 10000)
    return () => clearInterval(interval)
  }, [])

  // Persist chat history
  useEffect(() => {
    localStorage.setItem('contexta_chat_history', JSON.stringify(chatMessages))
  }, [chatMessages])

  // Scroll to bottom of chat
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [chatMessages])

  useEffect(() => {
    if (!selectedFile) {
      setFileSummary('')
      return
    }

    const fetchSummary = async () => {
      if (selectedFile.summary) {
        setFileSummary(selectedFile.summary)
        setFileSummaryLoading(false)
        return
      }

      setFileSummaryLoading(true)
      setFileSummary('')
      try {
        const res = await fetch(`/api/files/summary?stored_path=${encodeURIComponent(selectedFile.stored_path)}`)
        if (res.ok) {
          const data = await res.json()
          setFileSummary(data.summary)
          setFiles(prev => prev.map(f => f.stored_path === selectedFile.stored_path ? { ...f, summary: data.summary } : f))
        } else {
          setFileSummary('Failed to generate summary for this document.')
        }
      } catch (err) {
        setFileSummary('Error contacting summary service.')
      } finally {
        setFileSummaryLoading(false)
      }
    }

    fetchSummary()
  }, [selectedFile])

  // Handle Drag & Drop/Click Upload
  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFiles = e.target.files
    if (!selectedFiles || selectedFiles.length === 0) return

    const file = selectedFiles[0]
    const formData = new FormData()
    formData.append('file', file)

    setUploadProgress(10)
    setUploadError(false)
    setUploadStatusMsg('Uploading file to server...')

    // Simulate upload progress
    const progressTimer = setInterval(() => {
      setUploadProgress(prev => {
        if (prev === null) return null
        if (prev >= 80) {
          clearInterval(progressTimer)
          setUploadStatusMsg('Indexing document chunks in ChromaDB...')
          return 85
        }
        return prev + 15
      })
    }, 400)

    try {
      const response = await fetch('/upload', {
        method: 'POST',
        body: formData
      })
      clearInterval(progressTimer)

      if (!response.ok) {
        const errData = await response.json()
        throw new Error(errData.detail || 'Failed to index file')
      }

      const data = await response.json()
      setUploadProgress(100)
      setUploadStatusMsg(`Success! Indexed ${data.chunks_indexed} chunks from ${data.filename}`)
      
      // Refresh files list & stats
      fetchData()

      setTimeout(() => {
        setUploadProgress(null)
        setUploadStatusMsg('')
        setUploadSource(null)
      }, 5000)
    } catch (err: any) {
      clearInterval(progressTimer)
      setUploadProgress(null)
      setUploadError(true)
      setUploadStatusMsg(err.message || 'Error indexing document.')
      setTimeout(() => {
        setUploadError(false)
        setUploadStatusMsg('')
        setUploadSource(null)
      }, 10000)
    }
  }

  // Handle File deletion
  const handleDeleteFile = async (storedPath: string) => {
    if (!confirm('Are you sure you want to delete this document from the knowledge base?')) return

    try {
      const res = await fetch(`/api/files?stored_path=${encodeURIComponent(storedPath)}`, {
        method: 'DELETE'
      })
      if (res.ok) {
        setFiles(prev => prev.filter(f => f.stored_path !== storedPath))
        if (selectedFile?.stored_path === storedPath) {
          setSelectedFile(null)
        }
        fetchData()
      } else {
        alert('Failed to delete file from backend.')
      }
    } catch (err) {
      console.error('Delete error:', err)
    }
  }

  // Handle Clear Chat history
  const handleClearChat = async () => {
    if (!confirm('Are you sure you want to delete all chat history?')) return
    
    try {
      await fetch('/api/logs', { method: 'DELETE' })
    } catch (e) {
      console.error("Failed to clear backend database logs:", e)
    }
    
    const welcomeMsg = [
      {
        id: 'welcome',
        sender: 'bot',
        text: "Hi! I am Contexta AI, your intelligent document assistant. Ask me anything about your indexed knowledge bases, and I will find the answers with strict citations.",
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      }
    ];
    setChatMessages(welcomeMsg)
    localStorage.setItem('contexta_chat_history', JSON.stringify(welcomeMsg))
    fetchData()
  }

  // Handle Chat submit
  const handleChatSubmit = async (textToSend?: string) => {
    const text = textToSend || chatInput
    if (!text.trim()) return

    if (!textToSend) {
      setChatInput('')
    }

    const userMsg: ChatMessage = {
      id: Date.now().toString(),
      sender: 'user',
      text: text,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    }

    setChatMessages(prev => [...prev, userMsg])
    setChatLoading(true)

    try {
      const res = await fetch('/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: text })
      })

      if (!res.ok) {
        throw new Error('Query request failed')
      }

      const data = await res.json()
      const botMsg: ChatMessage = {
        id: (Date.now() + 1).toString(),
        sender: 'bot',
        text: data.answer,
        confidence: data.confidence,
        latency_ms: data.latency_ms,
        prompt_version: data.prompt_version,
        retries_used: data.retries_used,
        source_context: data.source_context,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      }

      setChatMessages(prev => [...prev, botMsg])
      fetchData() // Refresh logs and stats
    } catch (err) {
      const errorMsg: ChatMessage = {
        id: (Date.now() + 1).toString(),
        sender: 'bot',
        text: 'Error: I was unable to connect to the backend query service. Please check that the server is active.',
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      }
      setChatMessages(prev => [...prev, errorMsg])
    } finally {
      setChatLoading(false)
    }
  }

  // Open the Source Preview panel
  const handleOpenSourcePreview = async (sourcePath: string, filename: string, highlightContent: string) => {
    setPreviewOpen(true)
    setPreviewFilename(filename)
    setPreviewHighlightText(highlightContent)
    setPreviewLoading(true)

    try {
      const res = await fetch(`/api/files/preview?stored_path=${encodeURIComponent(sourcePath)}`)
      if (res.ok) {
        const data = await res.json()
        setPreviewContent(data.content)
        setPreviewSections(data.sections)
      } else {
        setPreviewContent(`Unable to load content for file path: ${sourcePath}`)
        setPreviewSections([])
      }
    } catch (err) {
      setPreviewContent('Error connecting to preview service.')
      setPreviewSections([])
    } finally {
      setPreviewLoading(false)
    }
  }

  // Helper to format file sizes
  const formatBytes = (bytes: number) => {
    if (bytes === 0) return '0 B'
    const k = 1024
    const sizes = ['B', 'KB', 'MB', 'GB']
    const i = Math.floor(Math.log(bytes) / Math.log(k))
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i]
  }

  // Filtered files based on search
  const filteredFiles = files

  // Quick suggestions for Andrew's welcome card
  const quickSuggestions = [
    "Identify risks in the Q3 report and compare them to Q2",
    "List the key deliverables mentioned in our SLA agreement",
    "Verify the terms of the refund policy in the main document"
  ]

  // Render highlighted text inside document preview
  const renderHighlightedContent = () => {
    if (!previewContent) return null

    // If there is a chunk match, try to highlight it
    if (previewHighlightText) {
      // Escape special characters for regex matching
      const escapedHighlight = previewHighlightText
        .replace(/[-\/\\^$*+?.()|[\]{}]/g, '\\$&')
        .substring(0, 300) // Match first part for robustness

      const regex = new RegExp(`(${escapedHighlight})`, 'gi')
      const parts = previewContent.split(regex)

      return (
        <pre style={{ whiteSpace: 'pre-wrap', fontFamily: 'inherit' }}>
          {parts.map((part, i) =>
            regex.test(part) ? (
              <span key={i} className="source-highlight">{part}</span>
            ) : (
              part
            )
          )}
        </pre>
      )
    }

    return <pre style={{ whiteSpace: 'pre-wrap', fontFamily: 'inherit' }}>{previewContent}</pre>
  }

  // Generate simple SVG line chart from log data
  const renderChart = () => {
    // Generate default visual points if no logs exist yet
    const queryPoints = logs.length > 0 
      ? logs.map(l => l.latency_ms / 100).reverse() 
      : [12, 25, 18, 42, 35, 62, 45, 52, 60]

    const chartWidth = 320
    const chartHeight = 110
    const padding = 15

    const points = queryPoints.map((val, idx) => {
      const x = (idx / (queryPoints.length - 1)) * (chartWidth - padding * 2) + padding
      const maxVal = Math.max(...queryPoints, 50)
      const y = chartHeight - (val / maxVal) * (chartHeight - padding * 2) - padding
      return `${x},${y}`
    }).join(' ')

    return (
      <svg className="svg-chart" viewBox={`0 0 ${chartWidth} ${chartHeight}`}>
        <defs>
          <linearGradient id="chart-gradient" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#f77062" stopOpacity="0.3" />
            <stop offset="100%" stopColor="#f77062" stopOpacity="0.0" />
          </linearGradient>
        </defs>
        
        {/* Horizontal grid lines */}
        <line x1="0" y1="20" x2={chartWidth} y2="20" stroke="rgba(255,255,255,0.15)" strokeWidth="1" strokeDasharray="3 3" />
        <line x1="0" y1="55" x2={chartWidth} y2="55" stroke="rgba(255,255,255,0.15)" strokeWidth="1" strokeDasharray="3 3" />
        <line x1="0" y1="90" x2={chartWidth} y2="90" stroke="rgba(255,255,255,0.15)" strokeWidth="1" strokeDasharray="3 3" />

        {/* The area path */}
        {points && (
          <path
            d={`M ${padding},${chartHeight - padding} L ${points} L ${chartWidth - padding},${chartHeight - padding} Z`}
            className="chart-area"
          />
        )}

        {/* The line path */}
        {points && (
          <polyline
            fill="none"
            stroke="#f77062"
            strokeWidth="2.5"
            points={points}
          />
        )}
      </svg>
    )
  }

  return (
    <div className="app-container">
      {/* Hidden File Ingestion Input */}
      <input 
        type="file" 
        ref={fileInputRef} 
        onChange={handleFileUpload} 
        style={{ display: 'none' }}
        accept=".pdf,.txt,.md"
      />

      {/* Sidebar Navigation */}
      <aside className={`sidebar ${sidebarCollapsed ? 'collapsed' : ''}`}>
        <div>
          {/* Logo */}
          <div className="logo-container">
            <div className="logo-sphere"></div>
            <span className="logo-text">Contexta AI</span>
          </div>

          {/* Group 1: General */}
          <div className="nav-group" style={{ marginTop: '20px' }}>
            
            <a 
              className={`nav-item ${activeTab === 'dashboard' ? 'active' : ''}`}
              onClick={() => setActiveTab('dashboard')}
            >
              <LayoutDashboard className="nav-icon" />
              <span className="nav-text">Dashboard</span>
            </a>

            <a 
              className={`nav-item ${activeTab === 'chat' ? 'active' : ''}`}
              onClick={() => {
                setActiveTab('chat')
                setPreviewOpen(false) // Close preview to avoid overlap on fresh chat
              }}
            >
              <MessageSquare className="nav-icon" />
              <span className="nav-text">Chat Assistant</span>
            </a>

            <a 
              className={`nav-item ${activeTab === 'datamgmt' ? 'active' : ''}`}
              onClick={() => setActiveTab('datamgmt')}
            >
              <Database className="nav-icon" />
              <span className="nav-text">Data Management</span>
            </a>
          </div>
        </div>

        {/* Collapsible toggle */}
        <div className="sidebar-footer">
          <button 
            className="toggle-sidebar-btn"
            onClick={() => setSidebarCollapsed(!sidebarCollapsed)}
            title={sidebarCollapsed ? "Expand Sidebar" : "Collapse Sidebar"}
          >
            <Menu size={18} />
          </button>
        </div>
      </aside>

      {/* Main Workspace */}
      <main className="main-workspace">
        
        {/* Top Header */}
        <header className="workspace-header">
          <h1 className="workspace-title">
            {activeTab === 'dashboard' && 'Dashboard'}
            {activeTab === 'chat' && 'Chat Assistant'}
            {activeTab === 'datamgmt' && 'Data Management'}
          </h1>
          {activeTab === 'chat' && chatMessages.length > 1 && (
            <button 
              className="clear-chat-btn" 
              onClick={handleClearChat}
              title="Clear all chat messages"
            >
              <Trash2 size={16} />
            </button>
          )}
        </header>

        {/* View Switcher Content */}
        <div className="view-content">
          
          {/* ==================== 1. RAG DASHBOARD VIEW ==================== */}
          {activeTab === 'dashboard' && (
            <div className="dashboard-full">
              
              {/* Dashboard Left Columns */}
              <div className="dashboard-left">
                <div className="dashboard-grid">
                  {/* Upload Card */}
                  <div className="glass-card upload-card" onClick={() => { setUploadSource('dashboard'); fileInputRef.current?.click(); }}>
                    <UploadCloud className="upload-icon" />
                    <span className="upload-title">New Document Upload</span>
                    <span className="upload-subtitle">Drag and drop PDF / TXT / MD files here</span>
                    
                    {uploadSource === 'dashboard' && uploadProgress !== null && (
                      <div className="upload-progress-container">
                        <div className="progress-bar-bg">
                          <div className="progress-bar-fill" style={{ width: `${uploadProgress}%` }}></div>
                        </div>
                        <span style={{ fontSize: '11px', color: 'var(--accent-color)', marginTop: '4px', display: 'block' }}>
                          {uploadStatusMsg}
                        </span>
                      </div>
                    )}
                    {uploadSource === 'dashboard' && uploadError && (
                      <span style={{ fontSize: '11px', color: '#d50000', marginTop: '4px', display: 'block', padding: '0 10px' }}>
                        {uploadStatusMsg}
                      </span>
                    )}
                  </div>

                  {/* KB List summary */}
                  <div className="glass-card kb-card">
                    <span className="kb-card-header">Knowledge Base Overview</span>
                    <div className="kb-item" onClick={() => setActiveTab('datamgmt')}>
                      <div className="kb-item-label">
                        <Database className="kb-item-icon" />
                        <span>Indexed Documents ({stats.total_files})</span>
                      </div>
                      <ChevronRight className="kb-item-arrow" />
                    </div>

                    <div className="kb-item" onClick={() => setActiveTab('chat')}>
                      <div className="kb-item-label">
                        <MessageSquare className="kb-item-icon" />
                        <span>Total Queries ({stats.total_queries})</span>
                      </div>
                      <ChevronRight className="kb-item-arrow" />
                    </div>
                  </div>
                </div>

                {/* Recently Indexed Documents */}
                <div className="glass-card recent-docs-card">
                  <span className="recent-docs-header">Recently Indexed Documents</span>
                  <div className="recent-docs-list">
                    {files.length === 0 ? (
                      <div style={{ textAlign: 'center', color: 'var(--text-muted)', padding: '20px 0', fontSize: '13px' }}>
                        No indexed files found. Upload a document to start.
                      </div>
                    ) : (
                      files.slice(0, 5).map((file, i) => (
                        <div className="recent-doc-row" key={i}>
                          <div className="doc-icon-wrapper">
                            <FileText className="doc-icon" />
                          </div>
                          <div className="doc-meta">
                            <div className="doc-name">{file.filename}</div>
                            <div className="doc-type-label">{file.num_chunks} chunks • {formatBytes(file.size_bytes)}</div>
                          </div>
                          <span className="status-badge clean">Clean</span>
                        </div>
                      ))
                    )}
                  </div>
                </div>

              </div>

              {/* Dashboard Right Column (Welcome Card) */}
              <div className="dashboard-right">
                <div className="glass-card welcome-panel">
                  <div>
                    <h2 className="welcome-text" style={{ textAlign: 'left', marginTop: '10px' }}>Query Assistant</h2>
                    <p className="welcome-subtext" style={{ textAlign: 'left', padding: 0, marginBottom: '20px' }}>
                      Ask questions and search through all indexed document content.
                    </p>

                    {/* Quick suggestion cards */}
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', marginTop: '20px' }}>
                      {quickSuggestions.map((s, idx) => (
                        <div 
                          key={idx}
                          style={{
                            background: 'rgba(255, 255, 255, 0.45)',
                            border: '1px solid rgba(255, 255, 255, 0.6)',
                            padding: '12px 14px',
                            borderRadius: '12px',
                            fontSize: '12px',
                            cursor: 'pointer',
                            transition: 'all 0.2s',
                          }}
                          onClick={() => {
                            setActiveTab('chat')
                            handleChatSubmit(s)
                          }}
                          className="kb-item"
                        >
                          "{s}"
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="welcome-chat-box">
                    <input 
                      type="text" 
                      placeholder="Ask Anything..." 
                      className="welcome-chat-input"
                      value={chatInput}
                      onChange={(e) => setChatInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          setActiveTab('chat')
                          handleChatSubmit()
                        }
                      }}
                    />
                    <button className="welcome-chat-send" onClick={() => {
                      setActiveTab('chat')
                      handleChatSubmit()
                    }}>
                      <Send className="welcome-chat-icon" />
                    </button>
                  </div>
                </div>
              </div>

            </div>
          )}

          {/* ==================== 2. RAG CHAT VIEW ==================== */}
          {activeTab === 'chat' && (
            <div className="chat-layout">
              
              {/* Left Column: Source Preview slide-out */}
              {previewOpen && (
                <div className="glass-card source-preview-panel">
                  <div className="source-preview-header">
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <FileText size={16} style={{ color: 'var(--accent-color)' }} />
                      <span className="source-preview-title">Source Preview: {previewFilename}</span>
                    </div>
                    <button className="source-close-btn" onClick={() => setPreviewOpen(false)}>
                      <X size={18} />
                    </button>
                  </div>

                  <div className="source-content-scroll">
                    {previewLoading ? (
                      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '8px', padding: '40px 0' }}>
                        <Loader2 className="loader-spinner" style={{ width: '24px', height: '24px' }} />
                        <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Reconstructing document contents...</span>
                      </div>
                    ) : (
                      renderHighlightedContent()
                    )}
                  </div>
                </div>
              )}

              {/* Right/Center Column: Chat workspace */}
              <div className="chat-main">
                <div className="chat-messages-container">
                  {chatMessages.map((msg) => (
                    <div className={`chat-message ${msg.sender}`} key={msg.id}>
                      <span className="message-sender-lbl">
                        {msg.sender === 'user' ? 'You' : 'Contexta AI (Agent)'}
                        <span style={{ fontWeight: '400', fontSize: '9px', opacity: 0.7 }}>{msg.timestamp}</span>
                      </span>
                      
                      <div className="message-bubble">
                        <div className="markdown-body" dangerouslySetInnerHTML={{ 
                          __html: parseMarkdown(msg.text)
                        }}></div>

                        {/* RAG Metadata stats */}
                        {msg.sender === 'bot' && (msg.confidence !== undefined || msg.latency_ms !== undefined) && (
                          <div className="message-meta-tags">
                            {msg.confidence !== undefined && (
                              <span className="meta-tag">
                                Confidence: {Math.round(msg.confidence * 100)}%
                              </span>
                            )}
                            {msg.latency_ms !== undefined && (
                              <span className="meta-tag" style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                                <Clock size={10} /> {msg.latency_ms} ms
                              </span>
                            )}
                            {msg.retries_used !== undefined && msg.retries_used > 0 && (
                              <span className="meta-tag" style={{ display: 'flex', alignItems: 'center', gap: '4px', color: '#ffb300' }}>
                                <RefreshCw size={10} /> Retried
                              </span>
                            )}
                            {/* Version and falls removed */}
                          </div>
                        )}

                        {/* RAG Citations (Retrieved chunks) */}
                        {msg.sender === 'bot' && msg.source_context && msg.source_context.length > 0 && (
                          <div className="message-sources">
                            <span style={{ fontSize: '11px', fontWeight: '600', color: 'var(--text-muted)', marginTop: '4px' }}>
                              RETRIEVED SOURCE EVIDENCE
                            </span>
                            {(() => {
                              const uniqueSources: typeof msg.source_context = [];
                              const seen = new Set();
                              msg.source_context.forEach(src => {
                                const key = `${src.source}_${src.metadata.Header_1 || ''}`;
                                if (!seen.has(key)) {
                                  seen.add(key);
                                  uniqueSources.push(src);
                                }
                              });
                              return uniqueSources.map((src, i) => (
                                <div className="source-badge-row" key={i}>
                                  <div className="source-badge-info">
                                    <FileText size={12} style={{ color: 'var(--accent-color)' }} />
                                    <span style={{ fontWeight: '600' }}>
                                      {src.source}
                                    </span>
                                    <span style={{ color: 'var(--text-muted)', fontSize: '10px', maxWidth: '200px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                                      {src.metadata.Header_1 || 'General Section'}
                                    </span>
                                  </div>
                                  <button 
                                    className="source-badge-btn"
                                    onClick={() => handleOpenSourcePreview(src.metadata.stored_path || '', src.source, src.content)}
                                  >
                                    <Eye size={12} />
                                    <span>View</span>
                                  </button>
                                </div>
                              ));
                            })()}
                          </div>
                        )}
                      </div>
                    </div>
                  ))}

                  {chatLoading && (
                    <div className="chat-message bot">
                      <span className="message-sender-lbl">Contexta AI (Agent)</span>
                      <div className="message-bubble" style={{ background: 'rgba(255, 255, 255, 0.3)' }}>
                        <div className="animate-pulse-dots" style={{ display: 'flex', gap: '4px', padding: '4px 0' }}>
                          <span>•</span><span>•</span><span>•</span>
                        </div>
                      </div>
                    </div>
                  )}
                  
                  <div ref={chatEndRef} />
                </div>

                {/* Input box */}
                <div className="chat-input-bar-container">
                  <input 
                    type="text" 
                    placeholder="Ask Anything..." 
                    className="chat-input-field"
                    style={{ paddingLeft: '20px' }}
                    value={chatInput}
                    onChange={(e) => setChatInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') handleChatSubmit()
                    }}
                    disabled={chatLoading}
                  />

                  <button 
                    className="chat-send-btn" 
                    onClick={() => handleChatSubmit()}
                    disabled={chatLoading}
                  >
                    {chatLoading ? <Loader2 size={16} className="loader-spinner" /> : <Send size={16} />}
                  </button>
                </div>
              </div>

            </div>
          )}

          {/* ==================== 3. DATA MANAGEMENT VIEW ==================== */}
          {activeTab === 'datamgmt' && (
            <div className="data-mgmt-layout">
              
              {/* Left Column: Data connectors + Table */}
              <div className="data-mgmt-main">
                        {/* Upload Banner */}
                <div 
                  className="glass-card connector-card" 
                  style={{ display: 'flex', justifyContent: 'space-between', padding: '16px 24px', cursor: 'pointer', marginBottom: '8px' }} 
                  onClick={() => { setUploadSource('datamgmt'); fileInputRef.current?.click(); }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
                    <div className="doc-icon-wrapper" style={{ background: 'rgba(247, 112, 98, 0.15)' }}>
                      <UploadCloud size={20} style={{ color: 'var(--accent-color)' }} />
                    </div>
                    <div>
                      <div style={{ fontSize: '15px', fontWeight: '600' }}>Index New Document</div>
                      <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>Upload PDF, TXT, or MD files to add them to your vector store</div>
                    </div>
                  </div>
                  <button className="nav-item active" style={{ margin: 0, padding: '8px 16px', fontSize: '12px' }}>
                    Upload File
                  </button>
                </div>

                {uploadSource === 'datamgmt' && uploadProgress !== null && (
                  <div className="glass-card" style={{ padding: '14px 24px', marginBottom: '12px' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
                      <span style={{ fontSize: '12px', fontWeight: '600', color: 'var(--text-primary)' }}>
                        {uploadStatusMsg}
                      </span>
                      <span style={{ fontSize: '12px', fontWeight: '700', color: 'var(--accent-color)' }}>
                        {uploadProgress}%
                      </span>
                    </div>
                    <div className="progress-bar-bg" style={{ height: '6px' }}>
                      <div className="progress-bar-fill" style={{ width: `${uploadProgress}%`, height: '6px', borderRadius: '3px' }}></div>
                    </div>
                  </div>
                )}
                {uploadSource === 'datamgmt' && uploadError && (
                  <div className="glass-card" style={{ padding: '14px 24px', marginBottom: '12px', background: 'rgba(213, 0, 0, 0.05)' }}>
                    <span style={{ fontSize: '12px', color: '#d50000', fontWeight: '500' }}>
                      {uploadStatusMsg}
                    </span>
                  </div>
                )}

                {/* Main Table card */}
                <div className="glass-card table-container-card">
                  <div className="table-header-row">
                    <span style={{ fontSize: '16px', fontWeight: '600' }}>Knowledge Bases</span>
                  </div>

                  <div className="data-table-scroll">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>File</th>
                          <th>Status</th>
                          <th>Last Updated</th>
                          <th>Size</th>
                          <th>Chunks</th>
                          <th style={{ width: '40px' }}></th>
                        </tr>
                      </thead>
                      <tbody>
                        {filteredFiles.length === 0 ? (
                          <tr>
                            <td colSpan={6} style={{ textAlign: 'center', padding: '30px 0', color: 'var(--text-muted)' }}>
                              No documents indexed yet.
                            </td>
                          </tr>
                        ) : (
                          filteredFiles.map((file, i) => (
                            <tr 
                              key={i} 
                              className={selectedFile?.stored_path === file.stored_path ? 'selected' : ''}
                              onClick={() => setSelectedFile(file)}
                              style={{ cursor: 'pointer' }}
                            >
                              <td>
                                <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                                  <FileText size={14} style={{ color: 'var(--accent-color)' }} />
                                  <span style={{ fontWeight: '500', color: 'var(--text-primary)', maxWidth: '180px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                                    {file.filename}
                                  </span>
                                </div>
                              </td>
                              <td><span className="status-badge clean">Clean</span></td>
                              <td>
                                {file.updated_at 
                                  ? new Date(file.updated_at).toLocaleDateString([], { month: 'short', day: 'numeric' }) + ' at ' + new Date(file.updated_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
                                  : 'Aug 23, 1:30 PM'}
                              </td>
                              <td>{formatBytes(file.size_bytes)}</td>
                              <td>{file.num_chunks}</td>
                              <td>
                                <button 
                                  className="trash-btn" 
                                  onClick={(e) => {
                                    e.stopPropagation()
                                    handleDeleteFile(file.stored_path)
                                  }}
                                  title="Delete Document"
                                >
                                  <Trash2 size={14} />
                                </button>
                              </td>
                            </tr>
                          ))
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>

              </div>

              {/* Right Column: File summary + Details */}
              <div className="glass-card file-details-panel">
                <span style={{ fontSize: '12px', fontWeight: '700', textTransform: 'uppercase', color: 'var(--text-muted)' }}>
                  File Detail Info
                </span>

                {selectedFile ? (
                  <>
                    <div style={{ display: 'flex', gap: '10px', alignItems: 'flex-start' }}>
                      <div className="doc-icon-wrapper" style={{ width: '40px', height: '40px', borderRadius: '10px' }}>
                        <FileText size={20} style={{ color: 'var(--accent-color)' }} />
                      </div>
                      <div>
                        <div className="detail-header-name">{selectedFile.filename}</div>
                        <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                          File format: .{selectedFile.filename.split('.').pop()?.toUpperCase()}
                        </span>
                      </div>
                    </div>

                    <div>
                      <div className="detail-section-title">AI Summary Preview</div>
                      {fileSummaryLoading ? (
                        <div className="summary-loader">
                          <Loader2 size={12} className="loader-spinner" />
                          <span>Generating summary using LLM...</span>
                        </div>
                      ) : (
                        <div className="detail-summary-text" dangerouslySetInnerHTML={{
                          __html: parseMarkdown(fileSummary || "Select this file to read summary metadata.")
                        }}></div>
                      )}
                    </div>

                    <div>
                      <div className="detail-section-title">Metadata Stats</div>
                      <div className="detail-meta-list">
                        <div className="detail-meta-item">
                          <span className="detail-meta-label">Total Chunks</span>
                          <span className="detail-meta-val">{selectedFile.num_chunks}</span>
                        </div>
                        <div className="detail-meta-item">
                          <span className="detail-meta-label">File Size</span>
                          <span className="detail-meta-val">{formatBytes(selectedFile.size_bytes)}</span>
                        </div>
                        <div className="detail-meta-item">
                          <span className="detail-meta-label">Path on Server</span>
                          <span className="detail-meta-val" style={{ fontSize: '9px', opacity: 0.6, maxWidth: '160px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {selectedFile.stored_path}
                          </span>
                        </div>
                      </div>
                    </div>

                    <button 
                      className="nav-item active" 
                      style={{ justifyContent: 'center', marginTop: 'auto', gap: '6px' }}
                      onClick={() => {
                        setActiveTab('chat')
                        setPreviewOpen(true)
                        handleOpenSourcePreview(selectedFile.stored_path, selectedFile.filename, '')
                      }}
                    >
                      <Eye size={16} />
                      <span>Open in Source Preview</span>
                    </button>
                  </>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: '100%', color: 'var(--text-muted)', gap: '10px' }}>
                    <Info size={28} />
                    <span style={{ fontSize: '13px', textAlign: 'center' }}>
                      Select a file from the knowledge bases table to inspect details and AI summary.
                    </span>
                  </div>
                )}
              </div>

            </div>
          )}

        </div>
      </main>
    </div>
  )
}

export default App
