import React, { useCallback, useState, useEffect, useRef } from 'react'
import ComparisonResult, { type RevisionComparison } from './ComparisonResult'
import ModelConnections from './ModelConnections'
import {
  LayoutDashboard,
  MessageSquare,
  Database,
  UploadCloud,
  FileText,
  Trash2,
  ChevronRight,
  Menu,
  X,
  Eye,
  Send,
  Loader2,
  Clock,
  RefreshCw,
  Info,
  Plug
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
  document_id?: string | null
  revision_id?: string | null
}

interface SourceChunk {
  content: string
  source: string
  metadata: {
    stored_path?: string
    page?: number
    passage_id?: string
    revision_id?: string
    Header_1?: string
    Header_2?: string
    Header_3?: string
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
  comparison?: RevisionComparison
  generation_status?: 'ok' | 'generation_failed'
  timestamp: string
}

interface PreviewTarget {
  filename: string
  storedPath?: string
  passageId?: string
  quote?: string
  revisionId?: string
  page?: number
  trigger?: HTMLElement
}

interface Stats {
  total_files: number
  total_chunks: number
  total_queries: number
  avg_latency_ms: number
  avg_confidence: number
}

const parseInline = (text: string) => {
  const escaped = text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  // Replace bold **text** -> <strong>text</strong>
  let formatted = escaped.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
  // Replace italic *text* -> <em>text</em>
  formatted = formatted.replace(/\*(.*?)\*/g, '<em>$1</em>');
  // Replace inline code `code` -> <code>code</code>
  formatted = formatted.replace(/`(.*?)`/g, '<code style="background: rgba(0,0,0,0.06); padding: 2px 6px; border-radius: 4px; font-size: 0.9em; font-family: monospace;">$1</code>');
  return formatted;
};

const parseMarkdown = (text: string) => {
  if (!text) return "";
  
  // Remove (Source: ...) patterns first
  const cleaned = text.replace(/\(Source:\s[^)]+\)/g, '').trim();

  // Split into lines
  const lines = cleaned.split('\n');
  let inList = false;
  let inTable = false;
  const result: string[] = [];

  lines.forEach((line) => {
    const trimmed = line.trim();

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

function createChatMessage(sender: ChatMessage['sender'], text: string): ChatMessage {
  return {
    id: crypto.getRandomValues(new Uint32Array(4)).join('-'),
    sender,
    text,
    timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
  }
}

function uniqueSourceChunks(sources: SourceChunk[]): SourceChunk[] {
  const seen = new Set<string>()
  return sources.filter(({ metadata, source }) => {
    const key = metadata.passage_id || `${metadata.stored_path || source}_${metadata.Header_1 || ''}`
    if (seen.has(key)) return false
    seen.add(key)
    return true
  })
}

function App() {
  // Navigation & UI state
  const [activeTab, setActiveTab] = useState<'dashboard' | 'chat' | 'datamgmt' | 'models'>('dashboard')
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)

  // Backend data state
  const [files, setFiles] = useState<FileItem[]>([])
  const [filesStatus, setFilesStatus] = useState<'loading' | 'ready' | 'error'>('loading')
  const [stats, setStats] = useState<Stats>({
    total_files: 0,
    total_chunks: 0,
    total_queries: 0,
    avg_latency_ms: 0,
    avg_confidence: 0
  })

  // Selection states
  const [selectedFile, setSelectedFile] = useState<FileItem | null>(null)
  const [summaryResult, setSummaryResult] = useState<{ file: FileItem; text: string } | null>(null)
  const fileSummary = selectedFile?.summary || (summaryResult?.file === selectedFile ? summaryResult.text : '')
  const fileSummaryLoading = !!selectedFile && !selectedFile.summary && summaryResult?.file !== selectedFile

  // Source preview slide-out state
  const [previewOpen, setPreviewOpen] = useState(false)
  const [previewFilename, setPreviewFilename] = useState('')
  const [previewContent, setPreviewContent] = useState('')
  const [previewHighlightText, setPreviewHighlightText] = useState('')
  const [previewRange, setPreviewRange] = useState<{ start: number; end: number } | null>(null)
  const [previewLoading, setPreviewLoading] = useState(false)
  const [previewError, setPreviewError] = useState('')

  // Chat state
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>(() => {
    const saved = localStorage.getItem('contexta_chat_history')
    if (saved) {
      try {
        const parsed: ChatMessage[] = JSON.parse(saved)
        return parsed.map(m => ({
          ...m,
          text: m.text.replace(/Hi! I am Sense/g, "Hi! I am Contexta AI").replace(/Sense/g, "Contexta AI").replace(/RAG/g, "document")
        }))
      } catch {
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
  const [comparisonMode, setComparisonMode] = useState(false)
  const [revisionPickerOpen, setRevisionPickerOpen] = useState(false)
  const [revisionPair, setRevisionPair] = useState<[string, string]>(['', ''])

  // File upload state
  const [uploadProgress, setUploadProgress] = useState<number | null>(null)
  const [uploadStatusMsg, setUploadStatusMsg] = useState('')
  const [uploadError, setUploadError] = useState(false)
  const [uploadSource, setUploadSource] = useState<'dashboard' | 'datamgmt' | null>(null)

  const chatEndRef = useRef<HTMLDivElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const uploadDocumentId = useRef<string | null>(null)
  const previewRequest = useRef(0)
  const highlightedPassage = useRef<HTMLSpanElement>(null)
  const previewCloseRef = useRef<HTMLButtonElement>(null)
  const previewTrigger = useRef<HTMLElement | undefined>(undefined)
  const previewTarget = useRef<PreviewTarget | undefined>(undefined)
  const revisionPickerRef = useRef<HTMLSelectElement>(null)
  const comparisonToggleRef = useRef<HTMLButtonElement>(null)
  const revisions = [...new Map(files.filter(file => file.revision_id).map(file => [file.revision_id!, file])).values()]
  const pairReady = !!revisionPair[0] && revisionPair[0] !== revisionPair[1]
    && revisionPair.every(id => revisions.some(file => file.revision_id === id))

  useEffect(() => {
    highlightedPassage.current?.scrollIntoView({ block: 'nearest' })
  }, [previewContent, previewRange, previewLoading, previewOpen])

  // Fetch the file list and dashboard statistics.
  const fetchData = useCallback(async () => {
    try {
      const filesRes = await fetch('/api/files')
      if (filesRes.ok) {
        const filesData = await filesRes.json()
        setFiles(filesData)
        setFilesStatus('ready')
      } else {
        setFilesStatus('error')
      }

      const statsRes = await fetch('/api/stats')
      if (statsRes.ok) {
        const statsData = await statsRes.json()
        setStats(statsData)
      }

    } catch (err) {
      setFilesStatus(status => status === 'loading' ? 'error' : status)
      console.error('Error fetching backend data:', err)
    }
  }, [])

  useEffect(() => {
    const initial = setTimeout(fetchData, 0)
    const interval = setInterval(fetchData, 10000)
    return () => {
      clearTimeout(initial)
      clearInterval(interval)
    }
  }, [fetchData])

  // Persist chat history
  useEffect(() => {
    localStorage.setItem('contexta_chat_history', JSON.stringify(chatMessages))
  }, [chatMessages])

  // Scroll to bottom of chat
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({
      behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
    })
  }, [chatMessages])

  useEffect(() => {
    if (!selectedFile || selectedFile.summary) return
    const controller = new AbortController()

    const fetchSummary = async () => {
      try {
        const res = await fetch(`/api/files/summary?stored_path=${encodeURIComponent(selectedFile.stored_path)}`, {
          signal: controller.signal,
        })
        if (controller.signal.aborted) return
        if (res.ok) {
          const data = await res.json()
          if (controller.signal.aborted) return
          setSummaryResult({ file: selectedFile, text: data.summary })
          setFiles(prev => prev.map(f => f.stored_path === selectedFile.stored_path ? { ...f, summary: data.summary } : f))
        } else {
          setSummaryResult({ file: selectedFile, text: 'Failed to generate summary for this document.' })
        }
      } catch {
        if (!controller.signal.aborted) {
          setSummaryResult({ file: selectedFile, text: 'Error contacting summary service.' })
        }
      }
    }

    void fetchSummary()
    return () => controller.abort()
  }, [selectedFile])

  const openFilePicker = (source: 'dashboard' | 'datamgmt', documentId: string | null = null) => {
    uploadDocumentId.current = documentId
    setUploadSource(source)
    fileInputRef.current?.click()
  }

  // Handle Drag & Drop/Click Upload
  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFiles = e.target.files
    if (!selectedFiles || selectedFiles.length === 0) return

    const file = selectedFiles[0]
    const formData = new FormData()
    formData.append('file', file)
    if (uploadDocumentId.current) formData.append('document_id', uploadDocumentId.current)
    uploadDocumentId.current = null
    e.target.value = ''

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
      setUploadStatusMsg(`${data.filename} is ready · ${data.chunks_indexed} chunks`)
      
      // Refresh files list & stats
      fetchData()

      setTimeout(() => {
        setUploadProgress(null)
        setUploadStatusMsg('')
        setUploadSource(null)
      }, 5000)
    } catch (err) {
      clearInterval(progressTimer)
      setUploadProgress(null)
      setUploadError(true)
      setUploadStatusMsg(err instanceof Error && err.message ? err.message : 'Error indexing document.')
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
    
    const welcomeMsg: ChatMessage[] = [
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
    const compare = activeTab === 'chat' && comparisonMode
    if (chatLoading || !text.trim() || (compare && !pairReady)) return
    if (compare && window.matchMedia('(max-width: 640px)').matches) setRevisionPickerOpen(false)
    if (activeTab === 'dashboard') setComparisonMode(false)

    if (!textToSend) {
      setChatInput('')
    }

    const userMsg = createChatMessage('user', text)
    setChatMessages(prev => [...prev, userMsg])
    setChatLoading(true)

    try {
      const res = await fetch('/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: text, ...(compare && { compare_revision_ids: revisionPair }) })
      })

      if (!res.ok) {
        throw new Error('Query request failed')
      }

      const data = await res.json()
      const botMsg: ChatMessage = {
        ...createChatMessage('bot', data.answer),
        confidence: data.comparison || data.generation_status === 'generation_failed' ? undefined : data.confidence,
        latency_ms: data.latency_ms,
        prompt_version: data.prompt_version,
        retries_used: data.retries_used,
        source_context: data.comparison ? undefined : data.source_context,
        comparison: data.comparison ?? undefined,
        generation_status: data.generation_status ?? undefined,
      }

      setChatMessages(prev => [...prev, botMsg])
      fetchData()
    } catch {
      const errorMsg = createChatMessage('bot', 'Error: I was unable to connect to the backend query service. Please check that the server is active.')
      setChatMessages(prev => [...prev, errorMsg])
    } finally {
      setChatLoading(false)
    }
  }

  const closePreview = (restoreFocus = true) => {
    previewRequest.current++
    setPreviewOpen(false)
    const trigger = previewTrigger.current
    if (restoreFocus) requestAnimationFrame(() => {
      const destination = trigger?.isConnected ? trigger : document.getElementById('chat-question')
      destination?.focus({ preventScroll: true })
    })
  }

  const openRevisionPicker = () => {
    setComparisonMode(true)
    setRevisionPickerOpen(true)
    requestAnimationFrame(() => (revisionPickerRef.current ?? comparisonToggleRef.current)?.focus())
  }

  const handleOpenSourcePreview = async (target: PreviewTarget) => {
    const { storedPath, passageId, filename, quote, revisionId, page, trigger } = target
    const request = ++previewRequest.current
    previewTarget.current = target
    previewTrigger.current = trigger
    setPreviewOpen(true)
    setPreviewFilename(filename)
    setPreviewContent('')
    setPreviewError('')
    setPreviewHighlightText(quote ?? '')
    setPreviewRange(null)
    setPreviewLoading(true)
    requestAnimationFrame(() => {
      if (request === previewRequest.current) previewCloseRef.current?.focus({ preventScroll: true })
    })

    try {
      const params = new URLSearchParams()
      if (storedPath) params.set('stored_path', storedPath)
      if (passageId) params.set('passage_id', passageId)
      const response = await fetch(`/api/files/preview?${params}`)
      if (!response.ok) throw new Error('Preview unavailable')
      const data = await response.json()
      if (request !== previewRequest.current) return
      const passage = data.passage
      if (typeof data.content !== 'string' || (passageId && passage?.passage_id !== passageId)
        || (revisionId && passage?.revision_id !== revisionId) || (page !== undefined && passage?.page !== page)) {
        throw new Error('Passage identity mismatch')
      }
      if (passage) {
        // Python offsets count Unicode code points. Narrow the highlight to the exact quote within that passage.
        const characters = Array.from(data.content as string)
        const excerpt = characters.slice(passage.start_offset, passage.end_offset).join('')
        const quoteOffset = quote ? excerpt.indexOf(quote) : -1
        if (revisionId && quote && quoteOffset < 0) throw new Error('Quotation unavailable')
        const start = quoteOffset < 0
          ? passage.start_offset
          : passage.start_offset + Array.from(excerpt.slice(0, quoteOffset)).length
        const end = quoteOffset < 0 ? passage.end_offset : start + Array.from(quote!).length
        setPreviewFilename(`${filename} · Page ${passage.page}`)
        setPreviewRange({ start, end })
      }
      setPreviewContent(data.content)
    } catch {
      if (request === previewRequest.current) setPreviewError(
        passageId ? 'Could not open this passage. Try again or check that the revision is still indexed.'
          : 'Could not open this document. Try again or check that it is still indexed.'
      )
    } finally {
      if (request === previewRequest.current) setPreviewLoading(false)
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

    if (previewRange) {
      const characters = Array.from(previewContent)
      const { start, end } = previewRange
      return (
        <pre style={{ whiteSpace: 'pre-wrap', fontFamily: 'inherit' }}>
          {characters.slice(0, start).join('')}
          <span ref={highlightedPassage} className="source-highlight">{characters.slice(start, end).join('')}</span>
          {characters.slice(end).join('')}
        </pre>
      )
    }

    // If there is a chunk match, try to highlight it
    if (previewHighlightText) {
      // Escape special characters for regex matching
      const escapedHighlight = previewHighlightText
        .replace(/[-/\\^$*+?.()|[\]{}]/g, '\\$&')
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
            
            <button type="button" aria-label="Dashboard" aria-current={activeTab === 'dashboard' ? 'page' : undefined}
              className={`nav-item ${activeTab === 'dashboard' ? 'active' : ''}`}
              onClick={() => { closePreview(false); setActiveTab('dashboard') }}
            >
              <LayoutDashboard className="nav-icon" />
              <span className="nav-text">Dashboard</span>
            </button>

            <button type="button" aria-label="Chat Assistant" aria-current={activeTab === 'chat' ? 'page' : undefined}
              className={`nav-item ${activeTab === 'chat' ? 'active' : ''}`}
              onClick={() => {
                setActiveTab('chat')
                closePreview(false)
              }}
            >
              <MessageSquare className="nav-icon" />
              <span className="nav-text">Chat Assistant</span>
            </button>

            <button type="button" aria-label="Data Management" aria-current={activeTab === 'datamgmt' ? 'page' : undefined}
              className={`nav-item ${activeTab === 'datamgmt' ? 'active' : ''}`}
              onClick={() => { closePreview(false); setActiveTab('datamgmt') }}
            >
              <Database className="nav-icon" />
              <span className="nav-text">Data Management</span>
            </button>

            <button type="button" aria-label="Model Connections" aria-current={activeTab === 'models' ? 'page' : undefined}
              className={`nav-item ${activeTab === 'models' ? 'active' : ''}`}
              onClick={() => { closePreview(false); setActiveTab('models') }}
            >
              <Plug className="nav-icon" />
              <span className="nav-text">Model Connections</span>
            </button>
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
            {activeTab === 'models' && 'Model Connections'}
          </h1>
          {activeTab === 'chat' && chatMessages.length > 1 && (
            <button 
              className="clear-chat-btn" 
              onClick={handleClearChat}
              aria-label="Clear all chat messages"
              title="Clear all chat messages"
            >
              <Trash2 size={16} />
            </button>
          )}
        </header>

        {/* View Switcher Content */}
        <div className="view-content">
          {activeTab === 'models' && <ModelConnections />}
          
          {/* ==================== 1. RAG DASHBOARD VIEW ==================== */}
          {activeTab === 'dashboard' && (
            <div className="dashboard-full">
              
              {/* Dashboard Left Columns */}
              <div className="dashboard-left">
                <div className="dashboard-grid">
                  {/* Upload Card */}
                  <div className="glass-card upload-card" onClick={() => openFilePicker('dashboard')}>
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
            <div className={`chat-layout${previewOpen ? ' with-preview' : ''}`}>
              
              {/* Left Column: Source Preview slide-out */}
              {previewOpen && (
                <section
                  className="glass-card source-preview-panel"
                  aria-labelledby="source-preview-title"
                  onKeyDown={(event) => {
                    if (event.key === 'Escape') closePreview()
                  }}
                >
                  <div className="source-preview-header">
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <FileText size={16} style={{ color: 'var(--accent-color)' }} aria-hidden="true" />
                      <h2 id="source-preview-title" className="source-preview-title">{previewFilename}</h2>
                    </div>
                    <button ref={previewCloseRef} type="button" className="source-close-btn" aria-label="Close source preview" onClick={() => closePreview()}>
                      <X size={18} aria-hidden="true" />
                    </button>
                  </div>

                  <div className="source-content-scroll" tabIndex={0} role="region" aria-label="Source text">
                    {previewLoading ? (
                      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '8px', padding: '40px 0' }}>
                        <Loader2 className="loader-spinner" style={{ width: '24px', height: '24px' }} />
                        <span role="status" style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>Loading source…</span>
                      </div>
                    ) : previewError ? (
                      <div className="preview-error">
                        <p role="alert">{previewError}</p>
                        <button type="button" className="comparison-toggle" onClick={() => {
                          if (previewTarget.current) void handleOpenSourcePreview(previewTarget.current)
                        }}>Retry preview</button>
                      </div>
                    ) : (
                      renderHighlightedContent()
                    )}
                  </div>
                </section>
              )}

              {/* Right/Center Column: Chat workspace */}
              <div className="chat-main">
                <div className="chat-messages-container" role="log" aria-label="Chat messages">
                  {chatMessages.map((msg) => (
                    <div className={`chat-message ${msg.sender}${msg.comparison ? ' comparison-message' : ''}`} key={msg.id}>
                      <span className="message-sender-lbl">
                        {msg.sender === 'user' ? 'You' : 'Contexta AI (Agent)'}
                        <span style={{ fontWeight: '400', fontSize: '9px', opacity: 0.7 }}>{msg.timestamp}</span>
                      </span>
                      
                      <div className="message-bubble">
                        {msg.generation_status === 'generation_failed' ? (
                          <div className="chat-generation-error" role="alert">
                            <strong>Generation failed</strong>
                            <p>{msg.text}</p>
                          </div>
                        ) : msg.comparison ? (
                          <ComparisonResult
                            comparison={msg.comparison}
                            onChoose={openRevisionPicker}
                            onOpenPassage={(side, claim, trigger) => void handleOpenSourcePreview({
                              filename: side.source, passageId: claim.passage_id, revisionId: side.revision_id,
                              quote: claim.quote, page: claim.page, trigger,
                            })}
                          />
                        ) : <div className="markdown-body" dangerouslySetInnerHTML={{ __html: parseMarkdown(msg.text) }} />}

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
                        {msg.sender === 'bot' && !msg.comparison && msg.source_context && msg.source_context.length > 0 && (
                          <div className="message-sources">
                            <span style={{ fontSize: '11px', fontWeight: '600', color: 'var(--text-muted)', marginTop: '4px' }}>
                              RETRIEVED SOURCE EVIDENCE
                            </span>
                            {uniqueSourceChunks(msg.source_context).map((src, i) => (
                                <div className="source-badge-row" key={i}>
                                  <div className="source-badge-info">
                                    <FileText size={12} style={{ color: 'var(--accent-color)' }} />
                                    <span style={{ fontWeight: '600' }}>
                                      {src.source}
                                      {src.metadata.revision_id && ` · ${src.metadata.revision_id.slice(0, 8)}`}
                                    </span>
                                    <span style={{ color: 'var(--text-muted)', fontSize: '10px', maxWidth: '200px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                                      {src.metadata.page && `Page ${src.metadata.page} · `}
                                      {src.metadata.Header_1 || 'General Section'}
                                    </span>
                                  </div>
                                  <button 
                                    className="source-badge-btn"
                                    aria-label={`View source ${src.source}`}
                                    onClick={(event) => void handleOpenSourcePreview({
                                      storedPath: src.metadata.stored_path, filename: src.source,
                                      quote: src.content, passageId: src.metadata.passage_id, trigger: event.currentTarget,
                                    })}
                                  >
                                    <Eye size={12} />
                                    <span>View</span>
                                  </button>
                                </div>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  ))}

                  {chatLoading && (
                    <div className="chat-message bot">
                      <span className="message-sender-lbl">Contexta AI (Agent)</span>
                      <div className="message-bubble chat-pending" role="status">
                        <Loader2 size={14} className="loader-spinner" aria-hidden="true" />
                        {comparisonMode ? 'Comparing revisions…' : 'Finding an answer…'}
                      </div>
                    </div>
                  )}
                  
                  <div ref={chatEndRef} />
                </div>

                {/* Input box */}
                <div className="comparison-controls">
                  <div className="comparison-actions">
                    <button
                      ref={comparisonToggleRef}
                      type="button"
                      className="comparison-toggle"
                      aria-expanded={comparisonMode && revisionPickerOpen}
                      aria-controls={comparisonMode && revisionPickerOpen ? 'revision-picker' : undefined}
                      disabled={chatLoading}
                      onClick={() => comparisonMode && revisionPickerOpen ? setRevisionPickerOpen(false) : openRevisionPicker()}
                    >
                      <FileText size={14} aria-hidden="true" />
                      {!comparisonMode ? 'Compare revisions' : revisionPickerOpen ? 'Hide revision picker' : 'Edit revisions'}
                    </button>
                    {comparisonMode && (
                      <button type="button" className="comparison-toggle" disabled={chatLoading} onClick={() => {
                        setComparisonMode(false)
                        comparisonToggleRef.current?.focus()
                      }}>Exit comparison</button>
                    )}
                  </div>
                  {comparisonMode && revisionPickerOpen && (
                    <fieldset id="revision-picker" className="revision-picker" disabled={chatLoading}>
                      <legend className="visually-hidden">Revisions to compare</legend>
                      {revisions.length < 2 ? (
                        <p role="status">
                          {filesStatus === 'loading' ? 'Loading indexed revisions…' : filesStatus === 'error'
                            ? 'Could not load indexed revisions.' : 'Index two revisions to compare them.'}
                          {filesStatus === 'error' && <button className="comparison-toggle" type="button" onClick={() => void fetchData()}>Reload revisions</button>}
                        </p>
                      ) : (
                        <div className="revision-fields">
                          {revisionPair.map((id, index) => (
                            <label key={index}>
                              Revision {index + 1}
                              <select
                                ref={index === 0 ? revisionPickerRef : undefined}
                                name={`revision-${index + 1}`}
                                value={revisions.some(file => file.revision_id === id) ? id : ''}
                                onChange={(event) => {
                                  const updated: [string, string] = [...revisionPair]
                                  updated[index] = event.currentTarget.value
                                  setRevisionPair(updated)
                                }}
                              >
                                <option value="">Choose a revision…</option>
                                {revisions.map(file => (
                                  <option key={file.revision_id} value={file.revision_id!} disabled={file.revision_id === revisionPair[1 - index]}>
                                    {file.filename} · {file.revision_id!.slice(0, 8)}
                                  </option>
                                ))}
                              </select>
                            </label>
                          ))}
                        </div>
                      )}
                    </fieldset>
                  )}
                </div>
                <form className="chat-input-bar-container" onSubmit={(event) => {
                  event.preventDefault()
                  void handleChatSubmit()
                }}>
                  <input 
                    type="text" 
                    id="chat-question"
                    name="question"
                    autoComplete="off"
                    aria-label={comparisonMode ? 'Comparison question' : 'Question'}
                    placeholder={comparisonMode ? 'What changed?' : 'Ask Anything…'}
                    className="chat-input-field"
                    style={{ paddingLeft: '20px' }}
                    value={chatInput}
                    onChange={(e) => setChatInput(e.target.value)}
                    disabled={chatLoading}
                  />

                  <button 
                    className="chat-send-btn" 
                    type="submit"
                    aria-label={comparisonMode ? 'Ask comparison question' : 'Send question'}
                    disabled={chatLoading || (comparisonMode && !pairReady)}
                  >
                    {chatLoading ? <Loader2 size={16} className="loader-spinner" /> : <Send size={16} />}
                  </button>
                </form>
              </div>

            </div>
          )}

          {/* ==================== 3. DATA MANAGEMENT VIEW ==================== */}
          {activeTab === 'datamgmt' && (
            <div className="data-mgmt-layout">
              
              {/* Left Column: Data connectors + Table */}
              <div className="data-mgmt-main">
                        {/* Upload Banner */}
                <button type="button" className="glass-card connector-card connector-upload" aria-label="Upload file"
                  style={{ display: 'flex', justifyContent: 'space-between', padding: '16px 24px', cursor: 'pointer', marginBottom: '8px' }} 
                  onClick={() => openFilePicker('datamgmt')}
                >
                  <span style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
                    <span className="doc-icon-wrapper" style={{ background: 'rgba(247, 112, 98, 0.15)' }}>
                      <UploadCloud size={20} style={{ color: 'var(--accent-color)' }} aria-hidden="true" />
                    </span>
                    <span>
                      <span style={{ display: 'block', fontSize: '15px', fontWeight: '600' }}>Index New Document</span>
                      <span style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>Upload a PDF, TXT, or MD file</span>
                    </span>
                  </span>
                  <span className="nav-item active connector-upload-action">Upload File</span>
                </button>

                {uploadSource === 'datamgmt' && uploadProgress !== null && (
                  <div className="glass-card" style={{ padding: '14px 24px', marginBottom: '12px' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
                      <span role="status" style={{ fontSize: '12px', fontWeight: '600', color: 'var(--text-primary)' }}>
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
                    <span role="alert" style={{ fontSize: '12px', color: '#d50000', fontWeight: '500' }}>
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
                                <button type="button" className="file-select-btn" aria-label={`Inspect ${file.filename}`} onClick={(event) => {
                                  event.stopPropagation()
                                  setSelectedFile(file)
                                }}>
                                  <FileText size={14} style={{ color: 'var(--accent-color)' }} aria-hidden="true" />
                                  <span style={{ fontWeight: '500', color: 'var(--text-primary)', maxWidth: '180px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                                    {file.filename}
                                  </span>
                                </button>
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
                        {selectedFile.revision_id && (
                          <div className="detail-meta-item">
                            <span className="detail-meta-label">Revision</span>
                            <span className="detail-meta-val" title={selectedFile.revision_id}>{selectedFile.revision_id.slice(0, 8)}</span>
                          </div>
                        )}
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
                      onClick={(event) => {
                        setActiveTab('chat')
                        void handleOpenSourcePreview({
                          storedPath: selectedFile.stored_path, filename: selectedFile.filename, trigger: event.currentTarget,
                        })
                      }}
                    >
                      <Eye size={16} />
                      <span>Open in Source Preview</span>
                    </button>
                    {selectedFile.document_id && (
                      <button className="nav-item" onClick={() => openFilePicker('datamgmt', selectedFile.document_id)}>
                        <UploadCloud size={16} />
                        Upload New Revision
                      </button>
                    )}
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
