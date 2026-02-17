'use client';

import { useState, useCallback, useRef, useEffect } from 'react';
import axios from 'axios';
import ProfilesTab from './components/ProfilesTab';
import H2HTab from './components/H2HTab';
import FormTab from './components/FormTab';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

interface Message {
  type: 'user' | 'bot';
  text: string;
  data?: any;
}

interface Highlights {
  top_scorer: { name: string; runs: number };
  top_bowler: { name: string; wickets: number };
  most_sixes: { name: string; count: number };
  best_strike_rate: { name: string; sr: number };
  last_season: { season: string; winner: string };
  most_titles: { team: string; count: number };
  total_matches: number;
  total_seasons: number;
}

export default function Home() {
  const [activeTab, setActiveTab] = useState('cricbot');
  const [tabHistory, setTabHistory] = useState<string[]>([]);

  /* Cricbot state — lives here so the search bar is always at top */
  const [query, setQuery] = useState('');
  const [messages, setMessages] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);
  const chatTopRef = useRef<HTMLDivElement>(null);
  const [highlights, setHighlights] = useState<Highlights | null>(null);

  const ACCENT = '#2563eb';
  const BORDER = '#e5e7eb';
  const TEXT = '#111827';
  const TEXT_SEC = '#6b7280';



  /* Fetch highlights on mount */
  useEffect(() => {
    axios.get(`${API_BASE}/api/highlights`).then(res => {
      if (res.data?.success) setHighlights(res.data);
    }).catch(() => {});
  }, []);

  const switchTab = useCallback((key: string) => {
    if (key === activeTab) return;          // no-op if already there
    setTabHistory(prev => [...prev, activeTab]);
    setActiveTab(key);
  }, [activeTab]);

  const goBack = useCallback(() => {
    if (tabHistory.length > 0) {
      const prev = tabHistory[tabHistory.length - 1];
      setTabHistory(h => h.slice(0, -1));
      setActiveTab(prev);
    } else if (activeTab !== 'cricbot') {
      setActiveTab('cricbot');
    }
  }, [tabHistory, activeTab]);

  const goHome = useCallback(() => {
    setActiveTab('cricbot');
    setTabHistory([]);
    setMessages([]);
    setQuery('');
  }, []);

  /* ── Cricbot query handler ── */
  const parseMarkdownResponse = (markdown: string) => {
    const lines = markdown.split('\n');
    const result: any = { rawResponse: markdown };
    let currentSection = '';
    const generalRows: string[][] = [];
    const titleLines: string[] = [];
    let hasGeneral = false;
    let lastWasSeparator = false;
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line) continue;
      // Extract player name from bold header like **🏏 V Kohli** or **Player Name**
      if (!result.playerName && line.startsWith('**') && line.endsWith('**') && !line.includes('Batting') && !line.includes('Bowling')) {
        result.playerName = line.replace(/\*\*/g, '').replace(/[\u{1F3CF}\u{1F3B3}\u{1F3AF}\u2694\u{FE0F}]/gu, '').trim();
        continue;
      }
      // Capture title/header lines that contain bold markers or start with emojis (e.g., 🏅 **IPL Rankings**)
      if (line.includes('**') && !line.startsWith('|') && !line.includes('Batting') && !line.includes('Bowling') && !result.playerName?.length) {
        titleLines.push(line.replace(/\*\*/g, '').replace(/\*/g, '').trim());
        continue;
      }
      if (line.includes('\u{1F3CF}') && line.includes('Batting')) { currentSection = 'batting'; result.battingRaw = []; lastWasSeparator = false; }
      else if ((line.includes('\u{1F3B3}') || line.includes('\u{1F3AF}')) && line.includes('Bowling')) { currentSection = 'bowling'; result.bowlingRaw = []; lastWasSeparator = false; }
      else if (line.startsWith('|') && line.includes('---')) { lastWasSeparator = true; continue; }
      else if (line.startsWith('|') && line) {
        const cells = line.split('|').map(cell => cell.trim()).filter(cell => cell);
        if (cells.length > 0) {
          if (currentSection === 'batting') {
            // If last line was a separator, this is a header of a continuation table — mark it as header row
            if (lastWasSeparator && result.battingRaw.length > 0) {
              result.battingRaw.push(['__HEADER__', ...cells]);
            } else {
              result.battingRaw.push(cells);
            }
          } else if (currentSection === 'bowling') {
            if (lastWasSeparator && result.bowlingRaw.length > 0) {
              result.bowlingRaw.push(['__HEADER__', ...cells]);
            } else {
              result.bowlingRaw.push(cells);
            }
          } else {
            generalRows.push(cells); hasGeneral = true;
          }
        }
        lastWasSeparator = false;
      } else {
        lastWasSeparator = false;
      }
    }
    if (hasGeneral) result.generalRaw = generalRows;
    if (titleLines.length > 0) result.titleLines = titleLines;
    return result;
  };

  const handleSendQuery = async (e: React.FormEvent | null, customQuery?: string) => {
    if (e) e.preventDefault();
    const searchQuery = customQuery || query;
    if (!searchQuery.trim()) return;

    /* auto-switch to cricbot tab so results are visible */
    if (activeTab !== 'cricbot') {
      setTabHistory(prev => [...prev, activeTab]);
      setActiveTab('cricbot');
    }

    setMessages(prev => [...prev, { type: 'user', text: searchQuery }]);
    setQuery('');
    setLoading(true);
    try {
      const res = await axios.post(`${API_BASE}/api/chat`, { query: searchQuery }, { timeout: 60000 });
      const data = res.data;
      if (data.success && data.response) {
        const parsedData = parseMarkdownResponse(data.response);
        setMessages(prev => [...prev, { type: 'bot', text: 'Cricket Statistics', data: parsedData }]);
      } else {
        setMessages(prev => [...prev, { type: 'bot', text: data.error || 'Could not process query' }]);
      }
    } catch (error: unknown) {
      const err = error as any;
      const errorMsg = err.response?.data?.detail || err.message || 'Connection error.';
      setMessages(prev => [...prev, { type: 'bot', text: 'Error: ' + errorMsg }]);
    } finally {
      setLoading(false);
      setTimeout(() => chatTopRef.current?.scrollIntoView({ behavior: 'smooth' }), 100);
    }
  };

  /* Modern SVG icons for bottom nav */
  const TabIcon = ({ tabKey, active }: { tabKey: string; active: boolean }) => {
    const color = active ? ACCENT : TEXT_SEC;
    const sw = active ? '2.2' : '1.8';
    switch (tabKey) {
      case 'cricbot': return <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth={sw} strokeLinecap="round" strokeLinejoin="round"><path d="M21 15a2 2 0 01-2 2H7l-4 4V5a2 2 0 012-2h14a2 2 0 012 2z"/><path d="M8 10h.01M12 10h.01M16 10h.01"/></svg>;
      case 'profiles': return <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth={sw} strokeLinecap="round" strokeLinejoin="round"><path d="M20 21v-2a4 4 0 00-4-4H8a4 4 0 00-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>;
      case 'h2h': return <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth={sw} strokeLinecap="round" strokeLinejoin="round"><path d="M16 3h5v5M4 20L21 3M21 16v5h-5M15 15l6 6M4 4l5 5"/></svg>;
      case 'form': return <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth={sw} strokeLinecap="round" strokeLinejoin="round"><path d="M18 20V10M12 20V4M6 20v-6"/></svg>;
      default: return null;
    }
  };

  const tabs = [
    { key: 'cricbot', label: 'Cricbot' },
    { key: 'profiles', label: 'Profiles' },
    { key: 'h2h', label: 'H2H' },
    { key: 'form', label: 'Form' }
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100vh', backgroundColor: '#ffffff' }}>

      {/* ── Header ── */}
      <div style={{
        backgroundColor: '#ffffff',
        borderBottom: `1px solid ${BORDER}`,
        padding: '18px 16px',
        flexShrink: 0
      }}>
        {/* Top row: back button + title */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          {(activeTab !== 'cricbot' || tabHistory.length > 0) && (
            <button onClick={goBack} style={{
              border: `1.5px solid ${BORDER}`, backgroundColor: '#f9fafb', cursor: 'pointer',
              fontSize: '14px', color: TEXT, padding: '6px 10px', borderRadius: '6px',
              display: 'flex', alignItems: 'center', fontWeight: '500', letterSpacing: '0.3px'
            }}
              onMouseOver={(e) => { e.currentTarget.style.backgroundColor = '#f3f4f6'; e.currentTarget.style.borderColor = '#d1d5db'; }}
              onMouseOut={(e) => { e.currentTarget.style.backgroundColor = '#f9fafb'; e.currentTarget.style.borderColor = BORDER; }}
            >← Back</button>
          )}
          <div onClick={goHome} style={{ flex: 1, textAlign: 'left', padding: 0, cursor: 'pointer' }}>
            <h1 style={{
              margin: 0, fontSize: '38px', fontWeight: '800', color: TEXT,
              letterSpacing: '-0.5px', lineHeight: 1.1
            }}>
              Statsman
            </h1>
          </div>
          <button onClick={goHome} title="Home" style={{
            border: `1.5px solid ${BORDER}`, backgroundColor: '#f9fafb', cursor: 'pointer',
            color: TEXT_SEC, padding: '7px', borderRadius: '8px', display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0
          }}
            onMouseOver={(e) => { e.currentTarget.style.backgroundColor = '#f3f4f6'; e.currentTarget.style.borderColor = '#d1d5db'; e.currentTarget.style.color = TEXT; }}
            onMouseOut={(e) => { e.currentTarget.style.backgroundColor = '#f9fafb'; e.currentTarget.style.borderColor = BORDER; e.currentTarget.style.color = TEXT_SEC; }}
          >
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M3 12l2-2m0 0l7-7 7 7M5 10v10a1 1 0 001 1h3m10-11l2 2m-2-2v10a1 1 0 01-1 1h-3m-4 0a1 1 0 01-1-1v-4a1 1 0 011-1h2a1 1 0 011 1v4a1 1 0 01-1 1h-2z"/></svg>
          </button>
        </div>

      </div>

      {/* ── Chatbot Search — hero section ── */}
      {activeTab === 'cricbot' && (
        <div style={{ backgroundColor: '#f9fafb', borderBottom: `1px solid ${BORDER}`, padding: '28px 16px', flexShrink: 0 }}>
          <div style={{ maxWidth: '720px', margin: '0 auto' }}>
            <p style={{ fontSize: '15px', color: TEXT_SEC, fontWeight: '500', marginBottom: '10px' }}>AI-powered cricket intelligence — ask anything</p>
            <form onSubmit={handleSendQuery} style={{ display: 'flex', gap: '8px' }}>
              <input
                type="text" value={query} onChange={(e) => setQuery(e.target.value)}
                placeholder="e.g. Most sixes in IPL, Kohli vs Bumrah, CSK win %..."
                disabled={loading}
                style={{
                  flex: 1, padding: '12px 16px', border: `2px solid ${TEXT}`,
                  borderRadius: '10px', fontSize: '15px', outline: 'none',
                  fontFamily: 'inherit', color: TEXT, backgroundColor: '#ffffff'
                }}
                onFocus={(e) => { e.target.style.borderColor = ACCENT; e.target.style.boxShadow = `0 0 0 3px rgba(37,99,235,0.1)`; }}
                onBlur={(e) => { e.target.style.borderColor = TEXT; e.target.style.boxShadow = 'none'; }}
              />
              <button type="submit" disabled={loading || !query.trim()} style={{
                padding: '12px 24px',
                backgroundColor: '#ffffff',
                color: loading || !query.trim() ? '#9ca3af' : TEXT,
                border: `2px solid ${loading || !query.trim() ? '#d1d5db' : TEXT}`,
                borderRadius: '10px', fontSize: '15px',
                fontWeight: '600', cursor: loading || !query.trim() ? 'not-allowed' : 'pointer'
              }}>Send</button>
            </form>
          </div>
        </div>
      )}

      {/* ── Main Content ── */}
      <div style={{
        flex: 1, overflowY: 'auto', overflowX: 'hidden',
        backgroundColor: '#ffffff', paddingBottom: '72px'
      }}>
        {activeTab === 'cricbot' && (
          <div style={{ padding: '16px', maxWidth: '720px', margin: '0 auto' }}>
            {/* Rich landing page (only when no messages) */}
            {messages.length === 0 && (
              <div style={{ paddingTop: '8px' }}>

                {/* IPL Records — real data */}
                {highlights && (
                  <div style={{ marginBottom: '20px' }}>
                    <p style={{ fontSize: '11px', color: TEXT_SEC, marginBottom: '8px', fontWeight: '600', textTransform: 'uppercase', letterSpacing: '0.5px' }}>IPL Records</p>
                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '6px' }}>
                      {[
                        { label: 'Top Scorer', value: `${highlights.top_scorer.runs.toLocaleString()}`, name: highlights.top_scorer.name, query: `${highlights.top_scorer.name} batting stats` },
                        { label: 'Top Bowler', value: `${highlights.top_bowler.wickets} wkts`, name: highlights.top_bowler.name, query: `${highlights.top_bowler.name} bowling stats` },
                        { label: 'Most Sixes', value: `${highlights.most_sixes.count}`, name: highlights.most_sixes.name, query: `${highlights.most_sixes.name} stats` },
                        { label: `${highlights.last_season.season}`, value: highlights.last_season.winner, name: '', query: `${highlights.last_season.winner} team stats` },
                        { label: 'Most Titles', value: `${highlights.most_titles.count}`, name: highlights.most_titles.team, query: `${highlights.most_titles.team} team stats` },
                      ].map((card, i) => (
                        <button key={i} onClick={() => handleSendQuery(null, card.query)} style={{
                          padding: '10px', backgroundColor: '#f9fafb', border: `1px solid ${BORDER}`,
                          borderRadius: '8px', cursor: 'pointer', textAlign: 'left',
                          display: 'flex', flexDirection: 'column', gap: '2px', transition: 'border-color 0.15s'
                        }}
                          onMouseOver={(e) => e.currentTarget.style.borderColor = ACCENT}
                          onMouseOut={(e) => e.currentTarget.style.borderColor = BORDER}
                        >
                          <span style={{ fontSize: '10px', color: TEXT_SEC, fontWeight: '500' }}>{card.label}</span>
                          <span style={{ fontSize: '13px', fontWeight: '700', color: TEXT, lineHeight: 1.2 }}>{card.value}</span>
                          {card.name && <span style={{ fontSize: '11px', color: ACCENT, fontWeight: '500', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: '100%' }}>{card.name}</span>}
                        </button>
                      ))}
                    </div>
                  </div>
                )}



                {/* Popular Queries */}
                <div style={{ marginBottom: '24px' }}>
                  <p style={{ fontSize: '13px', color: TEXT_SEC, marginBottom: '10px', fontWeight: '600', textTransform: 'uppercase', letterSpacing: '0.5px' }}>Popular Queries</p>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                    {[
                      'Top 10 run scorers in IPL history',
                      'Best bowling figures in a single match',
                      'Most sixes by a player',
                      'Virat Kohli vs Jasprit Bumrah',
                      'CSK win percentage across seasons',
                    ].map((text, i) => (
                      <button key={i} onClick={() => handleSendQuery(null, text)} style={{
                        display: 'flex', alignItems: 'center',
                        padding: '12px 14px', backgroundColor: '#fff', border: `1px solid ${BORDER}`,
                        borderRadius: '10px', fontSize: '13px', fontWeight: '500',
                        color: TEXT, cursor: 'pointer', textAlign: 'left', width: '100%',
                        transition: 'border-color 0.15s, background-color 0.15s'
                      }}
                        onMouseOver={(e) => { e.currentTarget.style.borderColor = ACCENT; e.currentTarget.style.backgroundColor = '#f9fafb'; }}
                        onMouseOut={(e) => { e.currentTarget.style.borderColor = BORDER; e.currentTarget.style.backgroundColor = '#fff'; }}
                      >
                        <span>{text}</span>
                      </button>
                    ))}
                  </div>
                </div>


              </div>
            )}

            {/* Chat messages — newest first */}
            <div ref={chatTopRef} />
            {loading && <div style={{ fontSize: '14px', color: TEXT_SEC, padding: '8px 0' }}>Analyzing...</div>}
            {[...messages].reverse().map((msg, idx) => (
              <div key={idx} style={{ marginBottom: '20px' }}>
                {msg.type === 'user' ? (
                  <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                    <div style={{ backgroundColor: '#f3f4f6', color: TEXT, padding: '10px 16px', borderRadius: '16px', maxWidth: '75%', fontSize: '14px', fontWeight: '500' }}>{msg.text}</div>
                  </div>
                ) : (
                  <div style={{ paddingTop: '8px', maxWidth: '100%', overflow: 'hidden' }}>
                    {msg.data?.playerName && (msg.data?.battingRaw?.length > 0 || msg.data?.bowlingRaw?.length > 0) && (
                      <div style={{ fontSize: '18px', fontWeight: '700', color: TEXT, marginBottom: '16px' }}>{msg.data.playerName}</div>
                    )}
                    {msg.data?.battingRaw?.length > 0 && (
                      <div style={{ marginBottom: '32px' }}>
                        <div style={{ fontSize: '13px', fontWeight: '700', color: TEXT, textTransform: 'uppercase', letterSpacing: '0.5px', marginBottom: '12px', paddingBottom: '8px', borderBottom: `2px solid ${BORDER}` }}>Batting Statistics</div>
                        <div style={{ overflowX: 'auto', WebkitOverflowScrolling: 'touch' }}>
                        <table style={{ width: '100%', fontSize: '12px', borderCollapse: 'collapse', minWidth: '360px' }}>
                          {msg.data.battingRaw.length > 0 && (
                            <thead>
                              <tr style={{ borderBottom: `2px solid ${BORDER}`, backgroundColor: '#f9fafb' }}>
                                {msg.data.battingRaw[0].map((cell: string, cellIdx: number) => (
                                  <th key={cellIdx} style={{ padding: '8px 6px', textAlign: cellIdx === 0 ? 'left' : 'right', fontWeight: '700', color: TEXT, fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.3px', whiteSpace: 'nowrap' }}>{cell}</th>
                                ))}
                              </tr>
                            </thead>
                          )}
                          <tbody>
                            {msg.data.battingRaw.slice(1).map((row: string[], rowIdx: number) => {
                              const isHeader = row[0] === '__HEADER__';
                              const cells = isHeader ? row.slice(1) : row;
                              return (
                              <tr key={rowIdx} style={{ borderBottom: isHeader ? `2px solid ${BORDER}` : `1px solid ${BORDER}`, backgroundColor: isHeader ? '#f9fafb' : 'transparent' }}>
                                {cells.map((cell: string, cellIdx: number) => (
                                  isHeader ?
                                  <th key={cellIdx} style={{ padding: '8px 6px', textAlign: cellIdx === 0 ? 'left' : 'right', fontWeight: '700', color: TEXT, fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.3px', whiteSpace: 'nowrap' }}>{cell}</th> :
                                  <td key={cellIdx} style={{ padding: '8px 6px', textAlign: cellIdx === 0 ? 'left' : 'right', fontWeight: '400', color: TEXT, fontSize: '12px', whiteSpace: 'nowrap' }}>{cell}</td>
                                ))}
                              </tr>
                              );
                            })}
                          </tbody>
                        </table>
                        </div>
                      </div>
                    )}
                    {msg.data?.bowlingRaw?.length > 0 && (
                      <div style={{ marginBottom: '32px', marginTop: msg.data?.battingRaw?.length > 0 ? '16px' : '0', paddingTop: msg.data?.battingRaw?.length > 0 ? '16px' : '0', borderTop: msg.data?.battingRaw?.length > 0 ? `1px solid ${BORDER}` : 'none' }}>
                        <div style={{ fontSize: '13px', fontWeight: '700', color: TEXT, textTransform: 'uppercase', letterSpacing: '0.5px', marginBottom: '12px', paddingBottom: '8px', borderBottom: `2px solid ${BORDER}` }}>Bowling Statistics</div>
                        <div style={{ overflowX: 'auto', WebkitOverflowScrolling: 'touch' }}>
                        <table style={{ width: '100%', fontSize: '12px', borderCollapse: 'collapse', minWidth: '360px' }}>
                          {msg.data.bowlingRaw.length > 0 && (
                            <thead>
                              <tr style={{ borderBottom: `2px solid ${BORDER}`, backgroundColor: '#f9fafb' }}>
                                {msg.data.bowlingRaw[0].map((cell: string, cellIdx: number) => (
                                  <th key={cellIdx} style={{ padding: '8px 6px', textAlign: cellIdx === 0 ? 'left' : 'right', fontWeight: '700', color: TEXT, fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.3px', whiteSpace: 'nowrap' }}>{cell}</th>
                                ))}
                              </tr>
                            </thead>
                          )}
                          <tbody>
                            {msg.data.bowlingRaw.slice(1).map((row: string[], rowIdx: number) => {
                              const isHeader = row[0] === '__HEADER__';
                              const cells = isHeader ? row.slice(1) : row;
                              return (
                              <tr key={rowIdx} style={{ borderBottom: isHeader ? `2px solid ${BORDER}` : `1px solid ${BORDER}`, backgroundColor: isHeader ? '#f9fafb' : 'transparent' }}>
                                {cells.map((cell: string, cellIdx: number) => (
                                  isHeader ?
                                  <th key={cellIdx} style={{ padding: '8px 6px', textAlign: cellIdx === 0 ? 'left' : 'right', fontWeight: '700', color: TEXT, fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.3px', whiteSpace: 'nowrap' }}>{cell}</th> :
                                  <td key={cellIdx} style={{ padding: '8px 6px', textAlign: cellIdx === 0 ? 'left' : 'right', fontWeight: '400', color: TEXT, fontSize: '12px', whiteSpace: 'nowrap' }}>{cell}</td>
                                ))}
                              </tr>
                              );
                            })}
                          </tbody>
                        </table>
                        </div>
                      </div>
                    )}
                    {msg.data?.generalRaw?.length > 0 && (
                      <div style={{ marginBottom: '32px' }}>
                        {msg.data?.titleLines?.length > 0 && (
                          <div style={{ marginBottom: '12px' }}>
                            {msg.data.titleLines.map((title: string, idx: number) => (
                              <div key={idx} style={{ fontSize: idx === 0 ? '16px' : '13px', fontWeight: '700', color: TEXT, marginBottom: '4px' }}>{title}</div>
                            ))}
                          </div>
                        )}
                        <div style={{ overflowX: 'auto', WebkitOverflowScrolling: 'touch' }}>
                        <table style={{ width: '100%', fontSize: '12px', borderCollapse: 'collapse', minWidth: '280px' }}>
                          {msg.data.generalRaw.length > 0 && (
                            <thead>
                              <tr style={{ borderBottom: `2px solid ${BORDER}`, backgroundColor: '#f9fafb' }}>
                                {msg.data.generalRaw[0].map((cell: string, cellIdx: number) => (
                                  <th key={cellIdx} style={{ padding: '8px 6px', textAlign: cellIdx === 0 ? 'left' : 'right', fontWeight: '700', color: TEXT, fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.3px', whiteSpace: 'nowrap' }}>{cell}</th>
                                ))}
                              </tr>
                            </thead>
                          )}
                          <tbody>
                            {msg.data.generalRaw.slice(1).map((row: string[], rowIdx: number) => (
                              <tr key={rowIdx} style={{ borderBottom: `1px solid ${BORDER}` }}>
                                {row.map((cell: string, cellIdx: number) => (
                                  <td key={cellIdx} style={{ padding: '8px 6px', textAlign: cellIdx === 0 ? 'left' : 'right', fontWeight: '400', color: TEXT, fontSize: '12px', whiteSpace: 'nowrap' }}>{cell}</td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                        </div>
                      </div>
                    )}
                    {(!msg.data || (!msg.data.battingRaw && !msg.data.bowlingRaw && !msg.data.generalRaw)) && (
                      <div style={{ fontSize: '14px', color: TEXT, lineHeight: '1.6', whiteSpace: 'pre-wrap', wordBreak: 'break-word', overflowWrap: 'break-word' }}>
                        {msg.data?.titleLines?.length > 0 && (
                          <div style={{ marginBottom: '8px' }}>
                            {msg.data.titleLines.map((title: string, idx: number) => (
                              <div key={idx} style={{ fontWeight: '700', marginBottom: '4px' }}>{title}</div>
                            ))}
                          </div>
                        )}
                        {msg.data?.rawResponse || msg.text}
                      </div>
                    )}
                  </div>
                )}
              </div>
            ))}

          </div>
        )}
        {activeTab === 'profiles' && <ProfilesTab />}
        {activeTab === 'h2h' && <H2HTab />}
        {activeTab === 'form' && <FormTab />}
      </div>

      {/* ── Fixed Bottom Navigation ── */}
      <div style={{
        position: 'fixed', bottom: 0, left: 0, right: 0,
        backgroundColor: '#ffffff', borderTop: `1px solid ${BORDER}`,
        display: 'flex', height: '64px', zIndex: 1000
      }}>
        {tabs.map((tab) => (
          <button key={tab.key} onClick={() => switchTab(tab.key)}
            style={{
              flex: 1, border: 'none', backgroundColor: 'transparent',
              display: 'flex', flexDirection: 'column', alignItems: 'center',
              justifyContent: 'center', gap: '3px', cursor: 'pointer',
              color: activeTab === tab.key ? ACCENT : TEXT_SEC,
              transition: 'color 0.15s ease'
            }}
          >
            <TabIcon tabKey={tab.key} active={activeTab === tab.key} />
            <span style={{ fontSize: '11px', fontWeight: activeTab === tab.key ? '700' : '500', letterSpacing: '0.2px' }}>{tab.label}</span>
          </button>
        ))}
      </div>
    </div>
  );
}
