'use client';

import { useState } from 'react';
import axios from 'axios';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
const ACCENT = '#2563eb';
const BORDER = '#e5e7eb';
const TEXT = '#111827';
const TEXT_SEC = '#6b7280';

interface Message {
  type: 'user' | 'bot';
  text: string;
  data?: any;
}

export default function CricbotTab() {
  const [query, setQuery] = useState('');
  const [messages, setMessages] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);

  const suggestions = ['Virat Kohli stats', 'CSK team stats', 'Top scorers 2024', 'Bumrah bowling', 'Rohit Sharma H2H'];

  const parseMarkdownResponse = (markdown: string) => {
    const lines = markdown.split('\n');
    const result: any = {};
    let currentSection = '';
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (line.includes('\u{1F3CF}') && line.includes('Batting')) { currentSection = 'batting'; result.battingRaw = []; }
      else if (line.includes('\u{1F3AF}') && line.includes('Bowling')) { currentSection = 'bowling'; result.bowlingRaw = []; }
      else if (line.startsWith('|') && line.includes('---')) { continue; }
      else if (line.startsWith('|') && line) {
        const cells = line.split('|').map(cell => cell.trim()).filter(cell => cell);
        if (currentSection === 'batting' && cells.length > 0) { result.battingRaw?.push(cells); }
        else if (currentSection === 'bowling' && cells.length > 0) { result.bowlingRaw?.push(cells); }
      }
    }
    return { rawResponse: markdown, ...result };
  };

  const handleSendQuery = async (e: React.FormEvent | null, customQuery?: string) => {
    if (e) e.preventDefault();
    const searchQuery = customQuery || query;
    if (!searchQuery.trim()) return;
    setMessages(prev => [...prev, { type: 'user', text: searchQuery }]);
    setQuery('');
    setLoading(true);
    try {
      const res = await axios.post(`${API_BASE}/api/chat`, { query: searchQuery });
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
    } finally { setLoading(false); }
  };

  return (
    <div style={{ padding: '20px', maxWidth: '720px', margin: '0 auto', height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div style={{ flex: 1, overflowY: 'auto', marginBottom: '16px' }}>
        {messages.length === 0 && (
          <div style={{ paddingTop: '48px' }}>
            <h2 style={{ fontSize: '18px', fontWeight: '600', color: TEXT, marginBottom: '6px' }}>Ask me anything about IPL</h2>
            <p style={{ fontSize: '14px', color: TEXT_SEC, marginBottom: '28px' }}>Player stats, team performance, or cricket records</p>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
              {suggestions.map((sug, idx) => (
                <button key={idx} onClick={() => handleSendQuery(null, sug)}
                  style={{ padding: '8px 16px', backgroundColor: '#fff', border: `1px solid ${BORDER}`, borderRadius: '20px', fontSize: '13px', fontWeight: '500', color: TEXT, cursor: 'pointer' }}
                  onMouseOver={(e) => { e.currentTarget.style.borderColor = ACCENT; e.currentTarget.style.color = ACCENT; }}
                  onMouseOut={(e) => { e.currentTarget.style.borderColor = BORDER; e.currentTarget.style.color = TEXT; }}
                >{sug}</button>
              ))}
            </div>
          </div>
        )}

        {messages.map((msg, idx) => (
          <div key={idx} style={{ marginBottom: '20px' }}>
            {msg.type === 'user' ? (
              <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
                <div style={{ backgroundColor: '#f3f4f6', color: TEXT, padding: '10px 16px', borderRadius: '16px', maxWidth: '75%', fontSize: '14px', fontWeight: '500' }}>{msg.text}</div>
              </div>
            ) : (
              <div style={{ paddingTop: '8px' }}>
                {msg.data && msg.data.battingRaw && msg.data.battingRaw.length > 0 && (
                  <div style={{ marginBottom: '28px' }}>
                    <div style={{ fontSize: '12px', fontWeight: '600', color: TEXT_SEC, textTransform: 'uppercase', letterSpacing: '0.5px', marginBottom: '10px', paddingBottom: '8px', borderBottom: `1px solid ${BORDER}` }}>Batting Statistics</div>
                    <table style={{ width: '100%', fontSize: '13px', borderCollapse: 'collapse' }}>
                      <tbody>
                        {msg.data.battingRaw.map((row: string[], rowIdx: number) => (
                          <tr key={rowIdx} style={{ borderBottom: `1px solid ${BORDER}` }}>
                            {row.map((cell: string, cellIdx: number) => (
                              <td key={cellIdx} style={{ padding: '10px 12px', textAlign: cellIdx === 0 ? 'left' : 'right', fontWeight: rowIdx === 0 ? '600' : '400', color: rowIdx === 0 ? TEXT_SEC : TEXT, fontSize: rowIdx === 0 ? '11px' : '13px' }}>{cell}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                {msg.data && msg.data.bowlingRaw && msg.data.bowlingRaw.length > 0 && (
                  <div style={{ marginBottom: '28px' }}>
                    <div style={{ fontSize: '12px', fontWeight: '600', color: TEXT_SEC, textTransform: 'uppercase', letterSpacing: '0.5px', marginBottom: '10px', paddingBottom: '8px', borderBottom: `1px solid ${BORDER}` }}>Bowling Statistics</div>
                    <table style={{ width: '100%', fontSize: '13px', borderCollapse: 'collapse' }}>
                      <tbody>
                        {msg.data.bowlingRaw.map((row: string[], rowIdx: number) => (
                          <tr key={rowIdx} style={{ borderBottom: `1px solid ${BORDER}` }}>
                            {row.map((cell: string, cellIdx: number) => (
                              <td key={cellIdx} style={{ padding: '10px 12px', textAlign: cellIdx === 0 ? 'left' : 'right', fontWeight: rowIdx === 0 ? '600' : '400', color: rowIdx === 0 ? TEXT_SEC : TEXT, fontSize: rowIdx === 0 ? '11px' : '13px' }}>{cell}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                {(!msg.data || (!msg.data.battingRaw && !msg.data.bowlingRaw)) && (
                  <div style={{ fontSize: '14px', color: TEXT, lineHeight: '1.6' }}>{msg.text}</div>
                )}
              </div>
            )}
          </div>
        ))}

        {loading && <div style={{ fontSize: '14px', color: TEXT_SEC, padding: '8px 0' }}>Analyzing...</div>}
      </div>

      <form onSubmit={handleSendQuery} style={{ display: 'flex', gap: '8px', padding: '12px 0', borderTop: `1px solid ${BORDER}` }}>
        <input type="text" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Ask about a player or team..." disabled={loading}
          style={{ flex: 1, padding: '10px 14px', border: `1px solid ${BORDER}`, borderRadius: '8px', fontSize: '14px', outline: 'none', fontFamily: 'inherit', color: TEXT, backgroundColor: '#fff' }}
          onFocus={(e) => (e.target.style.borderColor = ACCENT)} onBlur={(e) => (e.target.style.borderColor = BORDER)} />
        <button type="submit" disabled={loading || !query.trim()}
          style={{ padding: '10px 20px', backgroundColor: loading || !query.trim() ? '#e5e7eb' : ACCENT, color: loading || !query.trim() ? '#9ca3af' : 'white', border: 'none', borderRadius: '8px', fontSize: '14px', fontWeight: '600', cursor: loading || !query.trim() ? 'not-allowed' : 'pointer' }}>Send</button>
      </form>
    </div>
  );
}
