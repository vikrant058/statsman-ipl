'use client';

import { useState } from 'react';
import axios from 'axios';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
const ACCENT = '#2563eb';
const BORDER = '#e5e7eb';
const TEXT = '#111827';
const TEXT_SEC = '#6b7280';

export default function FormTab() {
  const [playerName, setPlayerName] = useState('');
  const [formData, setFormData] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const [searched, setSearched] = useState(false);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!playerName.trim()) return;
    setLoading(true);
    try {
      const res = await axios.get(`${API_BASE}/api/stats/player/${playerName}/form`);
      setFormData(res.data);
      setSearched(true);
    } catch (error: unknown) {
      alert('Player not found');
      setFormData(null);
    } finally { setLoading(false); }
  };

  const handleInputChange = async (value: string) => {
    setPlayerName(value);
    if (value.length > 1) {
      try {
        const res = await axios.get(`${API_BASE}/api/search/players`, { params: { q: value } });
        setSuggestions(res.data.results || []);
      } catch { setSuggestions([]); }
    } else { setSuggestions([]); }
  };

  const getFormStatus = (avg?: number) => {
    if (!avg) return { status: 'N/A', color: '#9ca3af' };
    if (avg > 40) return { status: 'Excellent', color: '#10b981' };
    if (avg > 25) return { status: 'Good', color: ACCENT };
    if (avg < 15) return { status: 'Poor', color: '#ef4444' };
    return { status: 'Average', color: '#f59e0b' };
  };

  const handleBack = () => { setFormData(null); setSearched(false); setPlayerName(''); };

  const inputStyle = {
    width: '100%', padding: '10px 12px', border: `1px solid ${BORDER}`, borderRadius: '6px',
    fontSize: '13px', boxSizing: 'border-box' as const, outline: 'none', fontFamily: 'inherit', color: TEXT, backgroundColor: '#fff'
  };

  if (searched && formData) {
    const isBowler = formData.is_bowler === true;
    const recentRunsArray = Object.values(formData.recent_runs || {}).map(v => Number(v));
    const recentWicketsArray = Object.values(formData.recent_wickets || {}).map(v => Number(v));
    const recentRunsConceded = Object.values(formData.recent_runs_conceded || {}).map(v => Number(v));
    const recentBalls = Object.values(formData.recent_balls || {}).map(v => Number(v));

    /* Batting form status */
    const formStatus = getFormStatus(formData.avg_recent);

    /* Bowling form status */
    const getBowlFormStatus = (avgW: number) => {
      if (!avgW) return { status: 'N/A', color: '#9ca3af' };
      if (avgW >= 2.5) return { status: 'Excellent', color: '#10b981' };
      if (avgW >= 1.5) return { status: 'Good', color: ACCENT };
      if (avgW < 0.8) return { status: 'Poor', color: '#ef4444' };
      return { status: 'Average', color: '#f59e0b' };
    };
    const bowlFormStatus = getBowlFormStatus(formData.avg_wickets);

    return (
      <div style={{ padding: '20px', maxWidth: '720px', margin: '0 auto' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '24px' }}>
        <div>
          <h2 style={{ fontSize: '20px', fontWeight: '700', margin: '0 0 4px 0', color: TEXT }}>{formData.player}</h2>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <span style={{ fontSize: '13px', color: TEXT_SEC }}>Form:</span>
            <span style={{ fontSize: '13px', fontWeight: '600', color: isBowler ? bowlFormStatus.color : formStatus.color }}>
              {isBowler ? bowlFormStatus.status : formStatus.status}
            </span>
            {isBowler && <span style={{ fontSize: '11px', backgroundColor: '#f3f4f6', padding: '2px 8px', borderRadius: '10px', color: TEXT_SEC, fontWeight: '500' }}>Bowler</span>}
          </div>
        </div>
          <button onClick={handleBack} style={{ padding: '6px 12px', backgroundColor: '#f3f4f6', border: 'none', borderRadius: '6px', fontSize: '12px', fontWeight: '500', color: TEXT_SEC, cursor: 'pointer', flexShrink: 0 }}>New Search</button>
        </div>

        {/* ── Bowling Section (shown first for bowlers, or if has bowling data) ── */}
        {recentWicketsArray.length > 0 && (
          <div style={{ marginBottom: '32px' }}>
            <div style={{ fontSize: '12px', fontWeight: '700', color: TEXT, textTransform: 'uppercase', letterSpacing: '0.5px', marginBottom: '14px', paddingBottom: '8px', borderBottom: `2px solid ${BORDER}` }}>
              Bowling — Last {recentWicketsArray.length} Innings
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '16px', marginBottom: '24px' }}>
              {[
                ['Avg Wickets', formData.avg_wickets],
                ['Economy', formData.economy_recent],
                ['Last Match', `${formData.last_match_wickets}w`],
              ].map(([label, val], i) => (
                <div key={i}>
                  <div style={{ fontSize: '11px', color: TEXT_SEC, fontWeight: '600', marginBottom: '4px' }}>{label}</div>
                  <div style={{ fontSize: '24px', fontWeight: '700', color: TEXT }}>{val}</div>
                </div>
              ))}
            </div>

            {/* Wickets bar chart */}
            <div style={{ display: 'flex', alignItems: 'flex-end', justifyContent: 'space-around', height: '150px', gap: '6px' }}>
              {recentWicketsArray.map((wkts, idx) => {
                const maxW = Math.max(...recentWicketsArray, 3);
                const height = Math.max((wkts / maxW) * 130, 4);
                const barColor = wkts >= 3 ? '#10b981' : (wkts >= 2 ? ACCENT : wkts >= 1 ? '#f59e0b' : '#e5e7eb');
                return (
                  <div key={idx} style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', flex: 1 }}>
                    <div style={{ fontSize: '11px', fontWeight: '600', color: TEXT, marginBottom: '4px' }}>{wkts}w</div>
                    <div style={{ width: '100%', height: `${height}px`, backgroundColor: barColor, borderRadius: '4px 4px 0 0' }} />
                    <div style={{ fontSize: '10px', color: TEXT_SEC, marginTop: '4px' }}>I{idx + 1}</div>
                  </div>
                );
              })}
            </div>

            {/* Economy per innings */}
            <div style={{ marginTop: '16px' }}>
              <div style={{ fontSize: '11px', fontWeight: '700', color: TEXT_SEC, marginBottom: '8px' }}>Economy per Innings</div>
              <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
                {recentRunsConceded.map((rc, idx) => {
                  const balls = recentBalls[idx] || 1;
                  const eco = ((rc / balls) * 6).toFixed(1);
                  const ecoNum = parseFloat(eco);
                  const color = ecoNum <= 6 ? '#10b981' : ecoNum <= 8 ? ACCENT : ecoNum <= 10 ? '#f59e0b' : '#ef4444';
                  return (
                    <div key={idx} style={{
                      padding: '4px 10px', borderRadius: '6px', fontSize: '12px', fontWeight: '600',
                      backgroundColor: `${color}15`, color: color, border: `1px solid ${color}30`
                    }}>{eco}</div>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        {/* ── Batting Section ── */}
        {recentRunsArray.length > 0 && (
          <div>
            <div style={{ fontSize: '12px', fontWeight: '700', color: TEXT, textTransform: 'uppercase', letterSpacing: '0.5px', marginBottom: '14px', paddingBottom: '8px', borderBottom: `2px solid ${BORDER}` }}>
              Batting — Last {recentRunsArray.length} Innings
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '16px', marginBottom: '24px' }}>
              {[['Avg (Last 10)', formData.avg_recent], ['Last Match', formData.last_match_runs], ['Innings', recentRunsArray.length]].map(([label, val], i) => (
                <div key={i}>
                  <div style={{ fontSize: '11px', color: TEXT_SEC, fontWeight: '600', marginBottom: '4px' }}>{label}</div>
                  <div style={{ fontSize: '24px', fontWeight: '700', color: TEXT }}>{val}</div>
                </div>
              ))}
            </div>

            <div style={{ display: 'flex', alignItems: 'flex-end', justifyContent: 'space-around', height: '180px', gap: '6px' }}>
              {recentRunsArray.map((runs, idx) => {
                const maxRuns = Math.max(...recentRunsArray, 50);
                const height = (runs / maxRuns) * 160;
                const barColor = runs > 30 ? '#10b981' : (runs > 15 ? ACCENT : '#f59e0b');
                return (
                  <div key={idx} style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', flex: 1 }}>
                    <div style={{ fontSize: '11px', fontWeight: '600', color: TEXT, marginBottom: '4px' }}>{runs}</div>
                    <div style={{ width: '100%', height: `${height}px`, backgroundColor: barColor, borderRadius: '4px 4px 0 0' }} />
                    <div style={{ fontSize: '10px', color: TEXT_SEC, marginTop: '4px' }}>I{idx + 1}</div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    );
  }

  return (
    <div style={{ padding: '20px', maxWidth: '720px', margin: '0 auto' }}>
      <h2 style={{ fontSize: '18px', fontWeight: '700', color: TEXT, marginBottom: '4px' }}>Player Form</h2>
      <p style={{ fontSize: '13px', color: TEXT_SEC, marginBottom: '20px' }}>Based on last 10 innings</p>

      <form onSubmit={handleSearch}>
        <div style={{ position: 'relative', marginBottom: '16px' }}>
          <label style={{ display: 'block', fontSize: '12px', fontWeight: '600', marginBottom: '6px', color: TEXT_SEC }}>Player</label>
          <input type="text" value={playerName} onChange={(e) => handleInputChange(e.target.value)} placeholder="Search player..." disabled={loading} style={inputStyle}
            onFocus={(e) => (e.target.style.borderColor = ACCENT)} onBlur={(e) => (e.target.style.borderColor = BORDER)} autoComplete="off" />
          {suggestions.length > 0 && (
            <div style={{ position: 'absolute', top: '100%', left: 0, right: 0, backgroundColor: '#fff', border: `1px solid ${BORDER}`, borderRadius: '6px', marginTop: '4px', maxHeight: '150px', overflowY: 'auto', zIndex: 10, boxShadow: '0 4px 12px rgba(0,0,0,0.08)' }}>
              {suggestions.map((name, idx) => (
                <button key={idx} type="button" onClick={() => { setPlayerName(name); setSuggestions([]); }}
                  style={{ width: '100%', textAlign: 'left', padding: '10px 12px', border: 'none', backgroundColor: '#fff', cursor: 'pointer', fontSize: '13px', color: TEXT }}
                  onMouseOver={(e) => e.currentTarget.style.backgroundColor = '#f9fafb'}
                  onMouseOut={(e) => e.currentTarget.style.backgroundColor = '#fff'}
                >{name}</button>
              ))}
            </div>
          )}
        </div>

        <button type="submit" disabled={loading || !playerName.trim()}
          style={{ width: '100%', padding: '10px', backgroundColor: loading || !playerName.trim() ? '#e5e7eb' : ACCENT, color: loading || !playerName.trim() ? '#9ca3af' : 'white', border: 'none', borderRadius: '6px', fontSize: '14px', fontWeight: '600', cursor: loading || !playerName.trim() ? 'not-allowed' : 'pointer' }}>
          {loading ? 'Loading...' : 'Check Form'}
        </button>
      </form>
    </div>
  );
}
