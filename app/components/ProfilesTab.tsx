'use client';

import { useState } from 'react';
import axios from 'axios';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
const ACCENT = '#2563eb';
const BORDER = '#e5e7eb';
const TEXT = '#111827';
const TEXT_SEC = '#6b7280';

export default function ProfilesTab() {
  const [playerName, setPlayerName] = useState('');
  const [season, setSeason] = useState('');
  const [team, setTeam] = useState('');
  const [opposition, setOpposition] = useState('');
  const [inningsType, setInningsType] = useState('');
  const [ground, setGround] = useState('');
  const [stats, setStats] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const [searched, setSearched] = useState(false);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!playerName.trim()) return;
    setLoading(true);
    try {
      const params: any = {};
      if (season) params.season = parseInt(season);
      if (team) params.team = team;
      if (opposition) params.opposition = opposition;
      if (inningsType) params.innings_order = inningsType;
      if (ground) params.venue = ground;
      const res = await axios.get(`${API_BASE}/api/stats/player/${playerName}`, { params });
      setStats(res.data);
      setSearched(true);
    } catch (error: unknown) {
      alert('Player not found');
      setStats(null);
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

  const handleBack = () => { setStats(null); setSearched(false); };

  const inputStyle = {
    width: '100%', padding: '10px 12px', border: `1px solid ${BORDER}`, borderRadius: '6px',
    fontSize: '13px', boxSizing: 'border-box' as const, outline: 'none', fontFamily: 'inherit', color: TEXT, backgroundColor: '#fff'
  };

  if (searched && stats) {
    const bat = stats.batting;
    const bowl = stats.bowling;

    return (
      <div style={{ padding: '20px', maxWidth: '720px', margin: '0 auto' }}>
        {/* Player header */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px' }}>
          <div>
            <h2 style={{ fontSize: '22px', fontWeight: '700', margin: '0 0 4px 0', color: TEXT }}>{stats.player}</h2>
            <p style={{ margin: 0, fontSize: '13px', color: TEXT_SEC }}>
              {season ? `Season ${season}` : 'Career'} Statistics
            </p>
          </div>
          <button onClick={handleBack} style={{ padding: '6px 12px', backgroundColor: '#f3f4f6', border: 'none', borderRadius: '6px', fontSize: '12px', fontWeight: '500', color: TEXT_SEC, cursor: 'pointer' }}>New Search</button>
        </div>

        {/* ═══════════ BATTING ═══════════ */}
        {bat && bat.matches > 0 && (
          <div style={{ marginBottom: '32px' }}>
            <div style={{ fontSize: '13px', fontWeight: '700', color: TEXT, textTransform: 'uppercase', letterSpacing: '0.5px', marginBottom: '16px', paddingBottom: '8px', borderBottom: `2px solid ${BORDER}` }}>
              Batting
            </div>

            {/* Primary batting metrics table */}
            <div style={{ overflowX: 'auto', WebkitOverflowScrolling: 'touch' as any, marginBottom: '20px' }}>
              <table style={{ width: '100%', fontSize: '12px', borderCollapse: 'collapse', minWidth: '360px' }}>
                <thead>
                  <tr style={{ borderBottom: `2px solid ${BORDER}`, backgroundColor: '#f9fafb' }}>
                    {['Mat', 'Inn', 'Runs', 'Avg', 'SR', 'HS'].map((h, i) => (
                      <th key={i} style={{ padding: '8px 6px', textAlign: i === 0 ? 'left' : 'right', fontWeight: '700', color: TEXT, fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.3px', whiteSpace: 'nowrap' }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr style={{ borderBottom: `1px solid ${BORDER}` }}>
                    {[bat.matches, bat.innings, bat.runs, bat.average?.toFixed(2), bat.strike_rate?.toFixed(2), bat.highest_score].map((v, i) => (
                      <td key={i} style={{ padding: '10px 6px', textAlign: i === 0 ? 'left' : 'right', fontWeight: i === 2 ? '700' : '600', color: TEXT, fontSize: '14px' }}>{v}</td>
                    ))}
                  </tr>
                </tbody>
              </table>
            </div>

            {/* Secondary batting metrics table */}
            <div style={{ overflowX: 'auto', WebkitOverflowScrolling: 'touch' as any }}>
              <table style={{ width: '100%', fontSize: '12px', borderCollapse: 'collapse', minWidth: '320px' }}>
                <thead>
                  <tr style={{ borderBottom: `2px solid ${BORDER}`, backgroundColor: '#f9fafb' }}>
                    {['100s', '50s', '4s', '6s', 'Dots', 'Dot %'].map((h, i) => (
                      <th key={i} style={{ padding: '8px 6px', textAlign: i === 0 ? 'left' : 'right', fontWeight: '700', color: TEXT, fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.3px', whiteSpace: 'nowrap' }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr style={{ borderBottom: `1px solid ${BORDER}` }}>
                    {[bat.centuries, bat.fifties, bat.fours, bat.sixes, bat.dot_balls ?? '-', bat.dot_ball_percentage != null ? `${bat.dot_ball_percentage.toFixed(1)}%` : '-'].map((v, i) => (
                      <td key={i} style={{ padding: '10px 6px', textAlign: i === 0 ? 'left' : 'right', fontWeight: '600', color: TEXT, fontSize: '14px' }}>{v}</td>
                    ))}
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* ═══════════ BOWLING ═══════════ */}
        {bowl && bowl.matches > 0 && bowl.wickets > 0 && (
          <div style={{ marginBottom: '32px' }}>
            <div style={{ fontSize: '13px', fontWeight: '700', color: TEXT, textTransform: 'uppercase', letterSpacing: '0.5px', marginBottom: '16px', paddingBottom: '8px', borderBottom: `2px solid ${BORDER}` }}>
              Bowling
            </div>

            {/* Primary bowling metrics table */}
            <div style={{ overflowX: 'auto', WebkitOverflowScrolling: 'touch' as any, marginBottom: '20px' }}>
              <table style={{ width: '100%', fontSize: '12px', borderCollapse: 'collapse', minWidth: '420px' }}>
                <thead>
                  <tr style={{ borderBottom: `2px solid ${BORDER}`, backgroundColor: '#f9fafb' }}>
                    {['Mat', 'Inn', 'Overs', 'Wkts', 'Runs', 'Avg', 'Econ'].map((h, i) => (
                      <th key={i} style={{ padding: '8px 6px', textAlign: i === 0 ? 'left' : 'right', fontWeight: '700', color: TEXT, fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.3px', whiteSpace: 'nowrap' }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr style={{ borderBottom: `1px solid ${BORDER}` }}>
                    {[bowl.matches, bowl.innings, bowl.overs?.toFixed(1), bowl.wickets, bowl.runs_conceded, bowl.average?.toFixed(2), bowl.economy?.toFixed(2)].map((v, i) => (
                      <td key={i} style={{ padding: '10px 6px', textAlign: i === 0 ? 'left' : 'right', fontWeight: i === 3 ? '700' : '600', color: TEXT, fontSize: '14px' }}>{v}</td>
                    ))}
                  </tr>
                </tbody>
              </table>
            </div>

            {/* Secondary bowling metrics table */}
            <div style={{ overflowX: 'auto', WebkitOverflowScrolling: 'touch' as any }}>
              <table style={{ width: '100%', fontSize: '12px', borderCollapse: 'collapse', minWidth: '320px' }}>
                <thead>
                  <tr style={{ borderBottom: `2px solid ${BORDER}`, backgroundColor: '#f9fafb' }}>
                    {['Best', '4W', 'Maidens', 'Dots', 'Dot %'].map((h, i) => (
                      <th key={i} style={{ padding: '8px 6px', textAlign: i === 0 ? 'left' : 'right', fontWeight: '700', color: TEXT, fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.3px', whiteSpace: 'nowrap' }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr style={{ borderBottom: `1px solid ${BORDER}` }}>
                    {[bowl.best_figures ?? '-', bowl.four_wickets ?? 0, bowl.maiden_overs ?? 0, bowl.dot_balls ?? '-', bowl.dot_ball_percentage != null ? `${bowl.dot_ball_percentage.toFixed(1)}%` : '-'].map((v, i) => (
                      <td key={i} style={{ padding: '10px 6px', textAlign: i === 0 ? 'left' : 'right', fontWeight: '600', color: TEXT, fontSize: '14px' }}>{v}</td>
                    ))}
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    );
  }

  return (
    <div style={{ padding: '20px', maxWidth: '720px', margin: '0 auto' }}>
      <h2 style={{ fontSize: '18px', fontWeight: '600', color: TEXT, marginBottom: '20px' }}>Player Profiles</h2>
      <form onSubmit={handleSearch}>
        <div style={{ position: 'relative', marginBottom: '16px' }}>
          <label style={{ display: 'block', fontSize: '12px', fontWeight: '500', marginBottom: '6px', color: TEXT_SEC }}>Player Name</label>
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

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px', marginBottom: '16px' }}>
          {[
            { label: 'Season', value: season, onChange: setSeason, options: ['2007','2008','2009','2010','2011','2012','2013','2014','2015','2016','2017','2018','2019','2020','2021','2022','2023','2024','2025'] },
            { label: 'Team', value: team, onChange: setTeam, options: ['RCB','MI','CSK','KKR','DC','SRH','PBKS','RR','GT','LSG'] },
            { label: 'Opposition', value: opposition, onChange: setOpposition, options: ['RCB','MI','CSK','KKR','DC','SRH','PBKS','RR','GT','LSG'] },
            { label: 'Innings', value: inningsType, onChange: setInningsType, options: ['1st','2nd'] }
          ].map((f, i) => (
            <div key={i}>
              <label style={{ display: 'block', fontSize: '12px', fontWeight: '500', marginBottom: '6px', color: TEXT_SEC }}>{f.label}</label>
              <select value={f.value} onChange={(e) => f.onChange(e.target.value)} style={inputStyle}>
                <option value="">{f.label}...</option>
                {f.options.map(opt => <option key={opt} value={opt}>{opt}</option>)}
              </select>
            </div>
          ))}
        </div>

        <button type="submit" disabled={loading || !playerName.trim()}
          style={{ width: '100%', padding: '10px', backgroundColor: loading || !playerName.trim() ? '#e5e7eb' : ACCENT, color: loading || !playerName.trim() ? '#9ca3af' : 'white', border: 'none', borderRadius: '6px', fontSize: '14px', fontWeight: '600', cursor: loading || !playerName.trim() ? 'not-allowed' : 'pointer' }}>
          {loading ? 'Searching...' : 'Search'}
        </button>
      </form>
    </div>
  );
}
