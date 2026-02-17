'use client';

import { useState, useRef, useCallback } from 'react';
import axios from 'axios';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
const ACCENT = '#2563eb';
const BORDER = '#e5e7eb';
const TEXT = '#111827';
const TEXT_SEC = '#6b7280';

/* Extracted stable PlayerInput component */
function PlayerInput({ label, value, onChange, suggestions, onSelect, disabled, inputStyle }: {
  label: string; value: string; onChange: (v: string) => void;
  suggestions: string[]; onSelect: (name: string) => void;
  disabled: boolean; inputStyle: React.CSSProperties;
}) {
  return (
    <div style={{ position: 'relative', marginBottom: '12px' }}>
      <label style={{ display: 'block', fontSize: '12px', fontWeight: '600', marginBottom: '6px', color: TEXT_SEC }}>{label}</label>
      <input type="text" value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="Search player..." disabled={disabled} style={inputStyle}
        onFocus={(e) => (e.target.style.borderColor = ACCENT)}
        onBlur={(e) => (e.target.style.borderColor = BORDER)}
        autoComplete="off" />
      {suggestions.length > 0 && (
        <div style={{ position: 'absolute', top: '100%', left: 0, right: 0, backgroundColor: '#fff', border: `1px solid ${BORDER}`, borderRadius: '6px', marginTop: '4px', maxHeight: '150px', overflowY: 'auto', zIndex: 10, boxShadow: '0 4px 12px rgba(0,0,0,0.08)' }}>
          {suggestions.map((name: string, idx: number) => (
            <button key={idx} type="button"
              onMouseDown={(e) => { e.preventDefault(); onSelect(name); }}
              style={{ width: '100%', textAlign: 'left', padding: '10px 12px', border: 'none', backgroundColor: '#fff', cursor: 'pointer', fontSize: '13px', color: TEXT }}
              onMouseOver={(e) => e.currentTarget.style.backgroundColor = '#f9fafb'}
              onMouseOut={(e) => e.currentTarget.style.backgroundColor = '#fff'}
            >{name}</button>
          ))}
        </div>
      )}
    </div>
  );
}

/* Stat row helper */
function StatRow({ label, val1, val2 }: { label: string; val1: string | number; val2: string | number }) {
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '10px 0', borderBottom: `1px solid ${BORDER}` }}>
      <span style={{ fontSize: '13px', fontWeight: '600', color: TEXT, flex: 1, textAlign: 'left' }}>{val1}</span>
      <span style={{ fontSize: '12px', color: TEXT_SEC, flex: 1, textAlign: 'center' }}>{label}</span>
      <span style={{ fontSize: '13px', fontWeight: '600', color: TEXT, flex: 1, textAlign: 'right' }}>{val2}</span>
    </div>
  );
}

export default function H2HTab() {
  const [player1, setPlayer1] = useState('');
  const [player2, setPlayer2] = useState('');
  const [h2hResult, setH2hResult] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [suggestions1, setSuggestions1] = useState<string[]>([]);
  const [suggestions2, setSuggestions2] = useState<string[]>([]);
  const [searched, setSearched] = useState(false);

  const debounceRef1 = useRef<NodeJS.Timeout | null>(null);
  const debounceRef2 = useRef<NodeJS.Timeout | null>(null);

  const fetchSuggestions = useCallback((value: string, setSuggestions: (s: string[]) => void, debounceRef: React.MutableRefObject<NodeJS.Timeout | null>) => {
    if (debounceRef.current) clearTimeout(debounceRef.current);
    if (value.length <= 1) { setSuggestions([]); return; }
    debounceRef.current = setTimeout(async () => {
      try {
        const res = await axios.get(`${API_BASE}/api/search/players`, { params: { q: value } });
        setSuggestions(res.data.results || []);
      } catch { setSuggestions([]); }
    }, 250);
  }, []);

  const handlePlayer1Change = useCallback((v: string) => {
    setPlayer1(v);
    fetchSuggestions(v, setSuggestions1, debounceRef1);
  }, [fetchSuggestions]);

  const handlePlayer2Change = useCallback((v: string) => {
    setPlayer2(v);
    fetchSuggestions(v, setSuggestions2, debounceRef2);
  }, [fetchSuggestions]);

  const handleCompare = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!player1.trim() || !player2.trim()) return;
    setLoading(true);
    setSuggestions1([]);
    setSuggestions2([]);
    try {
      const res = await axios.get(`${API_BASE}/api/h2h/${player1}/${player2}`);
      setH2hResult(res.data.data);
      setSearched(true);
    } catch (error: unknown) {
      const err = error as any;
      alert('Could not fetch H2H data: ' + (err.response?.data?.detail || 'Try another pair'));
    } finally { setLoading(false); }
  };

  const handleBack = () => { setH2hResult(null); setSearched(false); };

  const inputStyle: React.CSSProperties = {
    width: '100%', padding: '10px 12px', border: `1px solid ${BORDER}`, borderRadius: '6px',
    fontSize: '13px', boxSizing: 'border-box', outline: 'none', fontFamily: 'inherit', color: TEXT, backgroundColor: '#fff'
  };

  if (searched && h2hResult) {
    const h2hType = h2hResult.type;

    return (
      <div style={{ padding: '20px', maxWidth: '720px', margin: '0 auto' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px' }}>
          <div style={{ textAlign: 'center', flex: 1 }}>
            <h2 style={{ fontSize: '20px', fontWeight: '700', margin: '0 0 4px 0', color: TEXT }}>
              {h2hType === 'batter_vs_bowler' ? `${h2hResult.batter?.player || h2hResult.batter} vs ${h2hResult.bowler?.player || h2hResult.bowler}` :
               h2hType === 'all_rounder_vs_all_rounder' ? `${h2hResult.player1} vs ${h2hResult.player2}` :
               h2hType === 'batter_vs_batter' ? `${h2hResult.batter1} vs ${h2hResult.batter2}` :
               h2hType === 'bowler_vs_bowler' ? `${h2hResult.bowler1} vs ${h2hResult.bowler2}` :
               'Head to Head'}
            </h2>
            <p style={{ margin: 0, fontSize: '13px', color: TEXT_SEC }}>
              {h2hType === 'batter_vs_bowler' ? 'Batter vs Bowler' :
               h2hType === 'all_rounder_vs_all_rounder' ? 'All-Rounder vs All-Rounder' :
               h2hType === 'batter_vs_batter' ? 'Batting Comparison' :
               h2hType === 'bowler_vs_bowler' ? 'Bowling Comparison' : 'Head to Head'}
            </p>
          </div>
          <button onClick={handleBack} style={{ padding: '6px 12px', backgroundColor: '#f3f4f6', border: 'none', borderRadius: '6px', fontSize: '12px', fontWeight: '500', color: TEXT_SEC, cursor: 'pointer' }}>New Search</button>
        </div>

        {h2hType === 'batter_vs_bowler' && (
          <div>
            <div style={{ marginBottom: '24px', padding: '16px', backgroundColor: '#f9fafb', borderRadius: '8px', textAlign: 'center' }}>
              <div style={{ fontSize: '11px', color: TEXT_SEC, fontWeight: '600', marginBottom: '4px' }}>Deliveries Faced</div>
              <div style={{ fontSize: '28px', fontWeight: '700', color: TEXT }}>{h2hResult.batter?.balls_vs_bowler || 0}</div>
            </div>

            <div style={{ fontSize: '12px', fontWeight: '700', color: TEXT, textTransform: 'uppercase', letterSpacing: '0.5px', marginBottom: '12px', paddingBottom: '8px', borderBottom: `2px solid ${BORDER}` }}>
              Batter — {h2hResult.batter?.player}
            </div>
            <div style={{ marginBottom: '24px' }}>
              {[['Runs Scored', h2hResult.batter?.runs_vs_bowler || 0], ['Strike Rate', h2hResult.batter?.sr_vs_bowler?.toFixed(2) || '0.00'], ['Dismissals', h2hResult.batter?.dismissals_vs_bowler || 0]].map(([label, val], i) => (
                <div key={i} style={{ display: 'flex', justifyContent: 'space-between', padding: '10px 0', borderBottom: `1px solid ${BORDER}` }}>
                  <span style={{ fontSize: '13px', color: TEXT_SEC }}>{label}</span>
                  <span style={{ fontSize: '13px', fontWeight: '600', color: TEXT }}>{val}</span>
                </div>
              ))}
            </div>

            <div style={{ fontSize: '12px', fontWeight: '700', color: TEXT, textTransform: 'uppercase', letterSpacing: '0.5px', marginBottom: '12px', paddingBottom: '8px', borderBottom: `2px solid ${BORDER}` }}>
              Bowler — {h2hResult.bowler?.player}
            </div>
            <div>
              {[['Runs Conceded', h2hResult.bowler?.runs_conceded_to_batter || 0], ['Economy', h2hResult.bowler?.economy_vs_batter?.toFixed(2) || '0.00'], ['Wickets', h2hResult.bowler?.wickets_vs_batter || 0]].map(([label, val], i) => (
                <div key={i} style={{ display: 'flex', justifyContent: 'space-between', padding: '10px 0', borderBottom: `1px solid ${BORDER}` }}>
                  <span style={{ fontSize: '13px', color: TEXT_SEC }}>{label}</span>
                  <span style={{ fontSize: '13px', fontWeight: '600', color: TEXT }}>{val}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {h2hType === 'batter_vs_batter' && h2hResult.comparison && (() => {
          const c = h2hResult.comparison;
          const b1 = h2hResult.batter1;
          const b2 = h2hResult.batter2;
          return (
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '16px', padding: '0 4px' }}>
                <span style={{ fontSize: '14px', fontWeight: '700', color: ACCENT }}>{b1}</span>
                <span style={{ fontSize: '14px', fontWeight: '700', color: ACCENT }}>{b2}</span>
              </div>
              <StatRow label="Innings" val1={c.innings?.[b1] || 0} val2={c.innings?.[b2] || 0} />
              <StatRow label="Runs" val1={c.runs?.[b1] || 0} val2={c.runs?.[b2] || 0} />
              <StatRow label="Average" val1={c.average?.[b1]?.toFixed?.(2) || c.average?.[b1] || '\u2014'} val2={c.average?.[b2]?.toFixed?.(2) || c.average?.[b2] || '\u2014'} />
              <StatRow label="Strike Rate" val1={c.strike_rate?.[b1]?.toFixed?.(2) || c.strike_rate?.[b1] || '\u2014'} val2={c.strike_rate?.[b2]?.toFixed?.(2) || c.strike_rate?.[b2] || '\u2014'} />
              <StatRow label="Highest" val1={c.highest_score?.[b1] || 0} val2={c.highest_score?.[b2] || 0} />
              <StatRow label="4s" val1={c.fours?.[b1] || 0} val2={c.fours?.[b2] || 0} />
              <StatRow label="6s" val1={c.sixes?.[b1] || 0} val2={c.sixes?.[b2] || 0} />
              <StatRow label="50s" val1={c.fifties?.[b1] || 0} val2={c.fifties?.[b2] || 0} />
              <StatRow label="100s" val1={c.centuries?.[b1] || 0} val2={c.centuries?.[b2] || 0} />
            </div>
          );
        })()}

        {h2hType === 'bowler_vs_bowler' && h2hResult.comparison && (() => {
          const c = h2hResult.comparison;
          const b1 = h2hResult.bowler1;
          const b2 = h2hResult.bowler2;
          return (
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '16px', padding: '0 4px' }}>
                <span style={{ fontSize: '14px', fontWeight: '700', color: ACCENT }}>{b1}</span>
                <span style={{ fontSize: '14px', fontWeight: '700', color: ACCENT }}>{b2}</span>
              </div>
              <StatRow label="Matches" val1={c.matches?.[b1] || 0} val2={c.matches?.[b2] || 0} />
              <StatRow label="Wickets" val1={c.wickets?.[b1] || 0} val2={c.wickets?.[b2] || 0} />
              <StatRow label="Economy" val1={c.economy?.[b1]?.toFixed?.(2) || c.economy?.[b1] || '\u2014'} val2={c.economy?.[b2]?.toFixed?.(2) || c.economy?.[b2] || '\u2014'} />
              <StatRow label="Average" val1={c.average?.[b1]?.toFixed?.(2) || c.average?.[b1] || '\u2014'} val2={c.average?.[b2]?.toFixed?.(2) || c.average?.[b2] || '\u2014'} />
              <StatRow label="Best" val1={c.best_figures?.[b1] || '\u2014'} val2={c.best_figures?.[b2] || '\u2014'} />
              <StatRow label="Overs" val1={c.overs?.[b1] || 0} val2={c.overs?.[b2] || 0} />
              <StatRow label="Maidens" val1={c.maiden_overs?.[b1] || 0} val2={c.maiden_overs?.[b2] || 0} />
            </div>
          );
        })()}

        {h2hType === 'all_rounder_vs_all_rounder' && (() => {
          const p1 = h2hResult.player1;
          const p2 = h2hResult.player2;
          const bat = h2hResult.batting || {};
          const bowl = h2hResult.bowling || {};
          const totalBalls = h2hResult.total_deliveries || 0;
          return (
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '16px', padding: '0 4px' }}>
                <span style={{ fontSize: '14px', fontWeight: '700', color: ACCENT }}>{p1}</span>
                <span style={{ fontSize: '14px', fontWeight: '700', color: ACCENT }}>{p2}</span>
              </div>

              {totalBalls > 0 && (
                <div style={{ marginBottom: '20px', padding: '12px 16px', backgroundColor: '#f0fdf4', borderRadius: '8px', textAlign: 'center', border: '1px solid #bbf7d0' }}>
                  <div style={{ fontSize: '11px', color: '#166534', fontWeight: '500', marginBottom: '2px' }}>Total H2H Deliveries</div>
                  <div style={{ fontSize: '22px', fontWeight: '700', color: '#166534' }}>{totalBalls}</div>
                </div>
              )}

              <div style={{ fontSize: '12px', fontWeight: '700', color: TEXT, textTransform: 'uppercase', letterSpacing: '0.5px', marginBottom: '12px', paddingBottom: '8px', borderBottom: `2px solid ${BORDER}` }}>
                Batting (vs each other's bowling)
              </div>
              <div style={{ marginBottom: '28px' }}>
                <StatRow label="Runs" val1={bat.runs?.[p1] || 0} val2={bat.runs?.[p2] || 0} />
                <StatRow label="Balls Faced" val1={bat.balls_faced?.[p1] || 0} val2={bat.balls_faced?.[p2] || 0} />
                <StatRow label="Strike Rate" val1={bat.strike_rate?.[p1]?.toFixed?.(2) || bat.strike_rate?.[p1] || '\u2014'} val2={bat.strike_rate?.[p2]?.toFixed?.(2) || bat.strike_rate?.[p2] || '\u2014'} />
                <StatRow label="Average" val1={bat.average?.[p1]?.toFixed?.(2) || bat.average?.[p1] || '\u2014'} val2={bat.average?.[p2]?.toFixed?.(2) || bat.average?.[p2] || '\u2014'} />
                <StatRow label="Dismissals" val1={bat.dismissals?.[p1] || 0} val2={bat.dismissals?.[p2] || 0} />
                <StatRow label="4s" val1={bat.fours?.[p1] || 0} val2={bat.fours?.[p2] || 0} />
                <StatRow label="6s" val1={bat.sixes?.[p1] || 0} val2={bat.sixes?.[p2] || 0} />
              </div>

              <div style={{ fontSize: '12px', fontWeight: '700', color: TEXT, textTransform: 'uppercase', letterSpacing: '0.5px', marginBottom: '12px', paddingBottom: '8px', borderBottom: `2px solid ${BORDER}` }}>
                Bowling (vs each other's batting)
              </div>
              <div>
                <StatRow label="Overs" val1={bowl.overs?.[p1] || 0} val2={bowl.overs?.[p2] || 0} />
                <StatRow label="Runs Conceded" val1={bowl.runs_conceded?.[p1] || 0} val2={bowl.runs_conceded?.[p2] || 0} />
                <StatRow label="Wickets" val1={bowl.wickets?.[p1] || 0} val2={bowl.wickets?.[p2] || 0} />
                <StatRow label="Economy" val1={bowl.economy?.[p1]?.toFixed?.(2) || bowl.economy?.[p1] || '\u2014'} val2={bowl.economy?.[p2]?.toFixed?.(2) || bowl.economy?.[p2] || '\u2014'} />
                <StatRow label="Average" val1={bowl.average?.[p1]?.toFixed?.(2) || bowl.average?.[p1] || '\u2014'} val2={bowl.average?.[p2]?.toFixed?.(2) || bowl.average?.[p2] || '\u2014'} />
              </div>
            </div>
          );
        })()}
      </div>
    );
  }

  return (
    <div style={{ padding: '20px', maxWidth: '720px', margin: '0 auto' }}>
      <h2 style={{ fontSize: '18px', fontWeight: '700', color: TEXT, marginBottom: '20px' }}>Head to Head</h2>
      <form onSubmit={handleCompare}>
        <PlayerInput label="Player 1" value={player1}
          onChange={handlePlayer1Change}
          suggestions={suggestions1}
          onSelect={(name: string) => { setPlayer1(name); setSuggestions1([]); }}
          disabled={loading} inputStyle={inputStyle} />

        <div style={{ textAlign: 'center', margin: '12px 0', fontSize: '13px', fontWeight: '600', color: TEXT_SEC }}>vs</div>

        <PlayerInput label="Player 2" value={player2}
          onChange={handlePlayer2Change}
          suggestions={suggestions2}
          onSelect={(name: string) => { setPlayer2(name); setSuggestions2([]); }}
          disabled={loading} inputStyle={inputStyle} />

        <button type="submit" disabled={loading || !player1.trim() || !player2.trim()}
          style={{ width: '100%', padding: '10px', backgroundColor: loading || !player1.trim() || !player2.trim() ? '#e5e7eb' : ACCENT, color: loading || !player1.trim() || !player2.trim() ? '#9ca3af' : 'white', border: 'none', borderRadius: '6px', fontSize: '14px', fontWeight: '600', cursor: loading || !player1.trim() || !player2.trim() ? 'not-allowed' : 'pointer', marginTop: '8px' }}>
          {loading ? 'Comparing...' : 'Compare'}
        </button>
      </form>
    </div>
  );
}
