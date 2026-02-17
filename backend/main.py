"""
FastAPI Backend for IPL Analytics
Serves data to Next.js frontend
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import sys

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

from data_loader import IPLDataLoader
from stats_engine import StatsEngine
from openai_handler import CricketChatbot
from ai_engine import AIEngine

# Request models
class ChatRequest(BaseModel):
    query: str

# Initialize FastAPI app
app = FastAPI(
    title="IPL Analytics API",
    description="Backend API for IPL cricket statistics and analytics",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins (configure for production)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize data and engines (loaded once at startup)
print("Loading IPL data...")
loader = IPLDataLoader()
matches_df, deliveries_df = loader.load_data()
stats_engine = StatsEngine(matches_df, deliveries_df)
chatbot = CricketChatbot(matches_df, deliveries_df)
ai_engine = AIEngine(matches_df, deliveries_df)
print("✅ Data loaded successfully")

# ============================================================================
# HEALTH CHECK
# ============================================================================

@app.get("/api/health")
def health_check():
    """Health check endpoint"""
    return {"status": "ok", "service": "IPL Analytics API"}

# ============================================================================
# CHAT ENDPOINT
# ============================================================================

# In-memory cache for chat responses (LRU, max 200 entries)
from functools import lru_cache
import hashlib

_chat_cache: dict = {}
_CHAT_CACHE_MAX = 200

def _cached_chat(query_key: str, raw_query: str) -> str:
    """Return cached response or compute & cache."""
    if query_key in _chat_cache:
        return _chat_cache[query_key]
    result = chatbot.get_response(raw_query)
    if len(_chat_cache) >= _CHAT_CACHE_MAX:
        # evict oldest entry
        oldest = next(iter(_chat_cache))
        del _chat_cache[oldest]
    _chat_cache[query_key] = result
    return result

@app.post("/api/chat")
def chat(request: ChatRequest):
    """
    Process a natural language query and return cricket statistics.
    Responses are cached so repeated/similar queries return instantly.
    """
    try:
        query_key = request.query.strip().lower()
        response = _cached_chat(query_key, request.query)
        return {
            "success": True,
            "query": request.query,
            "response": response
        }
    except Exception as e:
        return {
            "success": False,
            "query": request.query,
            "error": str(e)[:100]
        }

# ============================================================================
# PLAYER STATISTICS
# ============================================================================

@app.get("/api/stats/player/{player_name}")
def get_player_stats(player_name: str, season: int = None):
    """
    Get comprehensive statistics for a player
    
    Args:
        player_name: Name of the player
        season: Optional season year (e.g., 2024)
    
    Returns:
        Batting and bowling statistics
    """
    try:
        filters = None
        if season:
            filters = {'seasons': [season]}
        
        stats = stats_engine.get_player_stats(player_name, filters)
        
        if 'error' in stats:
            raise HTTPException(status_code=404, detail=stats['error'])
        
        return {
            "success": True,
            "player": stats.get('player'),
            "batting": stats.get('batting'),
            "bowling": stats.get('bowling')
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# PLAYER FORM (LAST 10 MATCHES)
# ============================================================================

@app.get("/api/stats/player/{player_name}/form")
def get_player_form(player_name: str):
    """
    Get player form based on last 10 matches/innings.
    Returns both batting and bowling recent form so the frontend
    can decide which view to show (batter vs bowler).
    """
    try:
        # ── Batting form ──
        form_data = stats_engine.get_player_form(player_name, last_n_matches=10)
        recent_runs = form_data.get('recent_runs', {})
        recent_runs_list = [int(v) for v in recent_runs.values()] if isinstance(recent_runs, dict) else []

        avg_recent = form_data.get('avg_recent', 0)
        if str(avg_recent).lower() == 'nan' or (isinstance(avg_recent, float) and avg_recent != avg_recent):
            avg_recent = 0
        avg_recent = round(float(avg_recent), 2) if avg_recent else 0

        last_match_runs = form_data.get('last_match_runs', 0)
        last_match_runs = int(last_match_runs) if last_match_runs else 0

        # ── Bowling form (last 10 innings bowled) ──
        import pandas as pd
        bowler_del = stats_engine.deliveries_df[stats_engine.deliveries_df['bowler'] == player_name]
        bowling_innings = bowler_del.groupby(['match_id', 'inning']).agg(
            wickets=('is_wicket', 'sum'),
            runs_conceded=('total_runs', 'sum'),
            balls=('ball_in_over', 'count')
        ).tail(10)

        recent_wickets_list = [int(w) for w in bowling_innings['wickets'].values] if len(bowling_innings) > 0 else []
        recent_runs_conceded = [int(r) for r in bowling_innings['runs_conceded'].values] if len(bowling_innings) > 0 else []
        recent_balls = [int(b) for b in bowling_innings['balls'].values] if len(bowling_innings) > 0 else []

        avg_wickets = round(float(bowling_innings['wickets'].mean()), 2) if len(bowling_innings) > 0 else 0
        total_runs_c = int(bowling_innings['runs_conceded'].sum()) if len(bowling_innings) > 0 else 0
        total_balls_c = int(bowling_innings['balls'].sum()) if len(bowling_innings) > 0 else 0
        economy_recent = round((total_runs_c / (total_balls_c / 6)), 2) if total_balls_c > 0 else 0
        last_match_wickets = int(bowling_innings['wickets'].iloc[-1]) if len(bowling_innings) > 0 else 0

        # Determine primary role: if bowling innings >= batting innings, treat as bowler
        is_bowler = len(bowling_innings) >= len(recent_runs_list) and len(bowling_innings) > 0 and sum(recent_wickets_list) > sum(recent_runs_list)

        return {
            "success": True,
            "player": form_data.get('player'),
            "is_bowler": is_bowler,
            # Batting form
            "recent_runs": {str(i+1): v for i, v in enumerate(recent_runs_list)},
            "avg_recent": avg_recent,
            "last_match_runs": last_match_runs,
            # Bowling form
            "recent_wickets": {str(i+1): v for i, v in enumerate(recent_wickets_list)},
            "recent_runs_conceded": {str(i+1): v for i, v in enumerate(recent_runs_conceded)},
            "recent_balls": {str(i+1): v for i, v in enumerate(recent_balls)},
            "avg_wickets": avg_wickets,
            "economy_recent": economy_recent,
            "last_match_wickets": last_match_wickets
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# TEAM STATISTICS
# ============================================================================

@app.get("/api/stats/team/{team_name}")
def get_team_stats(team_name: str):
    """
    Get statistics for a team
    
    Args:
        team_name: Name of the team (e.g., CSK, MI)
    
    Returns:
        Team statistics including wins, losses, win percentage, etc.
    """
    try:
        stats = stats_engine.get_team_stats(team_name)
        
        if 'error' in stats:
            raise HTTPException(status_code=404, detail=stats['error'])
        
        return {
            "success": True,
            "team": team_name,
            "stats": stats
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# HEAD-TO-HEAD COMPARISON
# ============================================================================

@app.get("/api/h2h/{player1}/{player2}")
def get_h2h(player1: str, player2: str):
    """
    Get head-to-head comparison between two players
    Shows stats when they faced each other (batter vs bowler)
    
    Args:
        player1: First player name
        player2: Second player name
    
    Returns:
        H2H statistics with type (batter_vs_bowler, batter_vs_batter, etc.)
    """
    try:
        result = ai_engine.get_player_head_to_head(player1, player2)
        
        if 'error' in result:
            raise HTTPException(status_code=404, detail=result['error'])
        
        return {
            "success": True,
            "player1": player1,
            "player2": player2,
            "data": result
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# SEARCH / AUTOCOMPLETE
# ============================================================================

@app.get("/api/search/players")
def search_players(q: str):
    """
    Search for players by partial name
    
    Args:
        q: Search query
    
    Returns:
        List of matching player names
    """
    try:
        all_players = stats_engine._get_all_players()
        q_lower = q.lower().strip()
        
        # Simple substring matching
        matches = [p for p in all_players if q_lower in p.lower()][:10]
        
        return {
            "success": True,
            "query": q,
            "results": matches
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/search/teams")
def search_teams(q: str):
    """
    Search for teams by partial name
    
    Args:
        q: Search query
    
    Returns:
        List of matching team names
    """
    try:
        all_teams = stats_engine._get_all_teams()
        q_lower = q.lower().strip()
        
        # Simple substring matching
        matches = [t for t in all_teams if q_lower in t.lower()]
        
        return {
            "success": True,
            "query": q,
            "results": matches
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# METADATA
# ============================================================================

@app.get("/api/metadata/players")
def get_all_players():
    """Get list of all players"""
    try:
        players = stats_engine._get_all_players()
        return {
            "success": True,
            "count": len(players),
            "players": sorted(players)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/metadata/teams")
def get_all_teams():
    """Get list of all teams"""
    try:
        teams = stats_engine._get_all_teams()
        return {
            "success": True,
            "count": len(teams),
            "teams": sorted(teams)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# HIGHLIGHTS (for landing page)
# ============================================================================

@app.get("/api/highlights")
def get_highlights():
    """Return key IPL records for the landing page."""
    try:
        import pandas as pd
        df = stats_engine.deliveries_df
        mdf = stats_engine.matches_df

        # Figure out the winner column name
        winner_col = 'match_winner' if 'match_winner' in mdf.columns else 'winner'

        # All-time top run scorer
        top_bat = df.groupby('batter')['batsman_runs'].sum().nlargest(1)
        top_scorer_name = top_bat.index[0] if len(top_bat) else 'N/A'
        top_scorer_runs = int(top_bat.values[0]) if len(top_bat) else 0

        # All-time top wicket taker (exclude run outs - not bowler credited)
        wicket_df = df[df['is_wicket'] == 1]
        wicket_df = wicket_df[~wicket_df['dismissal_kind'].isin(['run out', 'retired hurt', 'retired out', 'obstructing the field'])]
        top_bowl = wicket_df.groupby('bowler').size().nlargest(1)
        top_bowler_name = top_bowl.index[0] if len(top_bowl) else 'N/A'
        top_bowler_wickets = int(top_bowl.values[0]) if len(top_bowl) else 0

        # Most sixes
        sixes = df[df['batsman_runs'] == 6].groupby('batter').size().nlargest(1)
        most_sixes_name = sixes.index[0] if len(sixes) else 'N/A'
        most_sixes_count = int(sixes.values[0]) if len(sixes) else 0

        # Last season winner — walk backwards until we find a valid one
        seasons_sorted = sorted(mdf['season'].unique().tolist(), key=str)
        last_winner = 'N/A'
        last_season_label = seasons_sorted[-1] if seasons_sorted else 'N/A'
        for ssn in reversed(seasons_sorted):
            ssn_matches = mdf[mdf['season'] == ssn]
            if winner_col in ssn_matches.columns:
                last_match = ssn_matches.iloc[-1]
                w = last_match.get(winner_col)
                if pd.notna(w) and str(w).strip():
                    last_winner = str(w)
                    last_season_label = str(ssn)
                    break

        # Total matches & seasons
        total_matches = int(len(mdf))
        total_seasons = len(seasons_sorted)

        # Most titles (team that won the last match of each season most often)
        last_per_season = mdf.groupby('season').tail(1)
        if winner_col in last_per_season.columns:
            titles = last_per_season[winner_col].dropna().value_counts()
            most_titles_team = str(titles.index[0]) if len(titles) else 'N/A'
            most_titles_count = int(titles.values[0]) if len(titles) else 0
        else:
            most_titles_team = 'N/A'
            most_titles_count = 0

        # Best strike rate (min 500 balls)
        batter_balls = df.groupby('batter').agg(runs=('batsman_runs', 'sum'), balls=('ball_in_over', 'count'))
        qualified = batter_balls[batter_balls['balls'] >= 500].copy()
        qualified['sr'] = (qualified['runs'] / qualified['balls'] * 100).round(2)
        best_sr = qualified['sr'].nlargest(1)
        best_sr_name = best_sr.index[0] if len(best_sr) else 'N/A'
        best_sr_val = float(best_sr.values[0]) if len(best_sr) else 0

        return {
            "success": True,
            "top_scorer": {"name": top_scorer_name, "runs": top_scorer_runs},
            "top_bowler": {"name": top_bowler_name, "wickets": top_bowler_wickets},
            "most_sixes": {"name": most_sixes_name, "count": most_sixes_count},
            "best_strike_rate": {"name": best_sr_name, "sr": best_sr_val},
            "last_season": {"season": str(last_season_label), "winner": str(last_winner)},
            "most_titles": {"team": most_titles_team, "count": most_titles_count},
            "total_matches": total_matches,
            "total_seasons": total_seasons,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# ROOT
# ============================================================================

@app.get("/")
def root():
    """Root endpoint with API documentation"""
    return {
        "name": "IPL Analytics API",
        "version": "1.0.0",
        "endpoints": {
            "health": "GET /api/health",
            "chat": "POST /api/chat?query=...",
            "player_stats": "GET /api/stats/player/{name}?season=2024",
            "team_stats": "GET /api/stats/team/{name}",
            "search_players": "GET /api/search/players?q=...",
            "search_teams": "GET /api/search/teams?q=...",
            "all_players": "GET /api/metadata/players",
            "all_teams": "GET /api/metadata/teams"
        },
        "docs": "/docs",
        "redoc": "/redoc"
    }

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
