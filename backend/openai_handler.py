"""
OpenAI LLM integration for natural language cricket analytics queries
"""

import json
import os
import pandas as pd
from typing import Dict, List, Tuple, Optional
from openai import OpenAI
from pathlib import Path
from difflib import SequenceMatcher
from data_loader import IPLDataLoader
from stats_engine import StatsEngine

class CricketChatbot:
    """
    Chatbot for parsing natural language cricket queries and returning analytics
    Supports queries like: "kohli vs bumrah in chinnaswamy stadium"
    """
    
    def __init__(self, matches_df, deliveries_df, api_key: Optional[str] = None):
        """Initialize chatbot with IPL data and OpenAI API"""
        self.matches_df = matches_df
        self.deliveries_df = deliveries_df
        self.stats_engine = StatsEngine(matches_df, deliveries_df)

        # Model selection (with environment variable override)
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        
        # Set OpenAI API key - strip whitespace and ensure it's valid
        if api_key:
            api_key_to_use = api_key.strip()
        elif os.getenv('OPENAI_API_KEY'):
            api_key_to_use = os.getenv('OPENAI_API_KEY').strip()
        else:
            raise ValueError("OpenAI API key not provided. Set OPENAI_API_KEY environment variable.")
        
        if not api_key_to_use or not api_key_to_use.startswith('sk-'):
            raise ValueError(f"Invalid API key format. Expected sk-... format, got: {api_key_to_use[:20] if api_key_to_use else 'empty'}")
        
        self.client = OpenAI(api_key=api_key_to_use)
        
        # Get all unique players and venues for context
        self.all_players = self._get_all_players()
        self.all_venues = self._get_all_venues()
        self.all_teams = self._get_all_teams()
        
        # Load player aliases for smart matching
        self.player_aliases = self._build_player_aliases()
        self.team_aliases = self._build_team_aliases()
        
        # Valid filter values
        self.VALID_MATCH_PHASES = ['powerplay', 'middle_overs', 'death_overs', 'opening', 'closing']
        self.VALID_MATCH_SITUATIONS = ['chasing', 'defending', 'pressure_chase', 'winning_position', 'batting_first']
        self.VALID_BOWLER_TYPES = ['fast_bowler', 'spin_bowler', 'left_arm', 'right_arm', 'pacer', 'spinner', 'pace']
        self.VALID_BATTER_ROLES = ['opener', 'middle_order', 'lower_order', 'finisher']
        self.VALID_VS_CONDITIONS = ['vs_pace', 'vs_spin', 'vs_left_arm', 'vs_right_arm']
        
        # Team name normalization mapping
        self.team_name_mapping = {
            'Royal Challengers Bangalore': 'Royal Challengers Bengaluru'
        }
    
    def _normalize_team_name(self, team_name: str) -> str:
        """Normalize team name for consistent display"""
        if not team_name or pd.isna(team_name):
            return team_name
        return self.team_name_mapping.get(team_name, team_name)
    
    def _validate_filter(self, filter_name: str, filter_value: Optional[str]) -> bool:
        """Validate that filter values are recognized"""
        if not filter_value:
            return True
        
        filter_value_lower = filter_value.lower().replace(' ', '_')
        
        if filter_name == 'match_phase':
            return filter_value_lower in self.VALID_MATCH_PHASES
        elif filter_name == 'match_situation':
            return filter_value_lower in self.VALID_MATCH_SITUATIONS
        elif filter_name == 'bowler_type':
            return filter_value_lower in self.VALID_BOWLER_TYPES
        elif filter_name == 'batter_role':
            return filter_value_lower in self.VALID_BATTER_ROLES
        elif filter_name == 'vs_conditions':
            return filter_value_lower in self.VALID_VS_CONDITIONS
        
        return True  # Other filters are always valid
    
    def _get_all_players(self) -> List[str]:
        """Extract all unique player names from dataset"""
        batters = self.deliveries_df['batter'].unique().tolist()
        bowlers = self.deliveries_df['bowler'].unique().tolist()
        return list(set(batters + bowlers))
    
    def _get_all_venues(self) -> List[str]:
        """Extract all unique venues from dataset"""
        return self.matches_df['venue'].unique().tolist()
    
    def _get_all_teams(self) -> List[str]:
        """Extract all unique teams from dataset"""
        teams = pd.concat([self.matches_df['team1'], self.matches_df['team2']]).unique()
        return teams.tolist()
    
    def _build_player_aliases(self) -> Dict[str, str]:
        """Load player name aliases from player_aliases.json"""
        try:
            aliases_file = Path(__file__).resolve().parent / "player_aliases.json"
            if aliases_file.exists():
                with open(aliases_file, 'r') as f:
                    data = json.load(f)
                
                # Store canonical aliases for later use
                self._canonical_aliases = data.get("aliases", {})
                
                # Build reverse mapping: alias -> [list of canonical names]
                # This allows handling cases where multiple players have the same alias
                alias_map = {}
                for canonical_name, alias_list in self._canonical_aliases.items():
                    for alias in alias_list:
                        alias_lower = alias.lower()
                        if alias_lower not in alias_map:
                            alias_map[alias_lower] = []
                        alias_map[alias_lower].append(canonical_name)
                
                return alias_map
        except Exception as e:
            print(f"Warning: Could not load player aliases: {e}")
        
        self._canonical_aliases = {}
        return {}
    
    def _build_team_aliases(self) -> Dict[str, str]:
        """Load team aliases from team_aliases.json"""
        try:
            # Try to load from team_aliases.json first
            aliases_file = Path(__file__).resolve().parent / "team_aliases.json"
            if aliases_file.exists():
                with open(aliases_file, 'r') as f:
                    data = json.load(f)
                
                # Build reverse mapping: alias -> canonical name
                alias_map = {}
                # team_aliases.json has structure: {"aliases": {"Team Name": [aliases...]}}
                team_data = data.get("aliases", data)  # Handle both formats
                
                for team_name, alias_list in team_data.items():
                    # alias_list is a list of aliases for this team
                    if isinstance(alias_list, list) and len(alias_list) > 0:
                        # Canonical name is the key itself (e.g., "Chennai Super Kings")
                        full_name = team_name
                        # Map all aliases to the full team name
                        for alias in alias_list:
                            alias_map[alias.lower()] = full_name
                
                return alias_map
        except Exception as e:
            print(f"Warning: Could not load team aliases: {e}")
        
        return {}
    
    def get_player_candidates(self, query_text: str) -> Dict[str, any]:
        """
        Resolve player name and return candidates with ambiguity detection.
        Returns: {
            'primary': 'Best Match Player Name',
            'candidates': ['Player1', 'Player2', ...],  # All matching players
            'is_ambiguous': True/False,
            'match_type': 'exact'|'alias'|'partial'|'fuzzy'
        }
        """
        import re
        query_lower = query_text.lower().strip()
        all_candidates = set()
        match_type = None
        primary = None
        
        # STEP 0: Handle first-name to initial mapping (e.g., "Virat" → "V")
        # Build a map of common first names to initials used in database
        first_name_to_initial = {}
        for player in self.all_players:
            if player and not pd.isna(player) and ' ' in player:
                parts = player.split()
                if len(parts[0]) == 1:  # First part is initial
                    first_initial = parts[0]
                    # Try to extract first name from last name using common patterns
                    # e.g., "Kohli" might be "Virat Kohli" → "V Kohli"
                    last_name = parts[1] if len(parts) > 1 else ""
                    if last_name:
                        first_name_to_initial.setdefault(last_name.lower(), []).append(player)
        
        # Check if query contains a first name that maps to an initial
        query_words = query_lower.split()
        modified_query = query_lower
        
        # Map of known first names to their abbreviated format + full names in database
        # Format: 'first_name': ('last_name_partial', 'exact_db_name_or_None')
        known_first_names = {
            # === INDIAN BATTERS ===
            'virat': ('kohli', 'V Kohli'),
            'rohit': ('sharma', 'RG Sharma'),
            'rishabh': ('pant', 'RR Pant'),
            'suresh': ('raina', 'SK Raina'),
            'shikhar': ('dhawan', 'S Dhawan'),
            'ajinkya': ('rahane', 'AM Rahane'),
            'shreyas': ('iyer', 'SS Iyer'),
            'manish': ('pandey', 'MK Pandey'),
            'ambati': ('rayudu', 'AT Rayudu'),
            'prithvi': ('shaw', 'PP Shaw'),
            'ruturaj': ('gaikwad', 'RD Gaikwad'),
            'suryakumar': ('yadav', 'SA Yadav'),
            'mayank': ('agarwal', 'MA Agarwal'),
            'sanju': ('samson', 'SV Samson'),
            'devdutt': ('padikkal', 'D Padikkal'),
            'yashasvi': ('jaiswal', 'YBK Jaiswal'),
            'venkatesh': ('iyer', 'VR Iyer'),
            'dinesh': ('karthik', 'KD Karthik'),
            'parthiv': ('patel', 'PA Patel'),
            'virender': ('sehwag', 'V Sehwag'),
            'gautam': ('gambhir', 'G Gambhir'),
            'sachin': ('tendulkar', 'SR Tendulkar'),
            'rahul': ('dravid', 'R Dravid'),
            'sourav': ('ganguly', 'SC Ganguly'),
            'shubman': ('gill', 'Shubman Gill'),
            'ishan': ('kishan', 'Ishan Kishan'),
            'karun': ('nair', 'KK Nair'),
            'rajat': ('patidar', 'RM Patidar'),
            'ayush': ('badoni', 'A Badoni'),
            'tilak': ('varma', 'Tilak Varma'),
            'nitish': ('rana', 'N Rana'),
            'kedar': ('jadhav', 'KM Jadhav'),
            'wriddhiman': ('saha', 'WP Saha'),
            'robin': ('uthappa', 'RV Uthappa'),
            # === INDIAN BOWLERS ===
            'jasprit': ('bumrah', 'JJ Bumrah'),
            'ravichandran': ('ashwin', 'R Ashwin'),
            'ravindra': ('jadeja', 'RA Jadeja'),
            'yuzvendra': ('chahal', 'Y Chahal'),
            'bhuvneshwar': ('kumar', 'B Kumar'),
            'hardik': ('pandya', 'HH Pandya'),
            'krunal': ('pandya', 'KH Pandya'),
            'axar': ('patel', 'AR Patel'),
            'harshal': ('patel', 'HV Patel'),
            'shardul': ('thakur', 'SN Thakur'),
            'deepak': ('chahar', 'DL Chahar'),
            'ishant': ('sharma', 'I Sharma'),
            'umesh': ('yadav', 'UT Yadav'),
            'zaheer': ('khan', 'Z Khan'),
            'amit': ('mishra', 'A Mishra'),
            'ashish': ('nehra', 'A Nehra'),
            'irfan': ('pathan', 'IK Pathan'),
            'yusuf': ('pathan', 'YK Pathan'),
            'praveen': ('kumar', 'P Kumar'),
            'piyush': ('chawla', 'PP Chawla'),
            'kuldeep': ('yadav', 'Kuldeep Yadav'),
            'harbhajan': ('singh', 'Harbhajan Singh'),
            'anrich': ('nortje', 'A Nortje'),
            'arshdeep': ('singh', 'Arshdeep Singh'),
            'varun': ('chakravarthy', 'CV Varun'),
            'washington': ('sundar', 'Washington Sundar'),
            'avesh': ('khan', 'Avesh Khan'),
            'anil': ('kumble', 'A Kumble'),
            'dhawal': ('kulkarni', 'DS Kulkarni'),
            # === INDIAN ALL-ROUNDERS ===
            'yuvraj': ('singh', 'Yuvraj Singh'),
            'abhishek': ('sharma', 'Abhishek Sharma'),
            'shivam': ('dube', 'S Dube'),
            'shahrukh': ('khan', 'M Shahrukh Khan'),
            # === OVERSEAS BATTERS ===
            'chris': ('gayle', 'CH Gayle'),
            'david': ('warner', 'DA Warner'),
            'shane': ('watson', 'SR Watson'),
            'faf': ('du plessis', 'F du Plessis'),
            'quinton': ('de kock', 'Q de Kock'),
            'glenn': ('maxwell', 'GJ Maxwell'),
            'jos': ('buttler', 'JC Buttler'),
            'jonny': ('bairstow', 'JM Bairstow'),
            'kane': ('williamson', 'KS Williamson'),
            'heinrich': ('klaasen', 'H Klaasen'),
            'phil': ('salt', 'PD Salt'),
            'steve': ('smith', 'SPD Smith'),
            'brendon': ('mccullum', 'BB McCullum'),
            'kevin': ('pietersen', 'KP Pietersen'),
            'adam': ('gilchrist', 'AC Gilchrist'),
            'ricky': ('ponting', 'RT Ponting'),
            'michael': ('hussey', 'MEK Hussey'),
            'matthew': ('hayden', 'ML Hayden'),
            'eoin': ('morgan', 'EJG Morgan'),
            'aaron': ('finch', 'AJ Finch'),
            'aiden': ('markram', 'AK Markram'),
            'devon': ('conway', 'DP Conway'),
            'liam': ('livingstone', 'LS Livingstone'),
            'shimron': ('hetmyer', 'SO Hetmyer'),
            'jacques': ('kallis', 'JH Kallis'),
            'mahela': ('jayawardene', 'DPMD Jayawardene'),
            'kumar': ('sangakkara', 'KC Sangakkara'),
            'sanath': ('jayasuriya', 'ST Jayasuriya'),
            'tillakaratne': ('dilshan', 'TM Dilshan'),
            'harry': ('brook', 'HC Brook'),
            'ben': ('stokes', 'BA Stokes'),
            'marcus': ('stoinis', 'MP Stoinis'),
            'nicholas': ('pooran', 'N Pooran'),
            'martin': ('guptill', 'MJ Guptill'),
            'ross': ('taylor', 'LRPL Taylor'),
            'kusal': ('mendis', 'BKG Mendis'),
            # === OVERSEAS BOWLERS ===
            'lasith': ('malinga', 'SL Malinga'),
            'dale': ('steyn', 'DW Steyn'),
            'kagiso': ('rabada', 'K Rabada'),
            'pat': ('cummins', 'PJ Cummins'),
            'mitchell': ('starc', 'MA Starc'),
            'trent': ('boult', 'TA Boult'),
            'josh': ('hazlewood', 'JR Hazlewood'),
            'jofra': ('archer', 'JC Archer'),
            'tim': ('southee', 'TG Southee'),
            'lockie': ('ferguson', 'LH Ferguson'),
            'brett': ('lee', 'B Lee'),
            'morne': ('morkel', 'M Morkel'),
            'shaun': ('pollock', 'SM Pollock'),
            'nathan': ('coulter-nile', 'NM Coulter-Nile'),
            'matheesha': ('pathirana', 'M Pathirana'),
            'wanindu': ('hasaranga', 'PWH de Silva'),
            'maheesh': ('theekshana', 'M Theekshana'),
            'nuwan': ('kulasekara', 'KMDN Kulasekara'),
            'chaminda': ('vaas', 'WPUJC Vaas'),
            'imran': ('tahir', 'Imran Tahir'),
            'mustafizur': ('rahman', 'Mustafizur Rahman'),
            'fazalhaq': ('farooqi', 'Fazalhaq Farooqi'),
            # === OVERSEAS ALL-ROUNDERS ===
            'andre': ('russell', 'AD Russell'),
            'kieron': ('pollard', 'KA Pollard'),
            'dwayne': ('bravo', 'DJ Bravo'),
            'sunil': ('narine', 'SP Narine'),
            'moeen': ('ali', 'MM Ali'),
            'sam': ('curran', 'SM Curran'),
            'carlos': ('brathwaite', 'CR Brathwaite'),
            'darren': ('sammy', 'DJG Sammy'),
            'jason': ('holder', 'JO Holder'),
            'angelo': ('mathews', 'AD Mathews'),
            'thisara': ('perera', 'NLTC Perera'),
            'shakib': ('al hasan', 'Shakib Al Hasan'),
            'rashid': ('khan', 'Rashid Khan'),
            'colin': ('de grandhomme', 'C de Grandhomme'),
            'jake': ('fraser-mcgurk', 'J Fraser-McGurk'),
            'marco': ('jansen', 'D Jansen'),
            # === MS DHONI (special - already abbreviated) ===
            'ms': ('dhoni', 'MS Dhoni'),
            'mahendra': ('dhoni', 'MS Dhoni'),
        }
        
        # Sort by length descending so longer first names match before shorter ones
        # (e.g., "bhuvneshwar" before "kumar", "mahendra" before "ms")
        sorted_first_names = sorted(known_first_names.items(), key=lambda x: -len(x[0]))
        query_words_set = set(query_lower.split())
        
        # TWO-PASS approach:
        # Pass 1: Find entries where BOTH first name AND last name are in query (highest confidence)
        # Pass 2: Find entries where only first name is in query (lower confidence)
        
        best_match = None
        best_match_score = 0  # 2 = both fname+lname, 1 = fname only
        
        for fname, (lname_partial, exact_name) in sorted_first_names:
            # Skip very short first names (2 chars or less) that could cause false positives
            # e.g., "ms" could match many things
            if len(fname) <= 2 and fname not in query_words_set:
                continue
            
            # Use WORD BOUNDARY matching
            if fname in query_words_set:
                # Check if last name is also in the query
                lname_words = lname_partial.lower().split() if lname_partial else []
                lname_in_query = any(lw in query_words_set for lw in lname_words) if lname_words else False
                
                if lname_in_query:
                    # Both first and last name match - highest confidence
                    score = 2 + len(fname)  # Longer first name = better match
                elif not lname_in_query and best_match_score >= 2:
                    # We already have a better match (both names), skip this fname-only match
                    continue
                else:
                    score = 1 + len(fname) * 0.01  # fname-only match
                
                if score > best_match_score:
                    best_match_score = score
                    best_match = (fname, lname_partial, exact_name)
        
        if best_match:
            fname, lname_partial, exact_name = best_match
            if exact_name and exact_name in self.all_players:
                primary = exact_name
                all_candidates.add(exact_name)
                match_type = 'first_name_mapping'
            else:
                # Fall back to partial match
                for player in self.all_players:
                    if player and not pd.isna(player):
                        player_lower = player.lower()
                        player_parts = player_lower.split()
                        
                        if len(player_parts) >= 2 and lname_partial in player_parts[-1]:
                            all_candidates.add(player)
                            if not primary:
                                primary = player
                                match_type = 'first_name_mapping'
        
        if primary:
            return {
                'primary': primary,
                'candidates': list(all_candidates),
                'is_ambiguous': len(all_candidates) > 1,
                'match_type': match_type
            }
        
        # STEP 1: Check for longest-match-first in aliases (PRIORITY!)
        alias_matches = []
        for alias, players_list in self.player_aliases.items():
            if alias in query_lower:
                # Skip single-character aliases unless exact match
                if len(alias) == 1 and alias not in [query_lower]:
                    continue
                
                for full_name in players_list:
                    player_alias_count = len(self._canonical_aliases.get(full_name, []))
                    alias_matches.append((alias, full_name, len(alias), player_alias_count))
        
        if alias_matches:
            # Sort by: 1) alias length (longest first), 2) player alias count (more popular)
            alias_matches.sort(key=lambda x: (-x[2], -x[3]))
            best_alias_match = alias_matches[0][1]
            best_alias_len = alias_matches[0][2]
            match_type = 'alias'
            
            # Collect all players from long aliases (>3 chars to avoid noise)
            for alias, player, alias_len, _ in alias_matches:
                if alias_len > 3:
                    all_candidates.add(player)
            
            if not all_candidates:
                all_candidates.add(best_alias_match)
            
            primary = best_alias_match
        else:
            # STEP 2: Exact word match (e.g., "Smith" matches last name)
            exact_matches = []
            query_words = query_lower.split()
            for player in self.all_players:
                if player and not pd.isna(player):
                    player_lower = player.lower()
                    player_words = player_lower.split()
                    # Check if any query word exactly matches a player word
                    for qword in query_words:
                        if len(qword) > 2 and qword in player_words:
                            # Boost score if full query is in player name
                            score = len(query_lower) / len(player_lower)
                            exact_matches.append((player, score, 'word_match'))
            
            if exact_matches:
                # Prefer exact word matches over fuzzy
                exact_matches.sort(key=lambda x: (-x[1], -len(self.deliveries_df[
                    (self.deliveries_df['batter'] == x[0]) | 
                    (self.deliveries_df['bowler'] == x[0])
                ])))
                
                best_player = exact_matches[0][0]
                best_score = exact_matches[0][1]
                primary = best_player
                match_type = 'word_match'
                
                # Collect similar-scoring candidates
                for player, score, _ in exact_matches:
                    if score >= (best_score - 0.15):
                        all_candidates.add(player)
            else:
                # STEP 3: Partial substring matches (but require meaningful length)
                partial_matches = []
                for player in self.all_players:
                    if player and not pd.isna(player):
                        player_lower = player.lower()
                        # Only if query is substantial (>3 chars) and in player name
                        if len(query_lower) > 3 and query_lower in player_lower:
                            match_length = len(query_lower)
                            player_length = len(player_lower)
                            score = match_length / player_length
                            partial_matches.append((player, score))
                
                if not partial_matches:
                    # STEP 4: Fuzzy matching for typos (using difflib)
                    from difflib import SequenceMatcher, get_close_matches
                    
                    # Try fuzzy matching with a threshold
                    # Get close matches for the whole query
                    all_player_names = [p for p in self.all_players if p and not pd.isna(p)]
                    fuzzy_matches = get_close_matches(query_lower, 
                                                     [p.lower() for p in all_player_names],
                                                     n=5, cutoff=0.6)
                    
                    if fuzzy_matches:
                        # Map back to original player names
                        for i, player_lower in enumerate(all_player_names):
                            if player_lower in fuzzy_matches:
                                score = SequenceMatcher(None, query_lower, player_lower).ratio()
                                partial_matches.append((all_player_names[i], score))
                    
                    if not partial_matches:
                        return {
                            'primary': None,
                            'candidates': [],
                            'is_ambiguous': False,
                            'match_type': None
                        }
                
                partial_matches.sort(key=lambda x: (-x[1], -len(self.deliveries_df[
                    (self.deliveries_df['batter'] == x[0]) | 
                    (self.deliveries_df['bowler'] == x[0])
                ])))
                
                best_player = partial_matches[0][0]
                best_score = partial_matches[0][1]
                primary = best_player
                # Set match_type to 'fuzzy' if fuzzy matching was just done
                if match_type != 'partial':
                    match_type = 'fuzzy'
                
                # Collect similar-scoring candidates (within 10% of best)
                for player, score in partial_matches:
                    if score >= (best_score - 0.1):
                        all_candidates.add(player)
        
        # Convert to sorted list - PRIORITIZE BY POPULARITY (most matches first)
        # Calculate appearance count for each candidate
        candidates_with_popularity = []
        for candidate in all_candidates:
            appearance_count = len(self.deliveries_df[
                (self.deliveries_df['batter'] == candidate) | 
                (self.deliveries_df['bowler'] == candidate)
            ])
            candidates_with_popularity.append((candidate, appearance_count))
        
        # Sort by appearance count (descending) - most popular first
        candidates_with_popularity.sort(key=lambda x: -x[1])
        candidates_list = [c[0] for c in candidates_with_popularity]
        
        # Update primary to the most popular candidate only if no explicit primary set
        if not primary and candidates_list:
            primary = candidates_list[0]
        elif primary not in candidates_list and candidates_list:
            # Make sure primary is in the candidates list
            if primary not in candidates_list:
                candidates_list.insert(0, primary)
        
        is_ambiguous = len(candidates_list) > 1
        
        return {
            'primary': primary,
            'candidates': candidates_list,
            'is_ambiguous': is_ambiguous,
            'match_type': match_type
        }

    def _resolve_player_name(self, query_text: str) -> Optional[str]:
        """Intelligently resolve player name from query using aliases and fuzzy matching"""
        result = self.get_player_candidates(query_text)
        return result.get('primary')
    
    def _resolve_multiple_players(self, query_text: str, limit: int = 2) -> List[str]:
        """Resolve multiple player names from a query (for comparison queries)"""
        players = []
        query_lower = query_text.lower()
        
        # Try to find common comparison separators
        separators = ['vs', 'versus', 'and', 'compare', 'vs.']
        parts = query_text
        
        for sep in separators:
            if sep in query_lower:
                parts = query_text.split(sep, 1)
                break
        
        # Try to resolve each part as a player
        if isinstance(parts, str):
            parts = [parts]
        
        for part in parts[:limit]:
            player = self._resolve_player_name(part)
            if player:
                players.append(player)
        
        return players
    
    def _resolve_team_name(self, query_text: str) -> Optional[str]:
        """Intelligently resolve team name from query using aliases - with smart word boundary matching"""
        import re
        query_lower = query_text.lower()
        
        # Strategy: 1) Exact word match, 2) Full phrase match, 3) Substring match (for short aliases only)
        # This prevents "mi" from matching inside "miller"
        
        # STEP 1: Check for exact word matches (space-bounded) for aliases
        # Examples: "mi" (full word), "mumbai indians" (phrase), "rcb" (full word)
        for alias, full_name in self.team_aliases.items():
            # Check if alias is a complete word/phrase in the query
            # Use word boundaries: \b for word start/end, or space boundaries
            if alias in [query_lower]:  # Exact match
                return full_name
            # Check if alias is a complete word in the query (surrounded by spaces or at boundaries)
            pattern = r'(^|\s)' + re.escape(alias) + r'(\s|$)'
            if re.search(pattern, query_lower):
                return full_name
        
        # STEP 2: Check for full team name matches
        for team in self.all_teams:
            if team and not pd.isna(team):
                team_lower = team.lower()
                if team_lower in [query_lower]:  # Exact match
                    return team
                # Check if team name is present as a complete phrase
                if team_lower in query_lower and ' ' in team_lower:
                    return team
        
        # STEP 3: Only check substring matches for longer queries and known abbreviations
        # Short abbreviations (mi, rcb, etc.) should NOT match via substring
        # to avoid false positives like "mi" in "miller"
        long_aliases = {alias: team for alias, team in self.team_aliases.items() if len(alias) > 3}
        for alias, full_name in long_aliases.items():
            if alias in query_lower:
                return full_name
        
        # Long team names can have substring matches
        for team in self.all_teams:
            if team and not pd.isna(team) and len(team) > 5:
                team_lower = team.lower()
                if team_lower in query_lower:
                    return team
        
        return None
    
    def _extract_team_name_with_gpt(self, query: str) -> Optional[str]:
        """Extract team name from query using GPT when pattern matching fails"""
        try:
            prompt = f"""Extract the IPL team name from this query. Respond with ONLY the team name or null.

Query: "{query}"

Valid teams: {', '.join(self.all_teams)}

Respond with just the team name (e.g., "Chennai Super Kings") or null if no team mentioned."""
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=50
            )
            
            team_name = response.choices[0].message.content.strip()
            if team_name.lower() != 'null' and team_name:
                # Try to canonicalize the team name
                return self._get_canonical_team_name(team_name)
            return None
        except Exception:
            return None
    
    def _extract_filter_keywords(self, query: str) -> Dict:
        """
        Extract ALL filter keywords from query text using comprehensive pattern matching.
        Supports: match_phase, match_situation, bowler_type, batter_role, vs_conditions,
                  ground, handedness, year/season, inning, and home/away filters.
        """
        query_lower = query.lower()
        filters = {}
        
        # ===== MATCH PHASE FILTERS =====
        if any(word in query_lower for word in ['powerplay', 'power play', '0-6', 'first 6']):
            filters['match_phase'] = 'powerplay'
        elif any(word in query_lower for word in ['middle overs', 'middle overs', 'middle phase']):
            filters['match_phase'] = 'middle_overs'
        elif any(word in query_lower for word in ['death', 'death overs', 'final overs', 'last overs']):
            filters['match_phase'] = 'death_overs'
        elif any(word in query_lower for word in ['opening', 'first 3 overs', 'start']):
            filters['match_phase'] = 'opening'
        elif any(word in query_lower for word in ['closing', 'last 3 overs', 'final phase']):
            filters['match_phase'] = 'closing'
        
        # ===== MATCH SITUATION FILTERS =====
        # Check specific situations FIRST before generic ones (pressure chase before chase)
        if any(word in query_lower for word in ['pressure chase', 'tight chase']):
            filters['match_situation'] = 'pressure_chase'
        elif any(word in query_lower for word in ['chasing', 'chase', 'while chasing']):
            filters['match_situation'] = 'chasing'
        elif any(word in query_lower for word in ['defending', 'defend', 'defended']):
            filters['match_situation'] = 'defending'
        elif any(word in query_lower for word in ['winning', 'winning position']):
            filters['match_situation'] = 'winning_position'
        elif any(word in query_lower for word in ['batting first', 'batting 1st', 'bat first']):
            filters['match_situation'] = 'batting_first'
        
        # ===== BATTER ROLE FILTERS =====
        if any(word in query_lower for word in ['opener', 'opening batter', 'open the batting']):
            filters['batter_role'] = 'opener'
        elif any(word in query_lower for word in ['middle order', 'middle-order', 'middle batsman']):
            filters['batter_role'] = 'middle_order'
        elif any(word in query_lower for word in ['lower order', 'lower-order', 'tail-ender']):
            filters['batter_role'] = 'lower_order'
        elif any(word in query_lower for word in ['finisher', 'finishing', 'death batter']):
            filters['batter_role'] = 'finisher'
        
        # ===== VS CONDITIONS KEYWORDS - Check FIRST before bowler_type =====
        # This prevents "left arm pace" from being detected as both vs_left_arm AND bowler_type: pace
        # Spin + arm combinations (most specific, check first) - support plural forms
        vs_conditions_set = False
        if any(word in query_lower for word in ['left arm spin', 'left-arm spin', 'vs left arm spinner', 'against left arm spinner', 'left arm spinners']):
            filters['vs_conditions'] = 'vs_left_arm_spin'
            vs_conditions_set = True
        elif any(word in query_lower for word in ['right arm spin', 'right-arm spin', 'vs right arm spinner', 'against right arm spinner', 'right arm spinners']):
            filters['vs_conditions'] = 'vs_right_arm_spin'
            vs_conditions_set = True
        elif any(word in query_lower for word in ['vs off spin', 'against off spin', 'vs offspinner', 'off spinner', 'off spinners']):
            filters['vs_conditions'] = 'vs_off_spin'
            vs_conditions_set = True
        elif any(word in query_lower for word in ['vs leg spin', 'against leg spin', 'vs legspinner', 'leg spinner', 'leg spinners']):
            filters['vs_conditions'] = 'vs_leg_spin'
            vs_conditions_set = True
        # Compound arm+pace patterns (check before generic pace)
        elif any(word in query_lower for word in ['left arm pace', 'left-arm pace', 'vs left arm pace', 'against left arm pace']):
            filters['vs_conditions'] = 'vs_left_arm'
            vs_conditions_set = True
        elif any(word in query_lower for word in ['right arm pace', 'right-arm pace', 'vs right arm pace', 'against right arm pace']):
            filters['vs_conditions'] = 'vs_right_arm'
            vs_conditions_set = True
        # General vs conditions (only if compound patterns didn't match)
        elif any(word in query_lower for word in ['vs pace', 'against pace', 'vs fast']):
            filters['vs_conditions'] = 'vs_pace'
            vs_conditions_set = True
        elif any(word in query_lower for word in ['vs spin', 'against spin']):
            filters['vs_conditions'] = 'vs_spin'
            vs_conditions_set = True
        elif any(word in query_lower for word in ['vs left arm', 'against left arm']):
            filters['vs_conditions'] = 'vs_left_arm'
            vs_conditions_set = True
        elif any(word in query_lower for word in ['vs right arm', 'against right arm']):
            filters['vs_conditions'] = 'vs_right_arm'
            vs_conditions_set = True
        
        # ===== BOWLING TYPE FILTERS - Only check if vs_conditions not already set =====
        # This prevents "left arm pace" from being detected as bowler_type: pace when it's a vs_condition
        if not vs_conditions_set:
            if any(word in query_lower for word in ['pacer', 'pace', 'fast bowler', 'fast', 'pace bowler', 'pacers']):
                filters['bowler_type'] = 'pace'
            elif any(word in query_lower for word in ['spinner', 'spin', 'spin bowler', 'spinners']):
                filters['bowler_type'] = 'spin'
            elif any(word in query_lower for word in ['left arm', 'left-arm', 'left arm fast', 'left arm bowler']):
                filters['bowler_type'] = 'left_arm'
            elif any(word in query_lower for word in ['right arm', 'right-arm', 'right arm fast', 'right arm bowler']):
                filters['bowler_type'] = 'right_arm'
        
        # ===== HANDEDNESS FILTERS =====
        if any(word in query_lower for word in ['left-hand', 'left handed', 'left hander', 'lhb', 'vs left hand']):
            filters['handedness'] = 'left_handed'
        elif any(word in query_lower for word in ['right-hand', 'right handed', 'right hander', 'rhb', 'vs right hand']):
            filters['handedness'] = 'right_handed'
        
        # ===== INNING FILTERS - Support both singular and plural forms =====
        if any(word in query_lower for word in ['inning 1', 'first inning', 'first innings', 'innings 1', 'inning one']):
            filters['inning'] = 1
        elif any(word in query_lower for word in ['inning 2', 'second inning', 'second innings', 'innings 2', 'inning two']):
            filters['inning'] = 2
        
        # ===== YEAR/SEASON FILTERS =====
        # Extract 4-digit years (2008-2025 for IPL)
        import re
        years = re.findall(r'\b(20\d{2})\b', query)
        if years:
            filters['seasons'] = [int(y) for y in years if 2008 <= int(y) <= 2025]
        elif any(phrase in query_lower for phrase in ['this season', 'current season', 'this year', 'current year']):
            filters['seasons'] = [2025]
        elif 'last season' in query_lower or 'previous season' in query_lower:
            filters['seasons'] = [2024]
        
        # ===== GROUND/VENUE FILTERS =====
        # Check for ground names - first try exact matches with known venues
        venues_to_check = [
            ('wankhede', 'Wankhede Stadium'),
            ('chinnaswamy', 'M Chinnaswamy Stadium'),
            ('arun jaitley', 'Arun Jaitley Stadium'),
            ('feroz shah kotla', 'Arun Jaitley Stadium'),
            ('eden gardens', 'Eden Gardens'),
            ('chidambaram', 'MA Chidambaram Stadium'),
            ('rajiv gandhi', 'Rajiv Gandhi International Stadium'),
            ('narendra modi', 'Narendra Modi Stadium'),
            ('sardar patel', 'Narendra Modi Stadium'),
            ('motera', 'Narendra Modi Stadium'),
            ('sawai mansingh', 'Sawai Mansingh Stadium'),
            ('dy patil', 'Dr DY Patil Sports Academy'),
            ('bindra', 'Punjab Cricket Association IS Bindra Stadium'),
            ('mohali', 'Punjab Cricket Association IS Bindra Stadium'),
            ('reddy', 'Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium'),
            ('visakhapatnam', 'Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium'),
            ('arun nagar', 'Arun Nagar Stadium'),
            ('maharashtra cricket', 'Maharashtra Cricket Association Stadium'),
            ('pune', 'Maharashtra Cricket Association Stadium'),
            ('bharat ratna', 'Bharat Ratna Rajiv Gandhi Intl'),
            ('chepauk', 'MA Chidambaram Stadium'),
            ('uppal', 'Rajiv Gandhi International Stadium'),
            ('hyderabad', 'Rajiv Gandhi International Stadium'),
            ('ahmedabad', 'Narendra Modi Stadium'),
            ('jaipur', 'Sawai Mansingh Stadium'),
            ('mumbai', 'Wankhede Stadium'),
            ('bangalore', 'M Chinnaswamy Stadium'),
            ('bengaluru', 'M Chinnaswamy Stadium'),
            ('delhi', 'Arun Jaitley Stadium'),
            ('kolkata', 'Eden Gardens'),
            ('chennai', 'MA Chidambaram Stadium'),
        ]
        
        for venue_keyword, canonical_venue in venues_to_check:
            if venue_keyword in query_lower:
                filters['ground'] = canonical_venue
                break
        
        # ===== HOME/AWAY FILTERS =====
        if any(word in query_lower for word in ['home', 'at home', 'home ground']):
            filters['match_type'] = 'home'
        elif any(word in query_lower for word in ['away', 'away game', 'away match']):
            filters['match_type'] = 'away'
        
        # ===== TIME PERIOD FILTERS =====
        # Extract "last N matches", "last N innings", "last season", "recent"
        import re
        if 'recent' in query_lower or 'current' in query_lower or 'now' in query_lower:
            filters['time_period'] = 'recent'
        elif 'last season' in query_lower:
            filters['time_period'] = 'last season'
        elif 'all time' in query_lower or 'career' in query_lower:
            filters['time_period'] = 'all time'
        else:
            # Look for "last N matches/innings" pattern - supports: matches, match, innings, inning, games
            match_pattern = re.search(r'last\s+(\d+)\s+(match(?:es)?|innings?|games?)', query_lower)
            if match_pattern:
                number = match_pattern.group(1)
                period_type = match_pattern.group(2)
                filters['time_period'] = f"last {number} {period_type}"
        
        return filters
    
    def _is_general_cricket_question(self, query_lower: str) -> bool:
        """Detect if a query is a general/team/ranking question that should NOT
        be resolved to a specific player via fuzzy matching."""
        general_indicators = [
            'who won', 'which team', 'most successful', 'best team', 'trophy',
            'trophies', 'title', 'titles', 'champion', 'championship',
            'orange cap', 'purple cap', 'how many teams', 'all teams',
            'ipl winner', 'ipl winners', 'won ipl', 'won the ipl',
            'best batsman in ipl', 'best bowler in ipl', 'best all rounder',
            'most successful team', 'most successful player',
            'highest run scorer in ipl', 'leading run scorer', 'leading wicket taker',
            'most valuable player', 'mvp', 'player of the tournament',
            'how many seasons', 'ipl history',
            'best economy in ipl', 'best strike rate in ipl',
            'best average in ipl', 'best bowling in ipl',
            'fastest century in ipl', 'fastest fifty in ipl',
            'most catches in ipl', 'most stumpings in ipl',
            'youngest player', 'oldest player', 'most expensive player',
            'highest paid', 'most runs in ipl', 'most wickets in ipl',
            'most sixes in ipl', 'most fours in ipl',
            'most ducks in ipl', 'most hat tricks in ipl',
        ]
        return any(indicator in query_lower for indicator in general_indicators)

    def _classify_with_llm(self, query: str) -> 'Optional[Dict]':
        """Use LLM to classify query intent and extract entities.
        This is the primary classifier for natural language queries."""
        
        try:
            prompt = (
                'You are an expert IPL cricket analytics assistant. Parse and classify this query.\n\n'
                f'QUERY: "{query}"\n\n'
                'AVAILABLE QUERY TYPES (pick the BEST match):\n'
                '- "team_stats": Questions about teams: titles won, matches, wins, losses, win%, team rankings, most successful team, which team won IPL, how many times team won. Use ranking_metric="best_team" for comparing all teams.\n'
                '- "records": Record queries: highest score, most runs, most wickets, fastest century, best bowling figures, most catches, most sixes, most ducks, most hat tricks, most maidens, centuries by a player\n'
                '- "rankings": Leaderboard/top-N queries: top batsmen, best economy, highest strike rate, leading wicket takers, top run scorers, orange cap, purple cap\n'
                '- "player_stats": Stats for a specific named player: Kohli stats, Bumrah performance, player in specific conditions\n'
                '- "head_to_head": Comparing two specific players against each other (ball-by-ball): Kohli vs Bumrah\n'
                '- "player_comparison": Career comparison of two players side by side\n'
                '- "trends": Recent form/trend over N matches/innings: last 5 innings, recent performance trend\n'
                '- "debut_match": When did player debut: first match, IPL debut\n'
                '- "last_match": Players most recent match\n'
                '- "weakness": Player weaknesses: weak against spin, struggles vs pace\n'
                '- "strength": Player strengths: strong against pace, excels in powerplay\n'
                '- "strike_rate": Player strike rate analysis in detail\n'
                '- "economy_rate": Bowler economy rate analysis in detail\n'
                '- "powerplay_performance": Performance in powerplay overs (1-6)\n'
                '- "death_overs_performance": Performance in death overs (16-20)\n'
                '- "mom_ranking": Most man of the match awards overall top list\n'
                '- "mom_player": Man of the match count for a specific player\n'
                '- "mom_season": Man of the match in a specific season\n'
                '- "mom_final": Man of the match in IPL finals\n'
                '- "form_guide": Current form assessment for a player\n'
                '- "ground_insights": Player stats at a specific venue/ground\n'
                '- "comparative_analysis": Detailed comparison of two players with filters\n'
                '- "predictions": Match predictions or lineup suggestions\n\n'
                'TEAM NAME ALIASES:\n'
                'CSK=Chennai Super Kings, MI=Mumbai Indians, RCB=Royal Challengers Bangalore,\n'
                'KKR=Kolkata Knight Riders, DC=Delhi Capitals, SRH=Sunrisers Hyderabad,\n'
                'RR=Rajasthan Royals, PBKS=Punjab Kings, GT=Gujarat Titans, LSG=Lucknow Super Giants\n\n'
                'CRITICAL RULES:\n'
                '1. "who won most IPL trophies/titles/championships" -> query_type="team_stats", ranking_metric="best_team", NO player\n'
                '2. "most successful IPL team" -> query_type="team_stats", ranking_metric="best_team"\n'
                '3. "how many times has CSK won IPL" -> query_type="team_stats", opposition_team="Chennai Super Kings"\n'
                '4. "orange cap winner 2024" -> query_type="rankings", ranking_metric="runs", seasons=[2024]\n'
                '5. "purple cap winner" -> query_type="rankings", ranking_metric="wickets"\n'
                '6. "best batsman in IPL" or "best batsman in IPL history" -> query_type="rankings", ranking_metric="runs"\n'
                '7. "best bowler in IPL" -> query_type="rankings", ranking_metric="wickets"\n'
                '8. "best all rounder in IPL" -> query_type="rankings", ranking_metric="runs"\n'
                '9. "who scored fastest century" -> query_type="records", record_type="fastest_century"\n'
                '10. "most catches in IPL" -> query_type="records", record_type="most_catches"\n'
                '11. "bumrah wickets" or "bumrah bowling stats" -> query_type="player_stats", player1="JJ Bumrah"\n'
                '12. "top 10 run scorers" -> query_type="rankings", ranking_metric="runs"\n'
                '13. "who won IPL 2024" -> query_type="team_stats", seasons=[2024], ranking_metric="titles"\n'
                '14. Resolve common player names: Kohli=V Kohli, Bumrah=JJ Bumrah, Dhoni=MS Dhoni, Rohit=RG Sharma, ABD=AB de Villiers, Gayle=CH Gayle, Chahal=YS Chahal, Jadeja=RA Jadeja, Raina=SK Raina, Warner=DA Warner, Pant=RR Pant, Russell=AD Russell\n'
                '15. Do NOT put a player name if the question is about teams, rankings, or general IPL info\n'
                '16. "how many centuries has Kohli scored" -> query_type="records", record_type="centuries", player1="V Kohli"\n'
                '17. For season references: "this season"/"current season" -> seasons=[2025], "last season" -> seasons=[2024]\n\n'
                'Return ONLY valid JSON (no markdown, no code fences):\n'
                '{\n'
                '    "query_type": "one of the types listed above",\n'
                '    "player1": "canonical player name or null",\n'
                '    "player2": "second player or null",\n'
                '    "opposition_team": "full team name or null",\n'
                '    "seasons": [2024] or null,\n'
                '    "ranking_metric": "runs|wickets|economy|strike_rate|average|sixes|best_team|titles or null",\n'
                '    "record_type": "highest_score|most_runs|most_wickets|most_sixes|most_fours|best_figures|fastest_fifty|fastest_century|most_catches|most_ducks|most_hat_tricks|most_fifties|most_centuries|most_maidens|most_dot_balls|centuries|highest_team_score|lowest_score or null",\n'
                '    "match_phase": "powerplay|middle_overs|death_overs or null",\n'
                '    "match_situation": "batting_first|chasing or null",\n'
                '    "bowler_type": "pace|spin|left_arm|right_arm or null",\n'
                '    "vs_conditions": "vs_pace|vs_spin|vs_left_arm|vs_right_arm or null",\n'
                '    "ground": "venue name or null",\n'
                '    "handedness": "left_handed|right_handed or null",\n'
                '    "inning": null,\n'
                '    "match_type": "home|away or null",\n'
                '    "time_period": "time period or null",\n'
                '    "batter_role": "opener|middle_order|lower_order|finisher or null",\n'
                '    "form_filter": null,\n'
                '    "comparison_type": null,\n'
                '    "player_list": null,\n'
                '    "venue": null,\n'
                '    "interpretation": "brief description of what user wants"\n'
                '}'
            )
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500
            )
            
            response_text = response.choices[0].message.content.strip()
            # Strip markdown code fences if present
            if response_text.startswith('```'):
                first_newline = response_text.find('\n')
                if first_newline != -1:
                    response_text = response_text[first_newline+1:]
                else:
                    response_text = response_text[3:]
                if response_text.endswith('```'):
                    response_text = response_text[:-3]
                response_text = response_text.strip()
            
            parsed = json.loads(response_text)
            
            # Resolve/canonicalize player names
            if parsed.get('player1'):
                canonical = self._get_canonical_player_name(str(parsed['player1']))
                if canonical:
                    parsed['player1'] = canonical
                else:
                    resolved = self._resolve_player_name(str(parsed['player1']))
                    if resolved:
                        parsed['player1'] = resolved
            
            if parsed.get('player2'):
                canonical = self._get_canonical_player_name(str(parsed['player2']))
                if canonical:
                    parsed['player2'] = canonical
                else:
                    resolved = self._resolve_player_name(str(parsed['player2']))
                    if resolved:
                        parsed['player2'] = resolved
            
            # Resolve team names
            if parsed.get('opposition_team'):
                canonical = self._get_canonical_team_name(str(parsed['opposition_team']))
                if canonical:
                    parsed['opposition_team'] = canonical
            
            # Normalize filter values
            for field in ['match_phase', 'match_situation', 'bowler_type', 'batter_role', 'vs_conditions']:
                if parsed.get(field):
                    parsed[field] = str(parsed[field]).lower().replace(' ', '_').replace('-', '_')
            
            return parsed
            
        except Exception as e:
            return None

    def parse_query(self, query: str) -> Dict:
        """
        Parse natural language query using GPT to intelligently extract cricket-specific information.
        Leverages loaded player/team aliases for smart entity resolution.
        
        Optimization: Try simple pattern matching FIRST before calling GPT.
        """
        
        # OPTIMIZATION: Try simple pattern matching first for common queries
        # This avoids expensive GPT calls for queries like "player last N matches" or "player stats"
        query_lower = query.lower()
        import re
        
        # ===== CHECK FOR RECORD QUERIES FIRST (highest score, most runs, best figures) =====
        record_keywords = {
            'highest_score': ['highest individual score', 'max individual score', 'highest score by batter', 'highest batter score', 'highest player score', 'highest player total', 'highest score', 'highest ipl score'],
            'highest_team_score': ['highest team total', 'highest team score', 'team total', 'team score', 'highest team runs', 'highest total'],
            'most_runs': ['most runs', 'most run scorers', 'most scored', 'highest scorer', 'most runs by', 'total runs', 'top run scorer', 'top scorers'],
            'most_sixes': ['most sixes', 'maximum sixes', 'most sixes by'],
            'most_fours': ['most fours', 'maximum fours'],
            'best_figures': ['best bowling figures', 'best figures', 'best bowling'],
            'most_wickets': ['most wickets', 'most taken'],
            'lowest_score': ['lowest score', 'minimum score'],
            'fastest_fifty': ['fastest fifty', 'fastest 50', 'fastest half century', 'fastest half centuries', 'fastest half ton', 'fastest half tons', 'quickest fifty', 'quickest 50', 'quickest half century', 'quickest half centuries', 'quickest half ton'],
            'fastest_century': ['fastest century', 'fastest centuries', 'fastest 100', 'fastest hundred', 'fastest hundreds', 'fastest ton', 'fastest tons', 'quickest century', 'quickest centuries', 'quickest 100', 'quickest hundred', 'quickest hundreds', 'quickest ton', 'quickest tons'],
            'centuries': ['100s', '100', 'hundreds', 'hundred', 'centuries', 'century', 'tons', 'ton'],
            'most_dot_balls': ['most dot balls', 'most dots', 'dot ball leaders', 'dot balls bowled'],
            'most_catches': ['most catches', 'maximum catches', 'most catch'],
            'most_ducks': ['most ducks', 'most zeros', 'most golden ducks'],
            'most_hat_tricks': ['most hat tricks', 'most hattricks', 'hat trick', 'hattrick', 'hat-trick'],
            'most_fifties': ['most fifties', 'most 50s', 'most half centuries'],
            'most_centuries': ['most centuries', 'most 100s', 'most hundreds'],
            'most_maidens': ['most maiden overs', 'most maidens'],
        }
        
        detected_record_type = None
        # Pre-check: if 'fastest'/'quickest' appears with century/hundred/50/ton keywords, force the correct record type
        has_fastest = any(w in query_lower for w in ['fastest', 'quickest'])
        if has_fastest:
            # Check for fifty/half-century FIRST (before century, since 'half century' contains 'century')
            if any(w in query_lower for w in ['half century', 'half centuries', 'half ton', 'half tons', 'fifty', 'fifties', '50']):
                detected_record_type = 'fastest_fifty'
            elif any(w in query_lower for w in ['century', 'centuries', 'hundred', 'hundreds', '100', 'ton', 'tons']):
                detected_record_type = 'fastest_century'
        if not detected_record_type:
            for record_type, keywords in record_keywords.items():
                if any(kw in query_lower for kw in keywords):
                    detected_record_type = record_type
                    break
        
        # Also check for explicit "record" keyword for queries like "bumrah's record"
        if not detected_record_type and "record" in query_lower:
            # Check if asking for ALL records or a specific record
            # "kohli records" = all records (plural)
            # "kohli highest score" = specific record
            if query_lower.endswith("record") or query_lower.endswith("records") or " records" in query_lower:
                # Asking for all records - don't set a specific record_type
                detected_record_type = None
            else:
                # Default to most_runs for other generic "record" references
                detected_record_type = "most_runs"
        
        # IMPORTANT: If query mentions "record" or "records" as the final/main thing, clear specific record_type
        # This ensures "kohli records" shows all records, not just one
        if ("record" in query_lower or "records" in query_lower) and detected_record_type:
            # Check if this is a generic "records" query by looking for "record" or "records" keyword
            # that's NOT preceded by a specific record type
            if query_lower.endswith("record") or query_lower.endswith("records"):
                # Generic records query - clear the specific type but KEEP the "records" query type
                detected_record_type = None
            elif "bowling record" in query_lower:
                # Generic bowling records - clear the specific type
                detected_record_type = None
            elif "batting record" in query_lower:
                # Generic batting records - clear the specific type
                detected_record_type = None
        
        # If query explicitly mentions "record" or "records", it's definitely a records query
        # This catches "kohli records", "bumrah bowling records", etc.
        has_record_keyword = "record" in query_lower and (query_lower.endswith("records") or query_lower.endswith("record") or " records " in query_lower or " record " in query_lower)
        
        if detected_record_type or has_record_keyword:
            # Determine if this is a player-specific record, team-specific record, or overall record
            # Player-specific patterns: "kohli highest score", "bumrah's record", "sachin fastest century"
            # Team-specific patterns: "RCB highest score", "CSK highest team total"
            # Overall patterns: "highest score in IPL", "most runs ever", "best figures", "highest player total"
            
            is_player_specific = False
            is_team_specific = False
            player1 = None
            team_name = None
            
            # FIRST: Check for team mentions (to avoid resolving "RCB" as a player)
            team_name = self._resolve_team_name(query)
            if team_name:
                is_team_specific = True
            
            # Skip player resolution if query is asking for overall/ranking-style records
            # "highest player total", "highest player score", "most runs" = overall records
            # "kohli highest score" = player-specific record
            has_overall_keywords = any(word in query_lower for word in 
                ["in ipl", "in the ipl", "overall", "batsman", "bowler", 
                 "in a match", "in cricket", "in iplt20", "in tournament", "ever", "all time",
                 "ipl history", "ipl record", "ipl score", "ipl season",
                 "who scored", "who hit", "who made", "who took", "who has",
                 "who holds", "who got", "who had", "who bowled", "who played"])
            
            # Also treat "ipl" as overall when it appears as a standalone word
            if not has_overall_keywords and " ipl " in f" {query_lower} ":
                has_overall_keywords = True
            
            # Check if query starts with a record keyword without a specific player name
            # "highest player total", "most runs", "best bowling figures" = overall records
            # These start with the record phrase, not a player name
            record_start_phrases = ["highest player", "highest individual", "most runs", "most wickets",
                                           "most sixes", "most fours", "best bowling", "fastest fifty", "fastest century",
                                           "lowest score", "highest team", "highest total", "highest score",
                                           "highest ipl", "top run", "top scorer", "top bowler", "top wicket",
                                           "most dot", "most dots", "dot ball", "most catch", "most duck",
                                           "most hat", "most hattrick", "hat trick", "hattrick", "hat-trick",
                                           "most fift", "most 50", "most half", "most centur", "most 100",
                                           "most hundred", "most maiden", "most golden"]
            is_ranking_style = any(query_lower.startswith(phrase) for phrase in record_start_phrases)
            
            # Check for explicit player mentions with possessive or direct patterns (only if not team-specific)
            if not is_team_specific and not has_overall_keywords and not is_ranking_style:
                if "'s " in query_lower or " by " in query_lower or " of " in query_lower or "in career" in query_lower:
                    # Explicitly mentions player with possessive or "by player"
                    # But skip generic phrases like "by a player", "by a batsman"
                    generic_phrases = ["by a player", "by a batsman", "by a bowler", "by a team", "by any"]
                    if not any(gp in query_lower for gp in generic_phrases):
                        player1 = self._resolve_player_name(query)
                        if player1:
                            is_player_specific = True
                
                # Check for direct player name mentions
                elif True:
                    # Query like "kohli highest score" - might be player-specific
                    player1 = self._resolve_player_name(query)
                    if player1:
                        is_player_specific = True
            
            if is_team_specific and team_name:
                # Team-specific record (e.g., "RCB highest score")
                record_description = detected_record_type.replace('_', ' ').title() if detected_record_type else "Records"
                return {
                    "player1": None,
                    "player2": None,
                    "venue": None,
                    "seasons": self._extract_filter_keywords(query).get('seasons'),
                    "bowler_type": None,
                    "match_phase": None,
                    "match_situation": None,
                    "opposition_team": team_name,
                    "batter_role": None,
                    "vs_conditions": None,
                    "ground": None,
                    "handedness": None,
                    "inning": None,
                    "match_type": None,
                    "time_period": None,
                    "record_type": detected_record_type,
                    "comparison_type": None,
                    "ranking_metric": None,
                    "player_list": None,
                    "form_filter": None,
                    "query_type": "records",
                    "interpretation": f"{record_description} for {team_name}"
                }
            elif is_player_specific and player1:
                # Player-specific record (e.g., "kohli's highest score")
                record_description = detected_record_type.replace('_', ' ').title() if detected_record_type else "Records"
                return {
                    "player1": player1,
                    "player2": None,
                    "venue": None,
                    "seasons": self._extract_filter_keywords(query).get('seasons'),
                    "bowler_type": None,
                    "match_phase": None,
                    "match_situation": None,
                    "opposition_team": None,
                    "batter_role": None,
                    "vs_conditions": None,
                    "ground": None,
                    "handedness": None,
                    "inning": None,
                    "match_type": None,
                    "time_period": None,
                    "record_type": detected_record_type,
                    "comparison_type": None,
                    "ranking_metric": None,
                    "player_list": None,
                    "form_filter": None,
                    "query_type": "records",
                    "interpretation": f"{record_description} record for {player1}"
                }
            else:
                # Overall record (e.g., "highest score in IPL") or team-specific record (e.g., "RCB highest score")
                record_description = detected_record_type.replace('_', ' ').title() if detected_record_type else "Records"
                
                # Check if this is a team-specific record query
                team_name = self._resolve_team_name(query)
                
                return {
                    "player1": None,
                    "player2": None,
                    "venue": None,
                    "seasons": self._extract_filter_keywords(query).get('seasons'),
                    "bowler_type": None,
                    "match_phase": None,
                    "match_situation": None,
                    "opposition_team": team_name,
                    "batter_role": None,
                    "vs_conditions": None,
                    "ground": None,
                    "handedness": None,
                    "inning": None,
                    "match_type": None,
                    "time_period": None,
                    "record_type": detected_record_type,
                    "comparison_type": None,
                    "ranking_metric": None,
                    "player_list": None,
                    "form_filter": None,
                    "query_type": "records",
                    "interpretation": f"{record_description} in IPL" if not team_name else f"{record_description} for {team_name}"
                }
        
        # ===== CHECK FOR RANKING QUERIES SECOND (top batsmen, most runs, etc.) =====
        # Check for ranking keywords
        has_top_keyword = 'top ' in query_lower or 'best ' in query_lower or 'highest ' in query_lower or 'leaderboard' in query_lower
        
        ranking_keywords = {
            'economy': ['economy'],
            'strike_rate': ['strike rate', 'sr'],
            'average': ['average', 'batting avg'],
            'wickets': ['wickets', 'wicket taker', 'bowler'],
            'runs': ['runs', 'run scorer', 'run scorers', 'most scored', 'scorer', 'scorers', 'top scorer'],
            'sixes': ['sixes'],
        }
        
        detected_ranking_metric = None
        if has_top_keyword:  # Only look for metrics if query has ranking keyword
            for metric, keywords in ranking_keywords.items():
                if any(kw in query_lower for kw in keywords):
                    detected_ranking_metric = metric
                    break
        
        if detected_ranking_metric and has_top_keyword:
            # This is a ranking query (e.g., "top 10 run scorers", "best economy")
            return {
                "player1": None,
                "player2": None,
                "venue": None,
                "seasons": self._extract_filter_keywords(query).get('seasons'),
                "bowler_type": None,
                "match_phase": None,
                "match_situation": None,
                "opposition_team": None,
                "batter_role": None,
                "vs_conditions": None,
                "ground": None,
                "handedness": None,
                "inning": None,
                "match_type": None,
                "time_period": None,
                "record_type": None,
                "comparison_type": None,
                "ranking_metric": detected_ranking_metric,
                "player_list": None,
                "form_filter": None,
                "query_type": "rankings",
                "interpretation": f"Top {detected_ranking_metric.replace('_', ' ')} in IPL"
            }
        
        # ===== CHECK FOR TEAM-LEVEL QUERIES =====
        # Detect team statistics queries like "how many matches has CSK played" or "who won ipl 2024"
        team_level_keywords = {
            'matches_played': ['how many matches', 'total matches', 'matches played', 'played matches', 'total games'],
            'wins': ['total wins', 'how many wins', 'wins by', 'win count'],
            'losses': ['total losses', 'how many losses', 'losses by', 'loss count'],
            'win_percentage': ['win percentage', 'win rate', 'winning percentage', 'win %'],
            'titles': ['ipl titles', 'won titles', 'championship wins', 'how many titles', 'total titles'],
            'best_team': ['best team', 'team with most', 'most wins', 'most titles', 'highest win percentage', 'who won ipl'],
        }
        
        # Try to identify team-level query
        detected_team_metric = None
        for metric, keywords in team_level_keywords.items():
            if any(kw in query_lower for kw in keywords):
                detected_team_metric = metric
                break
        
        if detected_team_metric:
            # Try to resolve a team name from the query
            team_name = self._resolve_team_name(query)
            
            # Always return team_stats query type if team metric is detected
            # Even if team_name is None, we'll handle it in get_response
            
            # Extract seasons for team queries (e.g., "who won IPL 2023")
            team_seasons = self._extract_filter_keywords(query).get('seasons')
            
            # If asking "who won ipl YYYY", route to titles
            if detected_team_metric == 'best_team' and team_seasons:
                detected_team_metric = 'titles'
            
            return {
                "player1": None,
                "player2": None,
                "venue": None,
                "seasons": team_seasons,
                "bowler_type": None,
                "match_phase": None,
                "match_situation": None,
                "opposition_team": team_name,
                "batter_role": None,
                "vs_conditions": None,
                "ground": None,
                "handedness": None,
                "inning": None,
                "match_type": None,
                "time_period": None,
                "record_type": None,
                "comparison_type": None,
                "ranking_metric": detected_team_metric if detected_team_metric == 'best_team' else None,
                "player_list": None,
                "form_filter": None,
                "query_type": "team_stats",
                "interpretation": f"Team stats for {team_name}" if team_name else f"Team statistics - {detected_team_metric.replace('_', ' ')}"
            }
        
        # ===== CHECK FOR DEBUT/LAST MATCH QUERIES =====
        # Detect "player debut match" or "player last match" queries
        debut_keywords = ['debut', 'first match', 'first ipl match', 'ipl debut']
        last_match_keywords = ['last match', 'final match', 'most recent match', 'recent match']
        
        is_debut_query = any(kw in query_lower for kw in debut_keywords)
        is_last_match_query = any(kw in query_lower for kw in last_match_keywords)
        
        if is_debut_query or is_last_match_query:
            player1 = self._resolve_player_name(query)
            if player1:
                query_type = 'debut_match' if is_debut_query else 'last_match'
                return {
                    "player1": player1,
                    "player2": None,
                    "venue": None,
                    "seasons": None,
                    "bowler_type": None,
                    "match_phase": None,
                    "match_situation": None,
                    "opposition_team": None,
                    "batter_role": None,
                    "vs_conditions": None,
                    "ground": None,
                    "handedness": None,
                    "inning": None,
                    "match_type": None,
                    "time_period": None,
                    "record_type": None,
                    "comparison_type": None,
                    "ranking_metric": None,
                    "player_list": None,
                    "form_filter": None,
                    "query_type": query_type,
                    "interpretation": f"{'Debut' if is_debut_query else 'Last'} match for {player1}"
                }
        
        # ===== CHECK FOR WEAKNESS/STRENGTH QUERIES =====
        # Detect "player weaknesses" or "player strengths" queries
        weakness_keywords = ['weakness', 'weak against', 'struggles', 'poor against', 'struggles with', 'bad against']
        strength_keywords = ['strength', 'strong against', 'good against', 'excels', 'excellent against', 'dominates']
        
        is_weakness_query = any(kw in query_lower for kw in weakness_keywords)
        is_strength_query = any(kw in query_lower for kw in strength_keywords)
        
        if is_weakness_query or is_strength_query:
            player1 = self._resolve_player_name(query)
            if player1:
                query_type = 'weakness' if is_weakness_query else 'strength'
                return {
                    "player1": player1,
                    "player2": None,
                    "venue": None,
                    "seasons": None,
                    "bowler_type": None,
                    "match_phase": None,
                    "match_situation": None,
                    "opposition_team": None,
                    "batter_role": None,
                    "vs_conditions": None,
                    "ground": None,
                    "handedness": None,
                    "inning": None,
                    "match_type": None,
                    "time_period": None,
                    "record_type": None,
                    "comparison_type": None,
                    "ranking_metric": None,
                    "player_list": None,
                    "form_filter": None,
                    "query_type": query_type,
                    "interpretation": f"{'Weaknesses' if is_weakness_query else 'Strengths'} for {player1}"
                }
        
        # ===== CHECK FOR MAN OF THE MATCH QUERIES =====
        # Detect "player man of match", "most man of match awards", "MOM in season", etc.
        # Also detect implicit MOM queries like "final" or "IPL final"
        mom_keywords = ['man of match', 'man of the match', 'mom', 'player of match']
        final_keywords = ['final', 'ipl final', 'championship']
        most_keywords = ['most', 'top', 'highest']
        
        is_mom_query = any(kw in query_lower for kw in mom_keywords)
        is_final_query = any(kw in query_lower for kw in final_keywords)
        
        # Treat final queries as implicit MOM queries
        if is_final_query and not is_mom_query:
            is_mom_query = True
        
        if is_mom_query:
            # Check for "final" match queries (e.g., "MOM in IPL final")
            if 'final' in query_lower:
                seasons = self._extract_filter_keywords(query).get('seasons')
                return {
                    "player1": None,
                    "player2": None,
                    "venue": None,
                    "seasons": seasons,
                    "bowler_type": None,
                    "match_phase": None,
                    "match_situation": None,
                    "opposition_team": None,
                    "batter_role": None,
                    "vs_conditions": None,
                    "ground": None,
                    "handedness": None,
                    "inning": None,
                    "match_type": None,
                    "time_period": None,
                    "record_type": None,
                    "comparison_type": None,
                    "ranking_metric": None,
                    "player_list": None,
                    "form_filter": None,
                    "query_type": "mom_final",
                    "interpretation": "Man of the Match winners in IPL finals"
                }
            
            # Check for "most/top man of match awards" (ranking query)
            is_top_mom = any(kw in query_lower for kw in most_keywords)
            
            if is_top_mom:
                # "Most man of match awards" or "Top MOM winners"
                return {
                    "player1": None,
                    "player2": None,
                    "venue": None,
                    "seasons": None,
                    "bowler_type": None,
                    "match_phase": None,
                    "match_situation": None,
                    "opposition_team": None,
                    "batter_role": None,
                    "vs_conditions": None,
                    "ground": None,
                    "handedness": None,
                    "inning": None,
                    "match_type": None,
                    "time_period": None,
                    "record_type": None,
                    "comparison_type": None,
                    "ranking_metric": None,
                    "player_list": None,
                    "form_filter": None,
                    "query_type": "mom_ranking",
                    "interpretation": "Top Man of the Match winners"
                }
            else:
                # "Player man of match count" or "MOM in specific season" or "all-time MOM"
                seasons = self._extract_filter_keywords(query).get('seasons')
                
                # Check if this is an all-time/history query (e.g., "man of the match in ipl history")
                is_history_query = any(kw in query_lower for kw in ['history', 'all time', 'all-time', 'throughout', 'across all', 'overall'])
                
                if is_history_query and not seasons:
                    # All-time MOM query - treat as ranking query
                    return {
                        "player1": None,
                        "player2": None,
                        "venue": None,
                        "seasons": None,
                        "bowler_type": None,
                        "match_phase": None,
                        "match_situation": None,
                        "opposition_team": None,
                        "batter_role": None,
                        "vs_conditions": None,
                        "ground": None,
                        "handedness": None,
                        "inning": None,
                        "match_type": None,
                        "time_period": None,
                        "record_type": None,
                        "comparison_type": None,
                        "ranking_metric": None,
                        "player_list": None,
                        "form_filter": None,
                        "query_type": "mom_ranking",
                        "interpretation": "Top Man of the Match winners in IPL history"
                    }
                
                # For MOM queries, prioritize season-only interpretation
                # Only try to resolve a player if the query looks like it contains a player name
                # Check for known player patterns (common names, player keywords)
                has_player_keywords = any(kw in query_lower for kw in ['against', 'vs', 'faced', 'bowled', 'batted', 'performance', 'career'])
                
                # Extract meaningful words (longer than 3, not common MOM/season words)
                query_without_season = re.sub(r'\b\d{4}\b', '', query_lower)
                meaningful_words = [w for w in query_without_season.split() if len(w) > 3 and w not in ['man', 'the', 'match', 'mom', 'player', 'match', 'awards', 'ipl', 'cricket']]
                
                # If no meaningful words and we have a season, treat as season-specific
                if seasons and not meaningful_words and not has_player_keywords:
                    # This is definitely a season-specific MOM query
                    return {
                        "player1": None,
                        "player2": None,
                        "venue": None,
                        "seasons": seasons,
                        "bowler_type": None,
                        "match_phase": None,
                        "match_situation": None,
                        "opposition_team": None,
                        "batter_role": None,
                        "vs_conditions": None,
                        "ground": None,
                        "handedness": None,
                        "inning": None,
                        "match_type": None,
                        "time_period": None,
                        "record_type": None,
                        "comparison_type": None,
                        "ranking_metric": None,
                        "player_list": None,
                        "form_filter": None,
                        "query_type": "mom_season",
                        "interpretation": f"Man of Match awards in {', '.join([str(s) for s in seasons])}"
                    }
                
                # Try to resolve player only if there are meaningful words suggesting a player name
                player1 = None
                if meaningful_words or has_player_keywords:
                    player1 = self._resolve_player_name(query)
                
                if player1:
                    # Player-specific MOM query
                    return {
                        "player1": player1,
                        "player2": None,
                        "venue": None,
                        "seasons": seasons,
                        "bowler_type": None,
                        "match_phase": None,
                        "match_situation": None,
                        "opposition_team": None,
                        "batter_role": None,
                        "vs_conditions": None,
                        "ground": None,
                        "handedness": None,
                        "inning": None,
                        "match_type": None,
                        "time_period": None,
                        "record_type": None,
                        "comparison_type": None,
                        "ranking_metric": None,
                        "player_list": None,
                        "form_filter": None,
                        "query_type": "mom_player",
                        "interpretation": f"Man of Match awards for {player1}"
                    }
        
        # ===== ADVANCED METRICS QUERIES =====
        
        # Strike Rate query (e.g., "kohli strike rate", "what is virat's SR")
        sr_keywords = ['strike rate', 'sr', 'scoring rate', 'hitting rate']
        if any(kw in query_lower for kw in sr_keywords):
            player1 = self._resolve_player_name(query)
            seasons = self._extract_filter_keywords(query).get('seasons')
            if player1:
                return {
                    "player1": player1,
                    "player2": None,
                    "venue": None,
                    "seasons": seasons,
                    "bowler_type": None,
                    "match_phase": None,
                    "match_situation": None,
                    "opposition_team": None,
                    "batter_role": None,
                    "vs_conditions": None,
                    "ground": None,
                    "handedness": None,
                    "inning": None,
                    "match_type": None,
                    "time_period": None,
                    "record_type": None,
                    "comparison_type": None,
                    "ranking_metric": None,
                    "player_list": None,
                    "form_filter": None,
                    "query_type": "strike_rate",
                    "interpretation": f"Strike rate for {player1}"
                }
        
        # Economy Rate query (e.g., "bumrah economy", "bhuvneshwar economy rate")
        economy_keywords = ['economy', 'economy rate', 'runs per over', 'rpo']
        if any(kw in query_lower for kw in economy_keywords):
            player1 = self._resolve_player_name(query)
            seasons = self._extract_filter_keywords(query).get('seasons')
            if player1:
                return {
                    "player1": player1,
                    "player2": None,
                    "venue": None,
                    "seasons": seasons,
                    "bowler_type": None,
                    "match_phase": None,
                    "match_situation": None,
                    "opposition_team": None,
                    "batter_role": None,
                    "vs_conditions": None,
                    "ground": None,
                    "handedness": None,
                    "inning": None,
                    "match_type": None,
                    "time_period": None,
                    "record_type": None,
                    "comparison_type": None,
                    "ranking_metric": None,
                    "player_list": None,
                    "form_filter": None,
                    "query_type": "economy_rate",
                    "interpretation": f"Economy rate for {player1}"
                }
        
        # Powerplay performance (e.g., "kohli in powerplay", "powerplay performance")
        # BUT skip if query has 'vs'/'against' — let the H2H section handle it
        powerplay_keywords = ['powerplay', 'first 6 overs', 'opening overs']
        has_vs_keyword = ' vs ' in query_lower or ' against ' in query_lower or ' versus ' in query_lower
        if any(kw in query_lower for kw in powerplay_keywords) and not has_vs_keyword:
            player1 = self._resolve_player_name(query)
            filter_keywords = self._extract_filter_keywords(query)
            seasons = filter_keywords.get('seasons')
            opposition_team = self._resolve_team_name(query)
            if player1:
                return {
                    "player1": player1,
                    "player2": None,
                    "venue": None,
                    "seasons": seasons,
                    "bowler_type": None,
                    "match_phase": "powerplay",
                    "match_situation": None,
                    "opposition_team": opposition_team,
                    "batter_role": None,
                    "vs_conditions": None,
                    "ground": None,
                    "handedness": None,
                    "inning": None,
                    "match_type": None,
                    "time_period": None,
                    "record_type": None,
                    "comparison_type": None,
                    "ranking_metric": None,
                    "player_list": None,
                    "form_filter": None,
                    "query_type": "powerplay_performance",
                    "interpretation": f"Powerplay performance for {player1}"
                }
        
        # Death overs performance (e.g., "kohli in death overs", "death bowling")
        # BUT skip if query has 'vs'/'against' — let the H2H section handle it
        death_keywords = ['death overs', 'last 5 overs', 'death bowling', 'death performance']
        if any(kw in query_lower for kw in death_keywords) and not has_vs_keyword:
            player1 = self._resolve_player_name(query)
            seasons = self._extract_filter_keywords(query).get('seasons')
            if player1:
                return {
                    "player1": player1,
                    "player2": None,
                    "venue": None,
                    "seasons": seasons,
                    "bowler_type": None,
                    "match_phase": "death_overs",
                    "match_situation": None,
                    "opposition_team": None,
                    "batter_role": None,
                    "vs_conditions": None,
                    "ground": None,
                    "handedness": None,
                    "inning": None,
                    "match_type": None,
                    "time_period": None,
                    "record_type": None,
                    "comparison_type": None,
                    "ranking_metric": None,
                    "player_list": None,
                    "form_filter": None,
                    "query_type": "death_overs_performance",
                    "interpretation": f"Death overs performance for {player1}"
                }
        
        # Comparison query (e.g., "kohli vs bumrah", "compare virat and rohit")
        comparison_keywords = ['vs', 'versus', 'compare', 'comparison between', 'match up']
        if any(kw in query_lower for kw in comparison_keywords):
            # Try to find two players
            players = self._resolve_multiple_players(query, limit=2)
            if len(players) >= 2:
                # Extract all filters including match_phase, ground, venue
                extracted_filters = self._extract_filter_keywords(query)
                comp_match_phase = extracted_filters.get('match_phase')
                if not comp_match_phase:
                    if any(kw in query_lower for kw in ['powerplay', 'first 6 overs', 'opening overs']):
                        comp_match_phase = 'powerplay'
                    elif any(kw in query_lower for kw in ['death overs', 'last 5 overs', 'death bowling']):
                        comp_match_phase = 'death_overs'
                    elif 'middle overs' in query_lower:
                        comp_match_phase = 'middle_overs'
                return {
                    "player1": players[0],
                    "player2": players[1],
                    "venue": extracted_filters.get('ground') or extracted_filters.get('venue'),
                    "seasons": extracted_filters.get('seasons'),
                    "bowler_type": extracted_filters.get('bowler_type'),
                    "match_phase": comp_match_phase,
                    "match_situation": extracted_filters.get('match_situation'),
                    "opposition_team": None,
                    "batter_role": None,
                    "vs_conditions": None,
                    "ground": extracted_filters.get('ground'),
                    "handedness": None,
                    "inning": None,
                    "match_type": None,
                    "time_period": extracted_filters.get('time_period'),
                    "record_type": None,
                    "comparison_type": None,
                    "ranking_metric": None,
                    "player_list": None,
                    "form_filter": None,
                    "query_type": "head_to_head",
                    "interpretation": f"Head-to-head: {players[0]} vs {players[1]}"
                }
        
        # Check if this is a "player last N matches/innings" query (trends)
        time_period_match = re.search(r'last\s+(\d+)\s+(match(?:es)?|innings?|games?)', query_lower)
        if time_period_match:
            # This is likely a trends query
            player1 = self._resolve_player_name(query)
            if player1:
                # We found a player and time period - extract it without GPT
                number = time_period_match.group(1)
                period_type = time_period_match.group(2)
                return {
                    "player1": player1,
                    "player2": None,
                    "venue": None,
                    "seasons": None,
                    "bowler_type": None,
                    "match_phase": None,
                    "match_situation": None,
                    "opposition_team": None,
                    "batter_role": None,
                    "vs_conditions": None,
                    "ground": None,
                    "handedness": None,
                    "inning": None,
                    "match_type": None,
                    "time_period": f"last {number} {period_type}",
                    "record_type": None,
                    "comparison_type": None,
                    "ranking_metric": None,
                    "player_list": None,
                    "form_filter": None,
                    "query_type": "trends",
                    "interpretation": f"Trends for {player1} in last {number} {period_type}"
                }
        
        # ===== CHECK IF QUERY IS JUST A TEAM NAME =====
        # This handles queries like "CSK", "KKR", "Mumbai Indians", etc.
        # IMPORTANT: Check team BEFORE player to avoid false positives
        team_name = self._resolve_team_name(query)
        if team_name:
            # We found a team match
            # Only treat as team query if:
            # 1. No player found, OR
            # 2. Query looks like a team-only search (short query, contains team abbreviation, etc.)
            
            player1 = self._resolve_player_name(query)
            
            # Determine if this should be treated as team or player
            # Team abbreviations: CSK, MI, RCB, KKR, DC, SRH, RR, GT, LSG, PBKS (2-4 letters)
            # Short queries like "CSK", "KKR" are definitely team searches
            query_is_short = len(query.strip()) <= 6
            
            # Check if query is a clear team abbreviation or full team name
            query_lower_stripped = query.lower().strip()
            is_team_abbreviation = query_lower_stripped in ['csk', 'mi', 'rcb', 'kkr', 'dc', 'srh', 'rr', 'gt', 'lsg', 'pbks']
            
            # Check if query exactly matches team name
            is_exact_team_match = any(query_lower_stripped == t.lower().strip() or 
                                     query_lower_stripped == t.lower().split()[0] 
                                     for t in self.all_teams)
            
            # If query is very short, has no spaces, or is an exact team match, it's a team query
            # Check if remaining words (after removing team name) are generic stat words
            team_stat_words = {'stats', 'statistics', 'stat', 'performance', 'record', 'records',
                              'history', 'overview', 'summary', 'info', 'information', 'details',
                              'profile', 'team', 'squad', 'roster', 'results', 'data', 'numbers',
                              'analysis', 'report', 'highlights', 'ipl'}
            # Remove the team name/abbreviation from query to check remaining words
            remaining_query = query_lower_stripped
            for team_ref in [team_name.lower(), query_lower_stripped.split()[0] if query_lower_stripped.split() else '']:
                remaining_query = remaining_query.replace(team_ref, '').strip()
            remaining_words = [w for w in remaining_query.split() if w]
            is_team_with_stat_words = (
                len(remaining_words) > 0 and
                all(w in team_stat_words for w in remaining_words)
            )

            is_likely_team_search = (
                is_team_abbreviation or  # Clear team abbreviation
                (not ' ' in query and query_is_short) or  # No spaces and short
                (is_exact_team_match and not player1) or  # Exact team match and no player found
                is_team_with_stat_words  # Team name + generic stat words like 'stats', 'performance'
            )
            
            if is_likely_team_search:
                # This is a team summary query
                return {
                    "player1": None,
                    "player2": None,
                    "venue": None,
                    "seasons": None,
                    "bowler_type": None,
                    "match_phase": None,
                    "match_situation": None,
                    "opposition_team": team_name,
                    "batter_role": None,
                    "vs_conditions": None,
                    "ground": None,
                    "handedness": None,
                    "inning": None,
                    "match_type": None,
                    "time_period": None,
                    "record_type": None,
                    "comparison_type": None,
                    "ranking_metric": "team_summary",  # Special metric for team summary
                    "player_list": None,
                    "form_filter": None,
                    "query_type": "team_stats",
                    "interpretation": f"Team summary for {team_name}"
                }
        
        # ===== CHECK FOR EXPLICIT "VS" / "AGAINST" PLAYER COMPARISONS =====
        # Handle queries like "steve smith vs bumrah", "kohli against boult", etc.
        # Also handles filter-based queries like "bumrah vs right hand batters"
        if ' vs ' in query_lower or ' against ' in query_lower:
            # Split by "vs" or "against" to extract both parts
            import re
            
            # Try both "vs" and "against"
            vs_pattern = r'\s+(?:vs|versus|against)\s+'
            parts = re.split(vs_pattern, query_lower)
            
            if len(parts) >= 2:
                # Extract players from both parts
                part1 = parts[0].strip()
                part2 = parts[1].strip()
                
                # Check if part2 is a filter condition rather than a player name
                filter_keywords = {
                    'right': ['right hand', 'right hander', 'rh', 'rhb', 'right handed'],
                    'left': ['left hand', 'left hander', 'lh', 'lhb', 'left handed'],
                    'pace': ['pace', 'pacer', 'fast bowler', 'pace bowler', 'fast'],
                    'spin': ['spin', 'spinner', 'spin bowler'],
                    'left_arm': ['left arm', 'left-arm', 'lefty'],
                    'right_arm': ['right arm', 'right-arm', 'righty'],
                    'off_spin': ['off spin', 'off spinner', 'offspinner'],
                    'leg_spin': ['leg spin', 'leg spinner', 'legspinner'],
                }
                
                is_filter = False
                filter_type = None
                filter_value = None
                
                # Check if part2 matches any filter keyword
                for ftype, keywords in filter_keywords.items():
                    if any(kw in part2 for kw in keywords):
                        is_filter = True
                        filter_type = ftype
                        if 'hand' in ftype or 'handed' in part2:
                            filter_value = 'left_handed' if ftype == 'left' else 'right_handed'
                        elif ftype in ['pace', 'spin', 'left_arm', 'right_arm']:
                            filter_value = ftype
                        elif ftype == 'off_spin':
                            filter_value = 'vs_off_spin'
                        elif ftype == 'leg_spin':
                            filter_value = 'vs_leg_spin'
                        break
                
                if is_filter:
                    # This is a player vs filter query (e.g., "bumrah vs right hand batters")
                    player1 = self._resolve_player_name(part1)
                    
                    if player1:
                        # Valid player vs filter query
                        extracted_filters = self._extract_filter_keywords(query)
                        
                        # Set the appropriate filter based on detected type
                        if filter_value:
                            if 'handed' in filter_value:
                                extracted_filters['handedness'] = filter_value
                            elif filter_value in ['pace', 'spin']:
                                extracted_filters['bowler_type'] = filter_value
                            elif filter_value in ['left_arm', 'right_arm']:
                                extracted_filters['bowler_type'] = filter_value
                            elif filter_value.startswith('vs_'):
                                extracted_filters['vs_conditions'] = filter_value
                        
                        return {
                            "player1": player1,
                            "player2": None,
                            "venue": extracted_filters.get('ground') or extracted_filters.get('venue'),
                            "seasons": extracted_filters.get('seasons'),
                            "bowler_type": extracted_filters.get('bowler_type'),
                            "match_phase": extracted_filters.get('match_phase'),
                            "match_situation": extracted_filters.get('match_situation'),
                            "opposition_team": None,
                            "batter_role": None,
                            "vs_conditions": extracted_filters.get('vs_conditions'),
                            "ground": extracted_filters.get('ground'),
                            "handedness": extracted_filters.get('handedness'),
                            "inning": None,
                            "match_type": None,
                            "time_period": extracted_filters.get('time_period'),
                            "record_type": None,
                            "comparison_type": None,
                            "ranking_metric": None,
                            "player_list": None,
                            "form_filter": None,
                            "query_type": "player_stats",
                            "interpretation": f"Stats for {player1} {part2}"
                        }
                
                # Not a filter - try to resolve as two players
                player1 = self._resolve_player_name(part1)
                player2 = self._resolve_player_name(part2)
                
                if player1 and player2:
                    # Successfully extracted both players - this is a comparison query
                    extracted_filters = self._extract_filter_keywords(query)
                    
                    return {
                        "player1": player1,
                        "player2": player2,
                        "venue": extracted_filters.get('ground') or extracted_filters.get('venue'),
                        "seasons": extracted_filters.get('seasons'),
                        "bowler_type": extracted_filters.get('bowler_type'),
                        "match_phase": extracted_filters.get('match_phase'),
                        "match_situation": extracted_filters.get('match_situation'),
                        "opposition_team": None,
                        "batter_role": None,
                        "vs_conditions": None,
                        "ground": extracted_filters.get('ground'),
                        "handedness": None,
                        "inning": None,
                        "match_type": None,
                        "time_period": extracted_filters.get('time_period'),
                        "record_type": None,
                        "comparison_type": None,
                        "ranking_metric": None,
                        "player_list": None,
                        "form_filter": None,
                        "query_type": "head_to_head",
                        "interpretation": f"Comparison between {player1} and {player2}"
                    }
        
        # ===== LLM-FIRST CLASSIFICATION FOR AMBIGUOUS QUERIES =====
        # If the query looks like a general/team/ranking question, use LLM directly
        # This prevents fuzzy player name matching on queries like "who won most ipl trophy"
        if self._is_general_cricket_question(query_lower):
            llm_result = self._classify_with_llm(query)
            if llm_result:
                return llm_result
        
        # ===== TEAM GUARD: Check if query resolves to a team before trying player =====
        # This prevents "CSK stats" from fuzzy-matching to "SK Raina"
        fallback_team = self._resolve_team_name(query)
        if fallback_team:
            # Query contains a team name - check if remaining words are generic
            fb_remaining = query_lower
            for team_ref in [fallback_team.lower()]:
                fb_remaining = fb_remaining.replace(team_ref, '').strip()
            # Also try removing abbreviation
            team_abbrevs = {'chennai super kings': 'csk', 'mumbai indians': 'mi',
                           'royal challengers bengaluru': 'rcb', 'royal challengers bangalore': 'rcb',
                           'kolkata knight riders': 'kkr', 'delhi capitals': 'dc',
                           'sunrisers hyderabad': 'srh', 'rajasthan royals': 'rr',
                           'gujarat titans': 'gt', 'lucknow super giants': 'lsg',
                           'punjab kings': 'pbks', 'kings xi punjab': 'pbks',
                           'delhi daredevils': 'dc', 'deccan chargers': 'dch',
                           'pune warriors': 'pw', 'kochi tuskers': 'ktk',
                           'rising pune supergiant': 'rps', 'gujarat lions': 'gl'}
            for full, abbr in team_abbrevs.items():
                if abbr in fb_remaining.split():
                    fb_remaining = fb_remaining.replace(abbr, '').strip()
            fb_remaining_words = [w for w in fb_remaining.split() if w]
            fb_stat_words = {'stats', 'statistics', 'stat', 'performance', 'record', 'records',
                            'history', 'overview', 'summary', 'info', 'information', 'details',
                            'profile', 'team', 'squad', 'roster', 'results', 'data', 'numbers',
                            'analysis', 'report', 'highlights', 'ipl'}
            # If all remaining words are stat-related OR no remaining words (bare team name)
            if len(fb_remaining_words) == 0 or all(w in fb_stat_words for w in fb_remaining_words):
                return {
                    "player1": None,
                    "player2": None,
                    "venue": None,
                    "seasons": None,
                    "bowler_type": None,
                    "match_phase": None,
                    "match_situation": None,
                    "opposition_team": fallback_team,
                    "batter_role": None,
                    "vs_conditions": None,
                    "ground": None,
                    "handedness": None,
                    "inning": None,
                    "match_type": None,
                    "time_period": None,
                    "record_type": None,
                    "comparison_type": None,
                    "ranking_metric": "team_summary",
                    "player_list": None,
                    "form_filter": None,
                    "query_type": "team_stats",
                    "interpretation": f"Team summary for {fallback_team}"
                }

        # OPTIMIZATION: Try to resolve a simple player stats query without GPT
        # This handles queries like "sachin stats", "kohli", "bumrah performance", etc.
        # But ONLY if the query is short/simple enough to be a player query
        player1 = self._resolve_player_name(query)
        
        # Guard: Only treat as player_stats if a player name was found AND
        # the query is clearly about that player (not a general question)
        if player1 and not ' vs ' in query_lower and not ' against ' in query_lower:
            # Additional guard: check query word count and ensure player name is dominant
            words = query_lower.split()
            general_words = {'who', 'what', 'which', 'how', 'many', 'most', 'best', 
                           'team', 'teams', 'ipl', 'won', 'winner', 'winners', 'trophy',
                           'trophies', 'title', 'titles', 'all', 'time', 'history',
                           'successful', 'champion', 'championship', 'cap', 'orange',
                           'purple', 'ever', 'greatest', 'leading', 'top'}
            query_general_ratio = len([w for w in words if w in general_words]) / max(len(words), 1)
            
            # If more than 50% of words are general/question words, use LLM instead
            if query_general_ratio > 0.5 and len(words) > 3:
                llm_result = self._classify_with_llm(query)
                if llm_result:
                    return llm_result
            
            # Extract any available filters without calling GPT
            extracted_filters = self._extract_filter_keywords(query)
            
            # Return player stats with all extracted filters
            return {
                "player1": player1,
                "player2": None,
                "venue": extracted_filters.get('ground') or extracted_filters.get('venue'),
                "seasons": extracted_filters.get('seasons'),
                "bowler_type": extracted_filters.get('bowler_type'),
                "match_phase": extracted_filters.get('match_phase'),
                "match_situation": extracted_filters.get('match_situation'),
                "opposition_team": None,
                "batter_role": extracted_filters.get('batter_role'),
                "vs_conditions": extracted_filters.get('vs_conditions'),
                "ground": extracted_filters.get('ground'),
                "handedness": extracted_filters.get('handedness'),
                "inning": extracted_filters.get('inning'),
                "match_type": extracted_filters.get('match_type'),
                "time_period": extracted_filters.get('time_period'),
                "record_type": None,
                "comparison_type": None,
                "ranking_metric": None,
                "player_list": None,
                "form_filter": None,
                "query_type": "player_stats",
                "interpretation": f"Stats for {player1}" + (f" {', '.join([str(v) for k, v in extracted_filters.items() if v and k != 'seasons'])}" if extracted_filters else "")
            }
        
        # Build context about available aliases for the prompt
        # Create a display-friendly version of aliases for the prompt
        player_alias_samples = {}
        for i, (player, aliases) in enumerate(list(self._canonical_aliases.items())[:8]):
            player_alias_samples[player] = aliases
        
        team_alias_samples = {k: v for k, v in list(self.team_aliases.items())[:6]}
        
        prompt = f"""You are an expert cricket analytics assistant. Parse this cricket query intelligently.

USE THESE PLAYER ALIASES TO RESOLVE NAMES:
{json.dumps(player_alias_samples, indent=2)}
... and {len(self._canonical_aliases)-8} more player aliases loaded from player_aliases.json

USE THESE TEAM ALIASES:
{json.dumps(team_alias_samples, indent=2)}
... and {len(self.team_aliases)-6} more team aliases
- match_phase: 'powerplay' (0-6 overs), 'middle_overs' (6-16 overs), 'death_overs' (16+ overs), 'opening' (0-3 overs), 'closing' (17-20 overs)
- match_situation: 'batting_first', 'chasing', 'defending', 'pressure_chase', 'winning_position'
- bowler_type: 'pace', 'spin', 'left_arm', 'right_arm'
- batter_role: 'opener', 'middle_order', 'lower_order', 'finisher'
- vs_conditions: 'vs_pace', 'vs_spin', 'vs_left_arm', 'vs_right_arm', 'vs_off_spin', 'vs_leg_spin'
- ground: IPL stadium names (e.g., 'Wankhede Stadium', 'Eden Gardens', 'M Chinnaswamy Stadium')
- handedness: 'left_handed', 'right_handed'
- seasons: List of years [2008-2025]
- inning: 1 or 2 (1 = batting first, 2 = batting second/chasing)
- match_type: 'home', 'away'
- time_period: 'recent', 'last 5 matches', 'last 10 matches', 'last season', 'all time'
- record_type: 'highest_score', 'most_runs', 'fastest_century', 'best_figures', 'most_wickets', 'most_sixes'
- comparison_type: 'vs_league_avg', 'vs_cohort', 'peer_group', 'vs_all_rounders'
- trend_direction: 'improving', 'declining', 'stable'
- form_status: 'in_form', 'good_form', 'average', 'poor_form', 'out_of_form'
- ranking_metric: 'runs', 'strike_rate', 'economy', 'wickets', 'consistency'

USER QUERY: "{query}"

Return ONLY valid JSON (NO other text):
{{
    "player1": "Full player name (use aliases if needed) or null",
    "player2": "Second player (for comparisons) or null",
    "venue": "Venue/Ground name or null",
    "seasons": [List of years mentioned (2008-2025) or null],
    "bowler_type": "Bowler type or null",
    "match_phase": "Match phase or null",
    "match_situation": "Match situation or null",
    "opposition_team": "Full team name or null",
    "batter_role": "Batter role or null",
    "vs_conditions": "Condition or null",
    "ground": "Ground/Venue name or null",
    "handedness": "left_handed or right_handed or null",
    "inning": 1 or 2 or null,
    "match_type": "home or away or null",
    "form_filter": "Form or null",
    "time_period": "Time period filter or null",
    "record_type": "Type of record requested or null",
    "comparison_type": "Type of comparison or null",
    "ranking_metric": "Ranking metric or null",
    "player_list": [List of player names for group queries or null],
    "query_type": "player_stats|head_to_head|team_comparison|team_stats|trends|records|rankings|ground_insights|form_guide|comparative_analysis|predictions|debut_match|last_match|weakness|strength|mom_ranking|mom_player|mom_season|mom_final|strike_rate|economy_rate|powerplay_performance|death_overs_performance|player_comparison|general",
    "interpretation": "What the user is asking"
}}

EXAMPLES:
- "virat in powerplay" → player1: "V Kohli", match_phase: "powerplay", query_type: "player_stats"
- "virat vs bumrah" → player1: "V Kohli", player2: "JJ Bumrah", query_type: "head_to_head"
- "kohli vs bumrah in chinnaswamy" → player1: "V Kohli", player2: "JJ Bumrah", ground: "M Chinnaswamy Stadium", query_type: "head_to_head"
- "kohli chasing in death overs 2024" → player1: "V Kohli", match_situation: "chasing", match_phase: "death_overs", seasons: [2024], query_type: "player_stats"
- "bumrah vs left hander" → player1: "JJ Bumrah", handedness: "left_handed", query_type: "player_stats"
- "sky in powerplay chasing" → player1: "SA Yadav", match_phase: "powerplay", match_situation: "chasing", query_type: "player_stats"
- "bumrah at home in 2024" → player1: "JJ Bumrah", match_type: "home", seasons: [2024], query_type: "player_stats"
- "sharma vs pace bowlers" → player1: "RG Sharma", vs_conditions: "vs_pace", query_type: "player_stats"
- "bumrah vs right hander" → player1: "JJ Bumrah", handedness: "right_handed", query_type: "player_stats"
- "kohli's recent form" → player1: "V Kohli", time_period: "recent", query_type: "form_guide"
- "kohli's highest score" → player1: "V Kohli", record_type: "highest_score", query_type: "records"
- "top 10 run scorers in 2024" → seasons: [2024], ranking_metric: "runs", query_type: "rankings"
- "kohli at wankhede" → player1: "V Kohli", ground: "Wankhede Stadium", query_type: "ground_insights"
- "bumrah's trend in last 5 matches" → player1: "JJ Bumrah", time_period: "last 5 matches", query_type: "trends"
- "kohli last 5 innings" → player1: "V Kohli", time_period: "last 5 innings", query_type: "trends"
- "bumrah last 10 matches" → player1: "JJ Bumrah", time_period: "last 10 matches", query_type: "trends"
- "kohli vs sharma in powerplay" → player1: "V Kohli", player2: "RG Sharma", match_phase: "powerplay", query_type: "comparative_analysis"
- "who should bat for CSK in powerplay" → opposition_team: "CSK", match_phase: "powerplay", query_type: "predictions"
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=500
            )
            
            response_text = response.choices[0].message.content.strip()
            parsed = json.loads(response_text)
            
            # Normalize and validate player/team names
            if parsed.get('player1'):
                canonical = self._get_canonical_player_name(str(parsed['player1']))
                if canonical:
                    parsed['player1'] = canonical
            
            if parsed.get('player2'):
                canonical = self._get_canonical_player_name(str(parsed['player2']))
                if canonical:
                    parsed['player2'] = canonical
            
            if parsed.get('opposition_team'):
                canonical = self._get_canonical_team_name(str(parsed['opposition_team']))
                if canonical:
                    parsed['opposition_team'] = canonical
            
            # Normalize filter values to snake_case lowercase
            if parsed.get('match_phase'):
                parsed['match_phase'] = str(parsed['match_phase']).lower().replace(' ', '_').replace('-', '_')
            if parsed.get('match_situation'):
                parsed['match_situation'] = str(parsed['match_situation']).lower().replace(' ', '_').replace('-', '_')
            if parsed.get('bowler_type'):
                parsed['bowler_type'] = str(parsed['bowler_type']).lower().replace(' ', '_').replace('-', '_')
            if parsed.get('batter_role'):
                parsed['batter_role'] = str(parsed['batter_role']).lower().replace(' ', '_').replace('-', '_')
            if parsed.get('vs_conditions'):
                parsed['vs_conditions'] = str(parsed['vs_conditions']).lower().replace(' ', '_').replace('-', '_')
            
            return parsed
            
        except (json.JSONDecodeError, Exception) as e:
            # Fallback: Extract keywords AND entities
            player1 = self._resolve_player_name(query)
            player2 = None
            team = self._resolve_team_name(query)
            
            # Try to extract second player from "vs" comparison
            if ' vs ' in query.lower() or ' against ' in query.lower():
                separator = ' vs ' if ' vs ' in query.lower() else ' against '
                parts = query.lower().split(separator)
                if len(parts) >= 2:
                    player2 = self._resolve_player_name(parts[1])
            
            # Extract filter keywords using pattern matching
            extracted_filters = self._extract_filter_keywords(query)
            
            # Determine query type
            determined_type = 'general'
            if player1 and player2:
                determined_type = 'head_to_head'
            elif player1:
                determined_type = 'player_stats'
            elif team:
                determined_type = 'team_comparison'
            
            # Determine query_type based on extracted filters
            if extracted_filters.get('time_period') and player1:
                determined_type = 'trends'
            
            return {
                "player1": player1,
                "player2": player2,
                "venue": None,
                "seasons": extracted_filters.get('seasons'),
                "bowler_type": extracted_filters.get('bowler_type'),
                "match_phase": extracted_filters.get('match_phase'),
                "match_situation": extracted_filters.get('match_situation'),
                "opposition_team": team,
                "batter_role": extracted_filters.get('batter_role'),
                "vs_conditions": extracted_filters.get('vs_conditions'),
                "ground": extracted_filters.get('ground'),
                "handedness": extracted_filters.get('handedness'),
                "inning": extracted_filters.get('inning'),
                "match_type": extracted_filters.get('match_type'),
                "time_period": extracted_filters.get('time_period'),
                "record_type": None,
                "comparison_type": None,
                "ranking_metric": None,
                "player_list": None,
                "form_filter": None,
                "query_type": determined_type,
                "interpretation": f"Comparing {player1} vs {player2}" if (player1 and player2) else (f"Stats for {player1}" if player1 else "Cricket query")
            }
    
    def _get_canonical_player_name(self, player_input: str) -> Optional[str]:
        """Get canonical player name using loaded aliases with fuzzy matching"""
        if not player_input:
            return None
        
        player_lower = player_input.lower().strip()
        
        # Direct match in aliases
        if player_lower in self.player_aliases:
            players_list = self.player_aliases[player_lower]
            if players_list:
                best_player = max(players_list, key=lambda p: len(self._canonical_aliases.get(p, [])))
                return best_player
        
        # Check if it's already a canonical name in dataset
        for player in self.all_players:
            if player and player.lower() == player_lower:
                return player
        
        # Fuzzy match: partial word match (last name matching)
        for player in self.all_players:
            if player:
                player_lower_name = player.lower()
                # Check if query is a substring or player is a substring (exact partial match)
                if player_lower in player_lower_name or player_lower_name in player_lower:
                    return player
        
        # Advanced fuzzy matching: use Levenshtein similarity for similar-sounding names
        # Example: "bishnoi" should match "ravi bishnoi"
        best_match = None
        best_score = 0.0
        threshold = 0.6  # Require 60% similarity
        
        for player in self.all_players:
            if player:
                # Split player name and check each part
                player_parts = player.lower().split()
                for part in player_parts:
                    similarity = SequenceMatcher(None, player_lower, part).ratio()
                    if similarity > best_score and similarity >= threshold:
                        best_score = similarity
                        best_match = player
        
        if best_match:
            return best_match
        
        return None
    
    def _get_canonical_team_name(self, team_input: str) -> Optional[str]:
        """Get canonical team name using loaded aliases"""
        if not team_input:
            return None
        
        team_lower = team_input.lower().strip()
        
        # Direct alias match
        if team_lower in self.team_aliases:
            return self.team_aliases[team_lower]
        
        # Already canonical
        for team in self.all_teams:
            if team and team.lower() == team_lower:
                return team
        
        # Fuzzy match
        for team in self.all_teams:
            if team and (team.lower() in team_lower or team_lower in team.lower()):
                return team
        
        return None
    
    def get_response(self, query: str) -> str:
        """
        Main method: Takes user query and returns analytics response
        Supports 10 query types: player_stats, head_to_head, team_comparison, trends, 
        records, rankings, ground_insights, form_guide, comparative_analysis, predictions
        """
        
        # Parse the query
        parsed = self.parse_query(query)
        player1 = parsed.get('player1')
        player2 = parsed.get('player2')
        venue = parsed.get('venue')
        seasons = parsed.get('seasons')
        bowler_type = parsed.get('bowler_type')
        match_phase = parsed.get('match_phase')
        match_situation = parsed.get('match_situation')
        opposition_team = parsed.get('opposition_team')
        batter_role = parsed.get('batter_role')
        vs_conditions = parsed.get('vs_conditions')
        ground = parsed.get('ground')
        handedness = parsed.get('handedness')
        inning = parsed.get('inning')
        match_type = parsed.get('match_type')
        form_filter = parsed.get('form_filter')
        
        # New filters for enhanced query types
        time_period = parsed.get('time_period')
        record_type = parsed.get('record_type')
        comparison_type = parsed.get('comparison_type')
        ranking_metric = parsed.get('ranking_metric')
        player_list = parsed.get('player_list')
        
        # Canonicalize opposition_team using team aliases
        if opposition_team:
            opposition_team = self._get_canonical_team_name(opposition_team)
        query_type = parsed.get('query_type')
        
        # Validation: Ensure query has cricket-relevant entity
        has_cricket_entity = player1 or player2 or venue or opposition_team or ranking_metric or record_type or query_type in ('team_stats', 'mom_ranking', 'mom_final', 'mom_season', 'mom_player', 'debut_match', 'last_match', 'weakness', 'strength', 'rankings', 'records')
        
        if not has_cricket_entity:
            return f"🏏 I understood you're asking about: {parsed['interpretation']}\n\n**Please ask something specific about IPL cricket:**\n- 'kohli vs bumrah in powerplay'\n- 'kohli's recent form'\n- 'top 10 run scorers'\n- 'bumrah at wankhede'\n- 'how many matches has CSK played'"
        
        try:
            # Determine query type if not set correctly or set to 'general'
            # IMPORTANT: Check time_period FIRST - it's highly specific
            if not query_type or query_type == 'general':
                if time_period and player1:
                    query_type = 'trends'
                elif player1 and player2:
                    query_type = 'head_to_head'
                elif ranking_metric or (seasons and not player1):
                    query_type = 'rankings'
                elif record_type:
                    query_type = 'records'
                elif ground and player1:
                    query_type = 'ground_insights'
                elif player1:
                    query_type = 'player_stats'
                elif opposition_team:
                    query_type = 'team_comparison'
            
            # Route to appropriate handler based on query type
            if query_type == 'head_to_head' and player1 and player2:
                return self._get_head_to_head_response(player1, player2, venue, seasons, 
                                                        match_phase=match_phase, match_situation=match_situation,
                                                        bowler_type=bowler_type, opposition_team=opposition_team,
                                                        vs_conditions=vs_conditions, ground=ground,
                                                        handedness=handedness, inning=inning, match_type=match_type)
            
            elif query_type == 'player_stats' and player1:
                return self._get_player_stats_response(player1, seasons, 
                                                       match_phase=match_phase, match_situation=match_situation,
                                                       bowler_type=bowler_type, opposition_team=opposition_team,
                                                       batter_role=batter_role, vs_conditions=vs_conditions,
                                                       ground=ground, handedness=handedness, inning=inning, 
                                                       match_type=match_type)
            
            elif query_type == 'trends' and player1:
                return self._get_trends_response(player1, time_period=time_period, 
                                                 match_phase=match_phase, match_situation=match_situation,
                                                 seasons=seasons)
            
            elif query_type == 'records':
                return self._get_records_response(player=player1, record_type=record_type, 
                                                  seasons=seasons, match_phase=match_phase,
                                                  opposition_team=opposition_team)
            
            elif query_type == 'rankings':
                return self._get_rankings_response(metric=ranking_metric, seasons=seasons,
                                                   match_phase=match_phase, ground=ground, limit=10)
            
            elif query_type == 'ground_insights' and player1 and ground:
                return self._get_ground_insights_response(player1, ground)
            
            elif query_type == 'form_guide':
                return self._get_form_guide_response(player=player1, time_period=time_period)
            
            elif query_type == 'comparative_analysis' and (player1 or player_list):
                return self._get_comparative_analysis_response(player1=player1, player2=player2,
                                                               player_list=player_list, 
                                                               comparison_type=comparison_type,
                                                               match_phase=match_phase)
            
            elif query_type == 'predictions':
                return self._get_predictions_response(opposition_team=opposition_team, 
                                                      match_phase=match_phase)
            
            elif query_type == 'team_stats':
                # Handle team stats queries - resolve team name if not already done
                if ranking_metric == 'best_team':
                    return self._get_team_stats_response('all', metric='best_team')
                elif ranking_metric == 'titles' and seasons:
                    return self._get_ipl_winner_response(seasons[0])
                elif opposition_team:
                    # Check if this is a team summary query (team_summary metric)
                    if ranking_metric == 'team_summary':
                        return self._get_team_summary_response(opposition_team)
                    else:
                        return self._get_team_stats_response(opposition_team, metric=ranking_metric)
                else:
                    # Special handling for "who won ipl YYYY" or "who won ipl season XX" queries
                    import re
                    year_match = re.search(r'who won ipl (\d{4})', query.lower())
                    if year_match:
                        year = int(year_match.group(1))
                        return self._get_ipl_winner_response(year)
                    
                    season_match = re.search(r'who won ipl season (\d+)', query.lower())
                    if season_match:
                        season_num = int(season_match.group(1))
                        year = self._season_number_to_year(season_num)
                        if year:
                            return self._get_ipl_winner_response(year)
                        else:
                            return f"❌ Invalid IPL season number. Valid seasons are 1-18 (2008-2025)."
                    
                    # Team metric detected but name not resolved - use GPT to extract team name
                    team_from_query = self._resolve_team_name(query) or self._extract_team_name_with_gpt(query)
                    if team_from_query:
                        return self._get_team_stats_response(team_from_query, metric=ranking_metric)
                    else:
                        return "❌ I detected a team statistics question, but couldn't identify which team. Please specify the team name (e.g., CSK, MI, RCB, KKR, DC, SRH, RR, GT, LSG, PBKS)"
            
            elif query_type == 'team_comparison' and opposition_team:
                return self._get_team_stats_response(opposition_team)
            
            elif query_type == 'debut_match' and player1:
                return self._get_debut_match_response(player1)
            
            elif query_type == 'last_match' and player1:
                return self._get_last_match_response(player1)
            
            elif query_type == 'weakness' and player1:
                return self._get_weakness_analysis_response(player1)
            
            elif query_type == 'strength' and player1:
                return self._get_strength_analysis_response(player1)
            
            elif query_type == 'mom_player' and player1:
                return self._get_mom_count_response(player1, seasons=seasons)
            
            elif query_type == 'mom_final':
                return self._get_mom_in_finals_response(seasons=seasons)
            
            elif query_type == 'mom_ranking':
                return self._get_top_mom_response(limit=15)
            
            elif query_type == 'mom_season' and seasons:
                return self._get_mom_by_season_response(seasons)
            
            # ===== NEW ADVANCED METRICS HANDLERS =====
            
            elif query_type == 'strike_rate' and player1:
                return self._get_strike_rate_response(player1, seasons)
            
            elif query_type == 'economy_rate' and player1:
                return self._get_economy_rate_response(player1, seasons)
            
            elif query_type == 'powerplay_performance' and player1:
                return self._get_powerplay_response(player1, seasons, opposition_team=opposition_team)
            
            elif query_type == 'death_overs_performance' and player1:
                return self._get_death_overs_response(player1, seasons)
            
            elif query_type == 'player_comparison' and player1 and player2:
                return self._get_head_to_head_response(player1, player2, seasons=seasons,
                                                        match_phase=match_phase, match_situation=match_situation)
            
            elif player1:
                # Default to player stats if we have a player
                return self._get_player_stats_response(player1, seasons, 
                                                       match_phase=match_phase, match_situation=match_situation,
                                                       bowler_type=bowler_type, opposition_team=opposition_team,
                                                       batter_role=batter_role, vs_conditions=vs_conditions)
            else:
                return f"I understood you're asking about: {parsed['interpretation']}\n\nPlease ask something like:\n- 'kohli statistics'\n- 'kohli vs bumrah in powerplay'\n- 'kohli's recent form'\n- 'top 10 run scorers in 2024'\n- 'kohli at wankhede'"
        
        except Exception as e:
            return f"Error processing query: {str(e)}\n\nPlease try again with a clearer query."
    
    def _get_head_to_head_response(self, player1: str, player2: str, venue: Optional[str] = None, 
                                    seasons: List[int] = None, match_phase: Optional[str] = None,
                                    match_situation: Optional[str] = None, bowler_type: Optional[str] = None,
                                    opposition_team: Optional[str] = None, vs_conditions: Optional[str] = None,
                                    ground: Optional[str] = None, handedness: Optional[str] = None,
                                    inning: Optional[int] = None, match_type: Optional[str] = None) -> str:
        """Get head-to-head comparison between two players with comprehensive filters"""
        
        try:
            # Find actual player names using fuzzy matching
            found_player1 = self.stats_engine.find_player(player1)
            found_player2 = self.stats_engine.find_player(player2)
            
            if not found_player1 or not found_player2:
                return f"Could not find players. Searching for: {player1}, {player2}"
            
            # Build filters dict with all available filters
            filters = {}
            if seasons:
                filters['seasons'] = seasons
            if match_phase:
                filters['match_phase'] = match_phase
            if match_situation:
                filters['match_situation'] = match_situation
            if bowler_type:
                filters['bowler_type'] = bowler_type
            if opposition_team:
                filters['opposition_team'] = opposition_team
            if vs_conditions:
                filters['vs_conditions'] = vs_conditions
            if ground:
                filters['ground'] = ground
            if handedness:
                filters['handedness'] = handedness
            if inning:
                filters['innings_order'] = inning  # stats_engine uses 'innings_order'
            if match_type:
                filters['match_type'] = match_type
            
            # Get H2H stats from stats engine
            h2h_data = self.stats_engine.get_player_head_to_head(found_player1, found_player2, 
                                                                  filters if filters else None)
            
            if h2h_data.get('error'):
                return f"Could not find head-to-head data between {found_player1} and {found_player2}. They may not have faced each other."
            
            # Extract actual batter and bowler from stats engine (order-independent)
            actual_batter = h2h_data.get('batter', found_player1)
            actual_bowler = h2h_data.get('bowler', found_player2)
            
            # Generate intelligent insights
            insights = []
            
            # Deliveries and runs analysis
            deliveries = h2h_data['deliveries']
            runs = h2h_data['runs']
            strike_rate = h2h_data['strike_rate']
            dot_balls = h2h_data.get('dot_balls', 0)
            
            if deliveries > 0:
                # Strike rate insights
                if strike_rate > 150:
                    insights.append(f"🔥 **Aggressive Approach**: {actual_batter} has been very aggressive vs {actual_bowler} with SR of {strike_rate:.1f}")
                elif strike_rate < 100:
                    insights.append(f"🛡️ **Cautious**: {actual_batter} plays cautiously vs {actual_bowler} (SR: {strike_rate:.1f})")
                
                # Dot ball analysis
                dot_percentage = (dot_balls / deliveries) * 100 if deliveries > 0 else 0
                if dot_percentage > 40:
                    insights.append(f"📊 **High Dot Ball Rate**: {dot_percentage:.1f}% dot balls faced - facing difficulty")
                elif dot_percentage < 20:
                    insights.append(f"⚡ **Scoring Intent**: Only {dot_percentage:.1f}% dot balls - {actual_batter} is finding the gaps")
                
                # Wicket/Dismissal insights (from runs data - proxy for control)
                if runs == 0 and deliveries > 3:
                    insights.append(f"😱 **Dominant Bowler**: {actual_bowler} has been exceptional - 0 runs in {deliveries} deliveries!")
                elif runs < deliveries:
                    insights.append(f"💪 **Bowler's Strength**: {actual_bowler} restricts {actual_batter} effectively")
            
            # Format main response
            response = f"**Head-to-Head: {actual_batter} vs {actual_bowler}**\n\n"
            
            # Filter context
            filters_context = []
            if seasons:
                filters_context.append(f"📅 {', '.join(str(s) for s in seasons)}")
            if match_phase:
                filters_context.append(f"🎯 {match_phase.replace('_', ' ').title()}")
            if match_situation:
                filters_context.append(f"⚙️ {match_situation.replace('_', ' ').title()}")
            if ground:
                filters_context.append(f"📍 {ground}")
            if handedness:
                filters_context.append(f"👤 {handedness.replace('_', ' ').title()}")
            
            if filters_context:
                response += f"*{' • '.join(filters_context)}*\n\n"
            
            # H2H Stats - Compact Format
            h2h_data_dict = {
                'Deliveries': deliveries,
                'Runs': runs,
                'SR': f"{strike_rate:.1f}",
                'Dots': f"{dot_balls} ({dot_percentage:.0f}%)",
            }
            if venue:
                h2h_data_dict['Venue'] = venue
            
            response += self._format_compact_table("Head-to-Head Stats", h2h_data_dict)
            
            # Add insights section
            if insights:
                response += f"**Key Insights:**\n"
                for insight in insights:
                    response += f"• {insight}\n"
            
            response += f"\n{h2h_data.get('summary', '')}"
            
            return response
        
        except Exception as e:
            return f"Error getting head-to-head data: {str(e)}"
    
    def _format_compact_table(self, title: str, data: Dict, style: str = "compact") -> str:
        """Format stats as a compact, horizontal table for better UI
        
        Args:
            title: Table title
            data: Dictionary of metric -> value
            style: 'compact' (single row) or 'grid' (two rows)
        
        Returns:
            Formatted markdown table
        """
        response = f"**{title}**\n\n"
        
        if style == "compact":
            # Single row format: 5-6 columns
            keys = list(data.keys())
            values = [str(data[k]) for k in keys]
            
            # Create header row
            response += "| " + " | ".join(keys[:6]) + " |\n"
            response += "|" + "|".join(["---"] * min(6, len(keys))) + "|\n"
            response += "| " + " | ".join(values[:6]) + " |\n"
            
            # If more than 6 items, add second row
            if len(keys) > 6:
                response += "\n| " + " | ".join(keys[6:]) + " |\n"
                response += "|" + "|".join(["---"] * (len(keys) - 6)) + "|\n"
                response += "| " + " | ".join(values[6:]) + " |\n"
        
        return response + "\n"
    
    def _get_player_stats_response(self, player: str, seasons: List[int] = None, 
                                    match_phase: Optional[str] = None, match_situation: Optional[str] = None,
                                    bowler_type: Optional[str] = None, opposition_team: Optional[str] = None,
                                    batter_role: Optional[str] = None, vs_conditions: Optional[str] = None,
                                    ground: Optional[str] = None, handedness: Optional[str] = None,
                                    inning: Optional[int] = None, match_type: Optional[str] = None) -> str:
        """Get player statistics with comprehensive filters: phases, situations, grounds, years, handedness, etc."""
        
        try:
            # Find player with fuzzy matching
            found_player = self.stats_engine.find_player(player)
            if not found_player:
                return f"Player '{player}' not found in IPL dataset. Try searching for similar names."
            
            # Build filters
            filters = {}
            if seasons:
                filters['seasons'] = seasons
            if match_phase:
                filters['match_phase'] = match_phase
            if match_situation:
                filters['match_situation'] = match_situation
            if bowler_type:
                filters['bowler_type'] = bowler_type
            if opposition_team:
                filters['opposition_team'] = opposition_team
            if batter_role:
                filters['batter_role'] = batter_role
            if vs_conditions:
                filters['vs_conditions'] = vs_conditions
            if ground:
                filters['ground'] = ground
            if handedness:
                filters['handedness'] = handedness
            if inning:
                filters['innings_order'] = inning  # stats_engine uses 'innings_order'
            if match_type:
                filters['match_type'] = match_type
            
            # Get stats with optional filters
            stats = self.stats_engine.get_player_stats(found_player, filters if filters else None)
            
            if not stats or 'error' in stats:
                season_text = f" in {seasons}" if seasons else ""
                filter_text = f" {match_phase}" if match_phase else ""
                return f"Player '{found_player}' has no data{season_text}{filter_text} in IPL dataset."
            
            response = f"**🏏 {found_player}**"
            if ground:
                response += f" at {ground}"
            if seasons:
                response += f" ({', '.join(str(s) for s in seasons)})"
            if match_phase:
                response += f" • {match_phase.replace('_', ' ').title()}"
            if match_situation:
                response += f" • {match_situation.replace('_', ' ').title()}"
            if opposition_team:
                response += f" vs {opposition_team}"
            response += "\n\n"
            
            if 'batting' in stats and stats['batting']:
                bat = stats['batting']
                
                # Create compact batting stats table
                batting_data = {
                    'Matches': bat.get('matches', 0),
                    'Balls': bat.get('balls', 0),
                    'Runs': bat.get('runs', 0),
                    'Avg': f"{bat.get('average', 0):.1f}",
                    'SR': f"{bat.get('strike_rate', 0):.1f}",
                    'HS': bat.get('highest_score', 0),
                    '100s': bat.get('centuries', 0),
                    '50s': bat.get('fifties', 0),
                    '4s': bat.get('fours', 0),
                    '6s': bat.get('sixes', 0),
                }
                
                # Remove highest_score, centuries, fifties if not main query
                if vs_conditions or match_phase or match_situation:
                    response += self._format_compact_table("🏏 Batting", {
                        'Matches': batting_data['Matches'],
                        'Balls': batting_data['Balls'],
                        'Runs': batting_data['Runs'],
                        'Avg': batting_data['Avg'],
                        'SR': batting_data['SR'],
                        'Fours': batting_data['4s'],
                        'Sixes': batting_data['6s'],
                    })
                else:
                    response += self._format_compact_table("🏏 Batting", batting_data)
            
            if 'bowling' in stats and stats['bowling']:
                bowl = stats['bowling']
                
                # Create compact bowling stats table
                bowling_data = {
                    'Matches': bowl.get('matches', 0),
                    'Balls': bowl.get('balls', 0),
                    'Wickets': bowl.get('wickets', 0),
                    'Runs': bowl.get('runs_conceded', 0),
                    'Avg': f"{bowl.get('average', 0):.1f}",
                    'Econ': f"{bowl.get('economy', 0):.2f}",
                    'Best': str(bowl.get('best_figures', 'N/A')),
                    'Maidens': bowl.get('maiden_overs', 0),
                }
                response += self._format_compact_table("🎳 Bowling", bowling_data)
            
            return response
        
        except Exception as e:
            return f"Error getting player stats: {str(e)}"
    
    def _get_player_primary_skill(self, player: str) -> str:
        """Determine if player is primarily a batter, bowler, or all-rounder"""
        try:
            overall_stats = self.stats_engine.get_player_stats(player)
            if not overall_stats:
                return 'unknown'
            
            batting_matches = overall_stats.get('batting', {}).get('matches', 0)
            bowling_matches = overall_stats.get('bowling', {}).get('matches', 0)
            
            # If only bats
            if batting_matches > 0 and bowling_matches == 0:
                return 'batter'
            # If only bowls
            elif bowling_matches > 0 and batting_matches == 0:
                return 'bowler'
            # If both with significant usage
            elif batting_matches > 0 and bowling_matches > 0:
                # Check which one is more frequently used
                batting_balls = overall_stats.get('batting', {}).get('balls', 0)
                bowling_balls = overall_stats.get('bowling', {}).get('balls', 0)
                
                if bowling_balls > batting_balls:
                    return 'bowler'  # Primary skill is bowling
                elif batting_balls > bowling_balls:
                    return 'batter'  # Primary skill is batting
                else:
                    return 'all-rounder'  # Equal usage
            else:
                return 'unknown'
        except:
            return 'unknown'
    
    def _get_trends_response(self, player: str, time_period: Optional[str] = None, 
                            match_phase: Optional[str] = None, 
                            match_situation: Optional[str] = None,
                            seasons: Optional[List[int]] = None) -> str:
        """Get performance trend analysis for a player - shows appropriate stats based on primary skill"""
        try:
            found_player = self.stats_engine.find_player(player)
            if not found_player:
                return f"Player '{player}' not found."
            
            # Parse time period to get N matches/innings
            n_period = 5  # Default
            
            if time_period:
                time_lower = time_period.lower()
                import re
                
                # Extract the number from "last N"
                match = re.search(r'(\d+)', time_lower)
                if match:
                    n_period = int(match.group(1))
            
            # Determine player's primary skill
            primary_skill = self._get_player_primary_skill(found_player)
            
            # For bowlers or all-rounders: get last N matches (show bowling first)
            # For batters: get last N innings (show batting)
            if primary_skill == 'bowler':
                return self._get_bowler_trends(found_player, n_period, match_phase, match_situation)
            elif primary_skill == 'all-rounder':
                return self._get_all_rounder_trends(found_player, n_period, match_phase, match_situation)
            else:  # batter or unknown - default to batting
                return self._get_batter_trends(found_player, n_period, match_phase, match_situation)
        
        except Exception as e:
            return f"Error analyzing trends: {str(e)}"
    
    def _get_batter_trends(self, player: str, n_period: int, match_phase: Optional[str] = None, 
                           match_situation: Optional[str] = None) -> str:
        """Show batting performance trends for batters"""
        try:
            # Get last N innings data
            innings_data = self.stats_engine.get_last_n_innings(player, n_period)
            
            if not innings_data:
                overall_stats = self.stats_engine.get_player_stats(player)
                if overall_stats and 'batting' in overall_stats and overall_stats['batting']:
                    response = f"📈 **{player} - Career Batting Stats (No Recent Innings Data)**\n\n"
                    response += "🏏 **Batting Statistics**\n\n"
                    bat = overall_stats['batting']
                    response += "| Metric | Value |\n|--------|-------|\n"
                    response += f"| Matches | {bat.get('matches', 0)} |\n"
                    response += f"| Runs | {bat.get('runs', 0)} |\n"
                    response += f"| Average | {bat.get('average', 0):.2f} |\n"
                    response += f"| Strike Rate | {bat.get('strike_rate', 0):.2f} |\n\n"
                    return response
                return f"No data available for {player}."
            
            # Filter meaningful innings (3+ balls)
            meaningful_innings = [i for i in innings_data if i['balls'] >= 3]
            
            if not meaningful_innings:
                return f"No recent batting data for {player}."
            
            # Show batting breakdown
            response = f"📈 **{player} - Last {len(meaningful_innings)} Batting Innings**\n\n"
            response += "🏏 **Batting Performance**\n\n"
            response += "| Inning | Opposition | Runs | Balls | SR |\n"
            response += "|--------|------------|------|-------|----|\n"
            
            for i, inning in enumerate(meaningful_innings, 1):
                sr = (inning['runs'] / inning['balls'] * 100) if inning['balls'] > 0 else 0
                # Show asterisk on score ONLY if not out (dismissed = False)
                runs_display = f"{inning['runs']}*" if inning['balls'] > 0 and not inning['dismissed'] else str(inning['runs'])
                response += f"| {i} | {inning['opposition'][:12]} | {runs_display} | {inning['balls']} | {sr:.1f} |\n"
            
            response += "\n"
            
            # Calculate averages
            total_runs = sum(m['runs'] for m in meaningful_innings)
            total_balls = sum(m['balls'] for m in meaningful_innings)
            avg_sr = (total_runs / total_balls * 100) if total_balls > 0 else 0
            innings_count = len([m for m in meaningful_innings if m['balls'] > 0])
            
            if innings_count > 0:
                response += f"**Recent Stats**: Average {total_runs / innings_count:.1f} | Strike Rate {avg_sr:.1f}\n\n"
            
            return response
        except Exception as e:
            return f"Error analyzing batter trends: {str(e)}"
    
    def _get_bowler_trends(self, player: str, n_period: int, match_phase: Optional[str] = None, 
                          match_situation: Optional[str] = None) -> str:
        """Show bowling performance trends for bowlers"""
        try:
            # Get last N matches data
            matches_data = self.stats_engine.get_last_n_matches(player, n_period)
            
            if not matches_data:
                return f"No recent data available for {player}."
            
            # Show bowling breakdown first
            response = f"📈 **{player} - Last {len(matches_data)} Matches Bowling Performance**\n\n"
            response += "🎳 **Bowling Stats**\n\n"
            response += "| Match # | Opposition | Wickets | Runs | Balls | Economy |\n"
            response += "|---------|------------|---------|------|-------|----------|\n"
            
            bowled_count = 0
            for i, match in enumerate(matches_data, 1):
                bowl = match['bowling']
                if bowl['balls'] > 0:
                    overs = bowl['balls'] / 6
                    economy = (bowl['runs'] / overs) if overs > 0 else 0
                    response += f"| {i} | {match['opposition'][:12]} | {bowl['wickets']} | {bowl['runs']} | {bowl['balls']} | {economy:.2f} |\n"
                    bowled_count += 1
                else:
                    response += f"| {i} | {match['opposition'][:12]} | - | - | - | Did not bowl |\n"
            
            response += "\n"
            
            # Calculate bowling averages
            total_wickets = sum(m['bowling']['wickets'] for m in matches_data if m['bowling']['balls'] > 0)
            total_runs_conceded = sum(m['bowling']['runs'] for m in matches_data if m['bowling']['balls'] > 0)
            total_balls_bowled = sum(m['bowling']['balls'] for m in matches_data if m['bowling']['balls'] > 0)
            
            if total_balls_bowled > 0:
                avg_economy = (total_runs_conceded / (total_balls_bowled / 6))
                response += f"**Recent Bowling Stats**: {total_wickets} wickets | Economy {avg_economy:.2f}\n\n"
            
            # Also show batting stats if the bowler has meaningful batting
            batting_data = [m for m in matches_data if m.get('batting', {}).get('balls', 0) >= 3]
            if batting_data:
                response += "---\n\n"
                response += f"🏏 **Also Contributed with Bat**\n\n"
                response += "| Match # | Opposition | Runs | Balls | SR |\n"
                response += "|---------|------------|------|-------|----|\n"
                
                for i, match in enumerate(batting_data, 1):
                    bat = match['batting']
                    if bat['balls'] > 0:
                        sr = (bat['runs'] / bat['balls'] * 100) if bat['balls'] > 0 else 0
                        response += f"| {i} | {match['opposition'][:12]} | {bat['runs']} | {bat['balls']} | {sr:.1f} |\n"
            
            return response
        except Exception as e:
            return f"Error analyzing bowler trends: {str(e)}"
    
    def _get_all_rounder_trends(self, player: str, n_period: int, match_phase: Optional[str] = None, 
                               match_situation: Optional[str] = None) -> str:
        """Show both batting and bowling trends for all-rounders"""
        try:
            matches_data = self.stats_engine.get_last_n_matches(player, n_period)
            
            if not matches_data:
                return f"No recent data available for {player}."
            
            response = f"📈 **{player} - Last {len(matches_data)} Matches Performance (All-Rounder)**\n\n"
            
            # Batting section
            batting_data = [m for m in matches_data if m.get('batting', {}).get('balls', 0) >= 3]
            if batting_data:
                response += "🏏 **Batting Performance**\n\n"
                response += "| Match # | Opposition | Runs | Balls | SR |\n"
                response += "|---------|------------|------|-------|----|\n"
                
                for i, match in enumerate(batting_data, 1):
                    bat = match['batting']
                    sr = (bat['runs'] / bat['balls'] * 100) if bat['balls'] > 0 else 0
                    response += f"| {i} | {match['opposition'][:12]} | {bat['runs']} | {bat['balls']} | {sr:.1f} |\n"
                
                response += "\n"
            
            # Bowling section
            bowling_data = [m for m in matches_data if m.get('bowling', {}).get('balls', 0) > 0]
            if bowling_data:
                response += "🎳 **Bowling Performance**\n\n"
                response += "| Match # | Opposition | Wickets | Runs | Economy |\n"
                response += "|---------|------------|---------|------|----------|\n"
                
                for i, match in enumerate(bowling_data, 1):
                    bowl = match['bowling']
                    overs = bowl['balls'] / 6
                    economy = (bowl['runs'] / overs) if overs > 0 else 0
                    response += f"| {i} | {match['opposition'][:12]} | {bowl['wickets']} | {bowl['runs']} | {economy:.2f} |\n"
                
                response += "\n"
            
            # Overall summary
            if batting_data or bowling_data:
                bat_runs = sum(m['batting']['runs'] for m in matches_data if m['batting']['balls'] >= 3)
                ball_wickets = sum(m['bowling']['wickets'] for m in matches_data if m['bowling']['balls'] > 0)
                response += f"**Recent Impact**: {bat_runs} runs | {ball_wickets} wickets\n\n"
            
            return response
        except Exception as e:
            return f"Error analyzing all-rounder trends: {str(e)}"
    
    
    def _get_records_response(self, player: Optional[str] = None, record_type: Optional[str] = None,
                             seasons: Optional[List[int]] = None,
                             match_phase: Optional[str] = None,
                             opposition_team: Optional[str] = None) -> str:
        """Get record information for a player or overall league records or team records"""
        try:
            # If team is specified, get team records instead
            if opposition_team and not player:
                return self._get_team_records(opposition_team, record_type)
            
            # If no player specified, show overall league records
            if not player:
                return self._get_overall_records(record_type, seasons)
            
            found_player = self.stats_engine.find_player(player)
            if not found_player:
                return f"Player '{player}' not found."
            
            # If a specific record_type is requested, try to return a concise answer
            if record_type:
                concise_response = self._get_single_record_answer(found_player, record_type)
                if concise_response:
                    return concise_response
            
            # Get player records
            records = self.stats_engine.get_player_records(found_player)
            
            if 'error' in records:
                return f"No record data available for {found_player}."
            
            response = f"🏆 **{found_player} - IPL Records**\n\n"
            
            # Batting records
            bat_records = records.get('batting_records', {})
            response += "🏏 **Batting Records**\n\n"
            response += "| Record | Value |\n|--------|-------|\n"
            response += f"| Highest Score | {bat_records.get('highest_score', 0)} |\n"
            response += f"| Total Runs | {bat_records.get('total_runs', 0)} |\n"
            response += f"| Total Matches | {bat_records.get('total_matches', 0)} |\n"
            response += f"| Centuries | {bat_records.get('centuries', 0)} |\n"
            response += f"| Half-Centuries | {bat_records.get('half_centuries', 0)} |\n"
            response += f"| Sixes | {bat_records.get('total_sixes', 0)} |\n"
            response += f"| Fours | {bat_records.get('total_fours', 0)} |\n"
            response += f"| Average | {bat_records.get('batting_average', 0):.2f} |\n"
            response += f"| Strike Rate | {bat_records.get('strike_rate', 0):.2f} |\n\n"
            
            # Bowling records
            bowl_records = records.get('bowling_records', {})
            if bowl_records.get('total_wickets', 0) > 0:
                response += "🎳 **Bowling Records**\n\n"
                response += "| Record | Value |\n|--------|-------|\n"
                response += f"| Total Wickets | {bowl_records.get('total_wickets', 0)} |\n"
                response += f"| Best Figures | {bowl_records.get('best_figures', 'N/A')} |\n"
                response += f"| Total Matches | {bowl_records.get('total_matches', 0)} |\n"
                response += f"| Runs Conceded | {bowl_records.get('runs_conceded', 0)} |\n"
                response += f"| Economy | {bowl_records.get('economy', 0):.2f} |\n"
                response += f"| Average | {bowl_records.get('bowling_average', 0):.2f} |\n"
                response += f"| Maiden Overs | {bowl_records.get('maiden_overs', 0)} |\n\n"
            
            return response
        
        except Exception as e:
            return f"Error retrieving records: {str(e)}"
    
    def _get_team_records(self, team: str, record_type: Optional[str] = None) -> str:
        """Get records specific to a team (highest team score, team performance, etc.)"""
        try:
            found_team = self.stats_engine.find_team(team)
            if not found_team:
                return f"Team '{team}' not found."
            
            display_team = self._normalize_team_name(found_team)
            
            # Default to highest team score if no specific record type
            if not record_type:
                record_type = 'highest_team_score'
            
            # Map highest_score to highest_team_score for teams
            if record_type == 'highest_score':
                record_type = 'highest_team_score'
            
            if record_type == 'highest_team_score' or record_type == 'highest_total':
                # Get highest team score by this team
                team_matches = self.matches_df[
                    (self.matches_df['team1'] == found_team) | (self.matches_df['team2'] == found_team)
                ]
                
                if team_matches.empty:
                    return f"No match data for {display_team}."
                
                # Calculate total runs for each match for this team
                highest_total = 0
                highest_match_id = None
                
                for match_id in team_matches['id']:
                    deliveries = self.deliveries_df[self.deliveries_df['match_id'] == match_id]
                    
                    # Get this team's batting inning
                    match_info = self.matches_df[self.matches_df['id'] == match_id].iloc[0]
                    
                    # Determine which inning this team batted
                    team1_players = deliveries[deliveries['batting_team'] == match_info['team1']]['batter'].unique()
                    team2_players = deliveries[deliveries['batting_team'] == match_info['team2']]['batter'].unique()
                    
                    if found_team == match_info['team1']:
                        team_innings = deliveries[deliveries['batting_team'] == found_team]
                    else:
                        team_innings = deliveries[deliveries['batting_team'] == found_team]
                    
                    if not team_innings.empty:
                        total_runs = team_innings['total_runs'].sum()
                        if total_runs > highest_total:
                            highest_total = total_runs
                            highest_match_id = match_id
                
                if highest_match_id:
                    match_info = self.matches_df[self.matches_df['id'] == highest_match_id].iloc[0]
                    opponent = match_info['team2'] if match_info['team1'] == found_team else match_info['team1']
                    return f"🎯 **{display_team} Highest Team Total**: **{highest_total}** runs against {opponent}"
                else:
                    return f"No scoring data available for {display_team}."
            
            return f"Record type '{record_type}' not yet supported for teams."
        
        except Exception as e:
            return f"Error retrieving team records: {str(e)}"
    
    def _get_single_record_answer(self, player: str, record_type: str) -> Optional[str]:
        """Get a concise one-line answer for specific record queries like 'kohli highest score'"""
        try:
            if record_type == 'highest_score':
                # Get the match where player had their highest score
                player_innings = self.stats_engine.deliveries_df[
                    self.stats_engine.deliveries_df['batter'] == player
                ].groupby('match_id')['batsman_runs'].sum().reset_index()
                
                if player_innings.empty:
                    return f"{player} has no IPL records."
                
                highest_match_id = player_innings.loc[player_innings['batsman_runs'].idxmax(), 'match_id']
                highest_score = int(player_innings['batsman_runs'].max())
                
                # Get match details
                match_details = self.stats_engine.matches_df[
                    self.stats_engine.matches_df['id'] == highest_match_id
                ]
                if match_details.empty:
                    return f"**Highest Score**: {highest_score} runs"
                
                match_row = match_details.iloc[0]
                opponent = match_row['team2'] if match_row['team1'] == player or self._identify_player_team_in_match(player, match_row) == 'team1' else match_row['team1']
                
                return f"🎯 **{player} Highest Score**: **{highest_score}** against {opponent}"
            
            elif record_type == 'most_runs':
                records = self.stats_engine.get_player_records(player)
                total_runs = records.get('batting_records', {}).get('total_runs', 0)
                return f"📊 **{player} Total Runs**: **{total_runs}** runs in IPL"
            
            elif record_type == 'most_wickets':
                records = self.stats_engine.get_player_records(player)
                total_wickets = records.get('bowling_records', {}).get('total_wickets', 0)
                if total_wickets == 0:
                    return None  # Not a bowler
                return f"🎯 **{player} Total Wickets**: **{total_wickets}** wickets in IPL"
            
            elif record_type == 'best_figures':
                records = self.stats_engine.get_player_records(player)
                best_figures = records.get('bowling_records', {}).get('best_figures', None)
                if not best_figures or best_figures == 'N/A':
                    return None  # Not a bowler
                return f"🎯 **{player} Best Figures**: **{best_figures}** in IPL"
            
            elif record_type == 'centuries':
                records = self.stats_engine.get_player_records(player)
                centuries = records.get('batting_records', {}).get('centuries', 0)
                return f"💯 **{player} Centuries in IPL**: **{centuries}** hundred{'s' if centuries != 1 else ''}"
            
            elif record_type == 'fastest_fifty':
                # This would require ball-by-ball data, so return None to use table format
                return None
            
            elif record_type == 'fastest_century':
                # This would require ball-by-ball data, so return None to use table format
                return None
            
            return None
        
        except Exception as e:
            return None  # Fall back to table format if there's an error
    
    def _identify_player_team_in_match(self, player: str, match_row) -> str:
        """Identify which team a player was in for a specific match"""
        # This is simplified - in a real scenario we'd check the deliveries table
        return 'team1'
    
    def _get_debut_match_response(self, player: str) -> str:
        """Get details of player's debut (first IPL) match"""
        try:
            found_player = self.stats_engine.find_player(player)
            if not found_player:
                return f"❌ Could not find player: {player}"
            
            # Get all deliveries for this player (either as batter or bowler)
            player_deliveries = self.deliveries_df[
                (self.deliveries_df['batter'] == found_player) | 
                (self.deliveries_df['bowler'] == found_player)
            ]
            
            if player_deliveries.empty:
                return f"No IPL data found for {found_player}"
            
            # Get the first match_id (earliest match)
            first_match_id = player_deliveries['match_id'].min()
            first_match = self.matches_df[self.matches_df['id'] == first_match_id].iloc[0]
            
            # Get match details
            match_date = first_match.get('date', 'Unknown')
            team1 = first_match.get('team1', 'Unknown')
            team2 = first_match.get('team2', 'Unknown')
            venue = first_match.get('venue', 'Unknown')
            win_type = first_match.get('win_type', 'Unknown')
            winner = first_match.get('match_winner', 'Unknown')
            
            # Get player's performance in this match only
            match_deliveries = player_deliveries[player_deliveries['match_id'] == first_match_id]
            player_as_batter = match_deliveries[match_deliveries['batter'] == found_player]
            player_as_bowler = match_deliveries[match_deliveries['bowler'] == found_player]
            
            batter_runs = player_as_batter['batsman_runs'].sum() if not player_as_batter.empty else 0
            bowler_info = ""
            if not player_as_bowler.empty:
                bowler_runs = player_as_bowler['total_runs'].sum()
                bowler_deliveries = len(player_as_bowler)
                bowler_wickets = len(player_as_bowler[player_as_bowler['is_wicket'] == 1])
                bowler_info = f"\n🎳 **Bowling**: {bowler_deliveries} balls, {bowler_runs} runs, {bowler_wickets} wicket{'s' if bowler_wickets != 1 else ''}"
            
            # Check if player won Man of the Match in this debut
            mom_info = ""
            if first_match.get('player_of_match') == found_player:
                mom_info = "\n🏆 **Man of the Match**: YES!"
            
            return f"""🎬 **{found_player}'s IPL Debut**

📅 **Match Details**
- **Date**: {match_date}
- **Venue**: {venue}
- **Match**: {team1} vs {team2}

🏏 **Performance**
- **Batting**: {batter_runs} runs
{bowler_info}{mom_info}

🏆 **Result**: {winner} won ({win_type})"""

        except Exception as e:
            return f"Error retrieving debut match details: {str(e)}"
    
    def _get_last_match_response(self, player: str) -> str:
        """Get details of player's last IPL match"""
        try:
            found_player = self.stats_engine.find_player(player)
            if not found_player:
                return f"❌ Could not find player: {player}"
            
            # Get all deliveries for this player (either as batter or bowler)
            player_deliveries = self.deliveries_df[
                (self.deliveries_df['batter'] == found_player) | 
                (self.deliveries_df['bowler'] == found_player)
            ]
            
            if player_deliveries.empty:
                return f"No IPL data found for {found_player}"
            
            # Get the last match_id (most recent match)
            last_match_id = player_deliveries['match_id'].max()
            last_match = self.matches_df[self.matches_df['id'] == last_match_id].iloc[0]
            
            # Get match details
            match_date = last_match.get('date', 'Unknown')
            team1 = last_match.get('team1', 'Unknown')
            team2 = last_match.get('team2', 'Unknown')
            venue = last_match.get('venue', 'Unknown')
            win_type = last_match.get('win_type', 'Unknown')
            winner = last_match.get('match_winner', 'Unknown')
            
            # Get player's performance in this match only
            match_deliveries = player_deliveries[player_deliveries['match_id'] == last_match_id]
            player_as_batter = match_deliveries[match_deliveries['batter'] == found_player]
            player_as_bowler = match_deliveries[match_deliveries['bowler'] == found_player]
            
            batter_runs = player_as_batter['batsman_runs'].sum() if not player_as_batter.empty else 0
            bowler_info = ""
            if not player_as_bowler.empty:
                bowler_runs = player_as_bowler['total_runs'].sum()
                bowler_deliveries = len(player_as_bowler)
                bowler_wickets = len(player_as_bowler[player_as_bowler['is_wicket'] == 1])
                bowler_info = f"\n🎳 **Bowling**: {bowler_deliveries} balls, {bowler_runs} runs, {bowler_wickets} wicket{'s' if bowler_wickets != 1 else ''}"
            
            # Check if player won Man of the Match in this last match
            mom_info = ""
            if last_match.get('player_of_match') == found_player:
                mom_info = "\n🏆 **Man of the Match**: YES!"
            
            return f"""⏹️ **{found_player}'s Last IPL Match**

📅 **Match Details**
- **Date**: {match_date}
- **Venue**: {venue}
- **Match**: {team1} vs {team2}

🏏 **Performance**
- **Batting**: {batter_runs} runs
{bowler_info}{mom_info}

🏆 **Result**: {winner} won ({win_type})"""

        except Exception as e:
            return f"Error retrieving last match details: {str(e)}"
    
    def _get_weakness_analysis_response(self, player: str) -> str:
        """Analyze player's weaknesses - performance in various conditions"""
        try:
            found_player = self.stats_engine.find_player(player)
            if not found_player:
                return f"❌ Could not find player: {player}"
            
            # Get all deliveries for this player as batter
            batter_deliveries = self.deliveries_df[self.deliveries_df['batter'] == found_player]
            
            if batter_deliveries.empty:
                return f"No batting data found for {found_player}"
            
            weaknesses = []
            
            # 1. Performance vs different bowlers (identify who dismissed them most)
            wicket_deliveries = batter_deliveries[batter_deliveries['is_wicket'] == 1]
            if not wicket_deliveries.empty:
                worst_bowlers = wicket_deliveries['bowler'].value_counts().head(3)
                if not worst_bowlers.empty:
                    worst_bowler = worst_bowlers.index[0]
                    dismissals = worst_bowlers.iloc[0]
                    weaknesses.append(f"🎯 Vulnerable to **{worst_bowler}**: Dismissed {dismissals} times")
            
            # 2. Performance by inning (1st or 2nd)
            if 'inning' in batter_deliveries.columns:
                for inning_num in sorted(batter_deliveries['inning'].unique()):
                    inning_data = batter_deliveries[batter_deliveries['inning'] == inning_num]
                    inning_runs = inning_data['batsman_runs'].sum()
                    inning_balls = len(inning_data)
                    inning_avg = (inning_runs / inning_balls * 100) if inning_balls > 0 else 0
                    
                    # If struggling in a particular inning
                    if inning_avg < 30:  # Less than 30% of balls scored
                        inning_label = "Chasing" if inning_num == 2 else "Defending/Chasing"
                        weaknesses.append(f"🏏 Lower scoring rate in **Inning {inning_num}** (2nd inning): SR {inning_avg:.1f}%")
            
            # 3. Performance by over range (powerplay vs middle vs death)
            over_data = batter_deliveries.copy()
            over_data['over'] = over_data['overs'].astype(int)
            
            powerplay = over_data[over_data['over'] < 6]
            middle = over_data[(over_data['over'] >= 6) & (over_data['over'] < 16)]
            death = over_data[over_data['over'] >= 16]
            
            if not powerplay.empty:
                pp_sr = (powerplay['batsman_runs'].sum() / len(powerplay) * 100) if len(powerplay) > 0 else 0
                if pp_sr < 30:
                    weaknesses.append(f"🌅 Slow start in **PowerPlay**: SR {pp_sr:.1f}%")
            
            # 4. Dismissal modes analysis
            dismissal_modes = batter_deliveries[batter_deliveries['is_wicket'] == 1]['dismissal_kind'].value_counts()
            if not dismissal_modes.empty:
                top_dismissal = dismissal_modes.index[0]
                top_count = dismissal_modes.iloc[0]
                weaknesses.append(f"❌ Often dismissed via **{top_dismissal.title()}** ({top_count} times)")
            
            if not weaknesses:
                return f"✅ {found_player} shows consistent performance across all formats and conditions!"
            
            return f"""⚠️ **{found_player}'s Potential Weaknesses**

{chr(10).join(weaknesses)}

💡 **Note**: These are analytical observations based on statistical trends in available data."""

        except Exception as e:
            return f"Error analyzing weaknesses: {str(e)}"
    
    def _get_strength_analysis_response(self, player: str) -> str:
        """Analyze player's strengths - performance in various conditions"""
        try:
            found_player = self.stats_engine.find_player(player)
            if not found_player:
                return f"❌ Could not find player: {player}"
            
            # Get all deliveries for this player as batter
            batter_deliveries = self.deliveries_df[self.deliveries_df['batter'] == found_player]
            
            if batter_deliveries.empty:
                return f"No batting data found for {found_player}"
            
            strengths = []
            
            # 1. Total statistics
            total_runs = batter_deliveries['batsman_runs'].sum()
            total_balls = len(batter_deliveries)
            strike_rate = (total_runs / total_balls * 100) if total_balls > 0 else 0
            
            strengths.append(f"📈 **Strike Rate**: {strike_rate:.1f}%")
            strengths.append(f"💰 **Total Runs**: {total_runs} runs from {total_balls} balls")
            
            # 2. Performance vs top bowlers (bowlers faced most)
            top_bowlers = batter_deliveries['bowler'].value_counts().head(3)
            if not top_bowlers.empty:
                best_bowler_sr = {}
                for bowler in top_bowlers.index:
                    bowler_data = batter_deliveries[batter_deliveries['bowler'] == bowler]
                    bowler_runs = bowler_data['batsman_runs'].sum()
                    bowler_balls = len(bowler_data)
                    bowler_sr = (bowler_runs / bowler_balls * 100) if bowler_balls > 0 else 0
                    best_bowler_sr[bowler] = bowler_sr
                
                best_vs = max(best_bowler_sr.items(), key=lambda x: x[1])
                strengths.append(f"🎯 Excellent vs **{best_vs[0]}**: SR {best_vs[1]:.1f}%")
            
            # 3. Performance by inning (1st vs 2nd)
            if 'inning' in batter_deliveries.columns:
                best_inning_sr = {}
                for inning_num in sorted(batter_deliveries['inning'].unique()):
                    inning_data = batter_deliveries[batter_deliveries['inning'] == inning_num]
                    inning_runs = inning_data['batsman_runs'].sum()
                    inning_balls = len(inning_data)
                    inning_sr = (inning_runs / inning_balls * 100) if inning_balls > 0 else 0
                    best_inning_sr[inning_num] = inning_sr
                
                best_inning = max(best_inning_sr.items(), key=lambda x: x[1])
                inning_label = "Chasing" if best_inning[0] == 2 else "Setting Target"
                strengths.append(f"🏏 Strong in **Inning {best_inning[0]}** ({inning_label}): SR {best_inning[1]:.1f}%")
            
            # 4. Performance by over range (powerplay vs middle vs death)
            over_data = batter_deliveries.copy()
            over_data['over'] = over_data['overs'].astype(int)
            
            powerplay = over_data[over_data['over'] < 6]
            middle = over_data[(over_data['over'] >= 6) & (over_data['over'] < 16)]
            death = over_data[over_data['over'] >= 16]
            
            phase_sr = {}
            if not powerplay.empty:
                pp_sr = (powerplay['batsman_runs'].sum() / len(powerplay) * 100) if len(powerplay) > 0 else 0
                phase_sr['Powerplay'] = pp_sr
            if not middle.empty:
                mid_sr = (middle['batsman_runs'].sum() / len(middle) * 100) if len(middle) > 0 else 0
                phase_sr['Middle'] = mid_sr
            if not death.empty:
                death_sr = (death['batsman_runs'].sum() / len(death) * 100) if len(death) > 0 else 0
                phase_sr['Death'] = death_sr
            
            if phase_sr:
                best_phase = max(phase_sr.items(), key=lambda x: x[1])
                strengths.append(f"🕐 **{best_phase[0]} Overs**: SR {best_phase[1]:.1f}%")
            
            # 5. Wicket loss rate (how many not outs)
            total_wickets = len(batter_deliveries[batter_deliveries['is_wicket'] == 1])
            total_innings = len(batter_deliveries.groupby('match_id'))  # Approximate
            if total_innings > 0:
                not_out_pct = ((total_innings - total_wickets) / total_innings * 100)
                strengths.append(f"⭐ **Not Out Rate**: {not_out_pct:.1f}% (Played out {total_innings - total_wickets} times)")
            
            # 6. Consistency (standard deviation of runs per match - lower is bad, higher is good)
            match_scores = batter_deliveries.groupby('match_id')['batsman_runs'].sum()
            if len(match_scores) > 1:
                avg_score = match_scores.mean()
                max_score = match_scores.max()
                if max_score > avg_score * 1.5:
                    strengths.append(f"💪 **Match-Winning Ability**: Max score {max_score} runs")
            
            if not strengths:
                return f"⚠️ Insufficient data to analyze {found_player}'s strengths"
            
            return f"""⭐ **{found_player}'s Key Strengths**

{chr(10).join(strengths)}

🎯 **Overall Assessment**: Skilled player with strong technical batting abilities."""

        except Exception as e:
            return f"Error analyzing strengths: {str(e)}"
    
    def _get_overall_records(self, record_type: Optional[str] = None, seasons: Optional[List[int]] = None) -> str:
        """Get overall league records (not player-specific)"""
        try:
            if not record_type:
                record_type = "highest_score"
            
            # For overall records, use get_league_rankings where available
            # For unsupported metrics, provide a simple fallback
            
            if record_type == 'most_runs':
                rankings = self.stats_engine.get_league_rankings(metric='runs', seasons=seasons, limit=10)
                record_display = "Most Runs"
            elif record_type == 'most_wickets':
                rankings = self.stats_engine.get_league_rankings(metric='wickets', seasons=seasons, limit=10)
                record_display = "Most Wickets"
            elif record_type == 'highest_team_score':
                # Highest team total - group deliveries by match and batting team to calculate runs
                team_runs = self.stats_engine.deliveries_df.groupby(['match_id', 'batting_team'])['total_runs'].sum().reset_index()
                team_runs.columns = ['match_id', 'team', 'runs']
                
                # Get top 10 team performances
                top_team_scores = team_runs.nlargest(10, 'runs')
                
                rankings = []
                for _, row in top_team_scores.iterrows():
                    rankings.append({
                        'player': row['team'],
                        'value': int(row['runs']),
                        'metric': 'Highest Team Score'
                    })
                record_display = "Highest Team Total"
            elif record_type == 'highest_score':
                # For highest individual score, we need to get it from deliveries
                # Group by match/batter and get the max runs scored in an innings
                innings_scores = self.stats_engine.deliveries_df.groupby(['match_id', 'batter'])['batsman_runs'].sum().reset_index()
                top_scores = innings_scores.nlargest(10, 'batsman_runs')
                
                rankings = []
                for _, row in top_scores.iterrows():
                    rankings.append({
                        'player': row['batter'],
                        'value': int(row['batsman_runs']),
                        'metric': 'Highest Score'
                    })
                record_display = "Highest Individual Score"
            elif record_type == 'best_figures':
                # Best bowling figures - group by match/bowler, count bowler-credited wickets
                df = self.stats_engine.deliveries_df.copy()
                if seasons:
                    match_ids = self.stats_engine.matches_df[self.stats_engine.matches_df['season'].isin(seasons)]['id']
                    df = df[df['match_id'].isin(match_ids)]
                non_bowler_dismissals = ['run out', 'retired hurt', 'retired out', 'obstructing the field']
                df['bowler_wicket'] = ((df['is_wicket'] == 1) & (~df['dismissal_kind'].isin(non_bowler_dismissals))).astype(int)
                figures = df.groupby(['match_id', 'bowler']).agg(
                    wickets=('bowler_wicket', 'sum'),
                    runs=('total_runs', 'sum')
                ).reset_index()
                top_figures = figures.sort_values(['wickets', 'runs'], ascending=[False, True]).head(10)
                rankings = []
                for _, row in top_figures.iterrows():
                    rankings.append({
                        'player': row['bowler'],
                        'value': f"{int(row['wickets'])}/{int(row['runs'])}",
                        'metric': 'Figures'
                    })
                record_display = "Best Bowling Figures"
            elif record_type == 'fastest_fifty':
                # Calculate fastest fifties from ball-by-ball data
                # Exclude wides (don't count as balls faced) and calculate balls to REACH 50
                df = self.stats_engine.deliveries_df.copy()
                if seasons:
                    season_strings = [str(s) for s in seasons]
                    match_ids = self.stats_engine.matches_df[self.stats_engine.matches_df['season'].isin(season_strings)]['id']
                    df = df[df['match_id'].isin(match_ids)]
                # Exclude wides from ball count
                df_no_wides = df[~df['extras_type'].str.contains('wides', na=False)]
                fifty_results = []
                for (mid, batter), grp in df_no_wides.groupby(['match_id', 'batter']):
                    grp = grp.sort_values(['inning', 'overs', 'ball_in_over'])
                    cum_runs = grp['batsman_runs'].cumsum()
                    total = cum_runs.iloc[-1] if len(cum_runs) > 0 else 0
                    if total >= 50:
                        balls_to_50 = int((cum_runs >= 50).idxmax())
                        balls_to_50 = grp.index.get_loc(balls_to_50) + 1
                        fifty_results.append({'batter': batter, 'balls': balls_to_50, 'runs': int(total), 'total_balls': len(grp)})
                fifty_results.sort(key=lambda x: x['balls'])
                rankings = [{'player': r['batter'], 'value': f"{r['runs']} off {r['total_balls']} balls (reached 50 in {r['balls']})", 'metric': 'Fastest Fifty'} for r in fifty_results[:10]]
                record_display = "Fastest Fifties"
            elif record_type == 'fastest_century':
                # Calculate fastest centuries from ball-by-ball data
                # Exclude wides (don't count as balls faced) and calculate balls to REACH 100
                df = self.stats_engine.deliveries_df.copy()
                if seasons:
                    season_strings = [str(s) for s in seasons]
                    match_ids = self.stats_engine.matches_df[self.stats_engine.matches_df['season'].isin(season_strings)]['id']
                    df = df[df['match_id'].isin(match_ids)]
                # Exclude wides from ball count
                df_no_wides = df[~df['extras_type'].str.contains('wides', na=False)]
                century_results = []
                for (mid, batter), grp in df_no_wides.groupby(['match_id', 'batter']):
                    grp = grp.sort_values(['inning', 'overs', 'ball_in_over'])
                    cum_runs = grp['batsman_runs'].cumsum()
                    total = cum_runs.iloc[-1] if len(cum_runs) > 0 else 0
                    if total >= 100:
                        balls_to_100 = int((cum_runs >= 100).idxmax())
                        balls_to_100 = grp.index.get_loc(balls_to_100) + 1
                        century_results.append({'batter': batter, 'balls': balls_to_100, 'runs': int(total), 'total_balls': len(grp)})
                century_results.sort(key=lambda x: x['balls'])
                rankings = [{'player': r['batter'], 'value': f"{r['runs']} off {r['total_balls']} balls (reached 100 in {r['balls']})", 'metric': 'Fastest Century'} for r in century_results[:10]]
                record_display = "Fastest Centuries"
            elif record_type == 'most_sixes':
                # Group by batter and count sixes
                sixes_df = self.stats_engine.deliveries_df[self.stats_engine.deliveries_df['batsman_runs'] == 6]
                top_sixes = sixes_df.groupby('batter').size().nlargest(10)
                rankings = [{'player': player, 'value': count, 'metric': 'Sixes'} for player, count in top_sixes.items()]
                record_display = "Most Sixes"
            elif record_type == 'most_fours':
                # Group by batter and count fours
                fours_df = self.stats_engine.deliveries_df[self.stats_engine.deliveries_df['batsman_runs'] == 4]
                top_fours = fours_df.groupby('batter').size().nlargest(10)
                rankings = [{'player': player, 'value': count, 'metric': 'Fours'} for player, count in top_fours.items()]
                record_display = "Most Fours"
            elif record_type == 'most_dot_balls':
                # Dot balls bowled (bowler's perspective) - deliveries where total_runs == 0
                dot_df = self.stats_engine.deliveries_df[self.stats_engine.deliveries_df['total_runs'] == 0]
                if seasons:
                    match_ids = self.stats_engine.matches_df[self.stats_engine.matches_df['season'].isin(seasons)]['id']
                    dot_df = dot_df[dot_df['match_id'].isin(match_ids)]
                top_dots = dot_df.groupby('bowler').size().nlargest(10)
                rankings = [{'player': p, 'value': int(v), 'metric': 'Dot Balls'} for p, v in top_dots.items()]
                record_display = "Most Dot Balls Bowled"
            elif record_type == 'most_hat_tricks':
                # Hat tricks: 3 consecutive wickets by same bowler in same match
                df = self.stats_engine.deliveries_df.copy()
                if seasons:
                    match_ids = self.stats_engine.matches_df[self.stats_engine.matches_df['season'].isin(seasons)]['id']
                    df = df[df['match_id'].isin(match_ids)]
                wickets = df[df['is_wicket'] == 1].copy()
                if 'dismissal_kind' in wickets.columns:
                    wickets = wickets[~wickets['dismissal_kind'].isin(['run out', 'retired hurt', 'retired out', 'obstructing the field'])]
                hat_tricks = {}
                for (match_id, bowler), group in wickets.groupby(['match_id', 'bowler']):
                    if len(group) >= 3:
                        group_sorted = group.sort_values(['inning', 'overs', 'ball_in_over'] if 'ball_in_over' in group.columns else ['inning', 'overs', 'ball'])
                        indices = group_sorted.index.tolist()
                        for i in range(len(indices) - 2):
                            idx1, idx2, idx3 = indices[i], indices[i+1], indices[i+2]
                            pos1 = df.index.get_loc(idx1)
                            pos2 = df.index.get_loc(idx2)
                            pos3 = df.index.get_loc(idx3)
                            if pos2 - pos1 <= 6 and pos3 - pos2 <= 6:
                                hat_tricks[bowler] = hat_tricks.get(bowler, 0) + 1
                                break
                if hat_tricks:
                    sorted_ht = sorted(hat_tricks.items(), key=lambda x: x[1], reverse=True)[:10]
                    rankings = [{'player': p, 'value': v, 'metric': 'Hat Tricks'} for p, v in sorted_ht]
                else:
                    rankings = []
                record_display = "Hat Tricks"
            elif record_type == 'most_catches':
                df = self.stats_engine.deliveries_df.copy()
                if seasons:
                    match_ids = self.stats_engine.matches_df[self.stats_engine.matches_df['season'].isin(seasons)]['id']
                    df = df[df['match_id'].isin(match_ids)]
                if 'dismissal_kind' in df.columns:
                    catches = df[df['dismissal_kind'] == 'caught']
                    if 'fielder' in catches.columns:
                        top_catches = catches.groupby('fielder').size().nlargest(10)
                        rankings = [{'player': p, 'value': int(v), 'metric': 'Catches'} for p, v in top_catches.items()]
                    else:
                        rankings = []
                else:
                    rankings = []
                record_display = "Most Catches"
            elif record_type == 'most_ducks':
                df = self.stats_engine.deliveries_df.copy()
                if seasons:
                    match_ids = self.stats_engine.matches_df[self.stats_engine.matches_df['season'].isin(seasons)]['id']
                    df = df[df['match_id'].isin(match_ids)]
                innings_scores = df.groupby(['match_id', 'batter']).agg(
                    runs=('batsman_runs', 'sum'),
                    dismissed=('is_wicket', 'max')
                ).reset_index()
                ducks = innings_scores[(innings_scores['runs'] == 0) & (innings_scores['dismissed'] == 1)]
                top_ducks = ducks.groupby('batter').size().nlargest(10)
                rankings = [{'player': p, 'value': int(v), 'metric': 'Ducks'} for p, v in top_ducks.items()]
                record_display = "Most Ducks"
            elif record_type == 'most_fifties':
                df = self.stats_engine.deliveries_df.copy()
                if seasons:
                    match_ids = self.stats_engine.matches_df[self.stats_engine.matches_df['season'].isin(seasons)]['id']
                    df = df[df['match_id'].isin(match_ids)]
                innings_scores = df.groupby(['match_id', 'batter'])['batsman_runs'].sum().reset_index()
                fifties = innings_scores[(innings_scores['batsman_runs'] >= 50) & (innings_scores['batsman_runs'] < 100)]
                top_fifties = fifties.groupby('batter').size().nlargest(10)
                rankings = [{'player': p, 'value': int(v), 'metric': 'Fifties'} for p, v in top_fifties.items()]
                record_display = "Most Fifties"
            elif record_type == 'most_centuries':
                df = self.stats_engine.deliveries_df.copy()
                if seasons:
                    match_ids = self.stats_engine.matches_df[self.stats_engine.matches_df['season'].isin(seasons)]['id']
                    df = df[df['match_id'].isin(match_ids)]
                innings_scores = df.groupby(['match_id', 'batter'])['batsman_runs'].sum().reset_index()
                centuries = innings_scores[innings_scores['batsman_runs'] >= 100]
                top_centuries = centuries.groupby('batter').size().nlargest(10)
                rankings = [{'player': p, 'value': int(v), 'metric': 'Centuries'} for p, v in top_centuries.items()]
                record_display = "Most Centuries"
            elif record_type == 'most_maidens':
                df = self.stats_engine.deliveries_df.copy()
                if seasons:
                    match_ids = self.stats_engine.matches_df[self.stats_engine.matches_df['season'].isin(seasons)]['id']
                    df = df[df['match_id'].isin(match_ids)]
                over_runs = df.groupby(['match_id', 'bowler', 'overs'])['total_runs'].sum().reset_index()
                maidens = over_runs[over_runs['total_runs'] == 0]
                top_maidens = maidens.groupby('bowler').size().nlargest(10)
                rankings = [{'player': p, 'value': int(v), 'metric': 'Maidens'} for p, v in top_maidens.items()]
                record_display = "Most Maiden Overs"
            else:
                # Default to runs
                rankings = self.stats_engine.get_league_rankings(metric='runs', seasons=seasons, limit=10)
                record_display = "Most Runs"
            
            if not rankings:
                return f"No data available for {record_type.replace('_', ' ')}."
            
            # Format response
            response = f"🏆 **IPL Records - {record_display}**\n\n"
            response += "| Player | Value |\n|--------|-------|\n"
            
            for i, ranking in enumerate(rankings[:10], 1):
                value = ranking['value']
                if isinstance(value, float) and value % 1 != 0:  # Only show decimals if needed
                    response += f"| {ranking['player']} | {value:.2f} |\n"
                else:
                    response += f"| {ranking['player']} | {value} |\n"
            
            response += f"\n📊 *{record_display} Leaderboard"
            if seasons:
                response += f" | Seasons: {', '.join(map(str, seasons))}"
            response += "*"
            
            return response
        
        except Exception as e:
            return f"Error retrieving overall records: {str(e)}"
    
    def _get_rankings_response(self, metric: Optional[str] = None, seasons: Optional[List[int]] = None,
                               match_phase: Optional[str] = None, ground: Optional[str] = None,
                               limit: int = 10) -> str:
        """Get rankings of players by various metrics"""
        try:
            if not metric:
                metric = 'runs'  # Default to runs
            
            # Normalize metric name
            metric = metric.lower().replace('-', '_')
            
            # Get league rankings
            rankings = self.stats_engine.get_league_rankings(
                metric=metric, 
                seasons=seasons, 
                match_phase=match_phase, 
                limit=limit
            )
            
            if not rankings:
                return f"No ranking data available for metric: {metric}"
            
            metric_display = rankings[0]['metric'] if rankings else metric.replace('_', ' ').title()
            response = f"🏅 **IPL Rankings - Top {limit} by {metric_display}**\n\n"
            response += "| Player | Value |\n|--------|-------|\n"
            
            for i, ranking in enumerate(rankings, 1):
                value = ranking['value']
                if isinstance(value, float):
                    response += f"| {ranking['player']} | {value:.2f} |\n"
                else:
                    response += f"| {ranking['player']} | {value} |\n"
            
            response += f"\n📊 *Ranking metric: {metric_display}"
            if seasons:
                response += f" | Seasons: {', '.join(map(str, seasons))}"
            if match_phase:
                response += f" | Phase: {match_phase.replace('_', ' ').title()}"
            response += "*"
            
            return response
        
        except Exception as e:
            return f"Error retrieving rankings: {str(e)}"
    
    def _get_ground_insights_response(self, player: str, ground: str) -> str:
        """Get performance insights for a player at a specific ground"""
        try:
            found_player = self.stats_engine.find_player(player)
            if not found_player:
                return f"Player '{player}' not found."
            
            # Get ground performance
            perf = self.stats_engine.get_ground_performance(found_player, ground)
            
            if 'error' in perf:
                return f"No data available for {found_player} at {ground}."
            
            response = f"📍 **{found_player} at {ground}**\n\n"
            
            # Batting stats at venue
            bat = perf.get('batting', {})
            if bat.get('matches', 0) > 0:
                bat_data = {
                    'Matches': bat.get('matches', 0),
                    'Runs': bat.get('runs', 0),
                    'Avg': f"{bat.get('average', 0):.1f}",
                    'SR': f"{bat.get('strike_rate', 0):.1f}",
                    'HS': bat.get('highest_score', 0),
                }
                response += self._format_compact_table("🏏 Batting at this Venue", bat_data)
                
                # Add centuries and fifties if applicable
                centuries = bat.get('centuries', 0)
                fifties = bat.get('fifties', 0)
                if centuries > 0 or fifties > 0:
                    response += f"• **Centuries**: {centuries} | **Half-Centuries**: {fifties}\n\n"
            
            # Bowling stats at venue
            bowl = perf.get('bowling', {})
            if bowl.get('matches', 0) > 0:
                bowl_data = {
                    'Matches': bowl.get('matches', 0),
                    'Wickets': bowl.get('wickets', 0),
                    'Runs': bowl.get('runs_conceded', 0),
                    'Econ': f"{bowl.get('economy', 0):.2f}",
                    'Avg': f"{bowl.get('average', 0):.2f}",
                    'Best': bowl.get('best_figures', 'N/A'),
                }
                response += self._format_compact_table("🎳 Bowling at this Venue", bowl_data)
            
            if bat.get('matches', 0) == 0 and bowl.get('matches', 0) == 0:
                return f"{found_player} has not played at {ground}."
            
            return response
        
        except Exception as e:
            return f"Error analyzing ground insights: {str(e)}"
    
    def _get_form_guide_response(self, player: Optional[str] = None, time_period: Optional[str] = None) -> str:
        """Get current form analysis for a player - last 5 matches breakdown"""
        try:
            if not player:
                return "Please specify a player for form analysis."
            
            found_player = self.stats_engine.find_player(player)
            if not found_player:
                return f"Player '{player}' not found."
            
            # Get last 5 matches data
            matches_data = self.stats_engine.get_last_n_matches(found_player, 5)
            
            if not matches_data:
                return f"No recent match data available for {found_player}."
            
            # Check if player is batter or bowler
            has_batting = any(m['batting']['balls'] > 0 for m in matches_data)
            has_bowling = any(m['bowling']['balls'] > 0 for m in matches_data)
            
            # Calculate form status
            form_status = "⚪ NO RECENT DATA"
            if has_batting:
                bat_runs = sum(m['batting']['runs'] for m in matches_data if m['batting']['balls'] > 0)
                bat_matches = len([m for m in matches_data if m['batting']['balls'] > 0])
                bat_avg = bat_runs / bat_matches if bat_matches > 0 else 0
                
                if bat_avg > 35:
                    form_status = "✅ **EXCELLENT FORM** 🔥"
                elif bat_avg > 28:
                    form_status = "✅ **GOOD FORM** ✅"
                elif bat_avg > 20:
                    form_status = "⚪ **AVERAGE FORM** ⚪"
                elif bat_avg > 10:
                    form_status = "⚠️ **POOR FORM** ⚠️"
                else:
                    form_status = "📉 **OUT OF FORM** ❌"
            elif has_bowling:
                bowl_wickets = sum(m['bowling']['wickets'] for m in matches_data if m['bowling']['balls'] > 0)
                bowl_matches = len([m for m in matches_data if m['bowling']['balls'] > 0])
                
                if bowl_wickets >= 5:
                    form_status = "✅ **EXCELLENT FORM** 🔥"
                elif bowl_wickets >= 3:
                    form_status = "✅ **GOOD FORM** ✅"
                elif bowl_wickets > 0:
                    form_status = "⚪ **AVERAGE FORM** ⚪"
                else:
                    form_status = "⚠️ **POOR FORM** ⚠️"
            
            response = f"📊 **{found_player} - Form Guide (Last 5 Matches)**\n\n"
            response += f"{form_status}\n\n"
            
            # Batting breakdown
            if has_batting:
                response += "🏏 **Batting in Last 5 Innings**\n\n"
                response += "| Inning | Opposition | Runs | Balls | SR | Result |\n"
                response += "|--------|------------|------|-------|----|---------|\n"
                
                for i, match in enumerate(matches_data, 1):
                    bat = match['batting']
                    if bat['balls'] > 0:
                        sr = (bat['runs'] / bat['balls'] * 100) if bat['balls'] > 0 else 0
                        result = f"{'💯' if bat['runs'] > 50 else '🔥' if bat['runs'] > 30 else '⚪' if bat['runs'] > 10 else '❌'} {'Out' if bat['dismissed'] else 'Not Out'}"
                        response += f"| {i} | {match['opposition'][:12]} | {bat['runs']} | {bat['balls']} | {sr:.1f} | {result} |\n"
                
                response += "\n"
            
            # Bowling breakdown
            if has_bowling:
                response += "🎳 **Bowling in Last 5 Matches**\n\n"
                response += "| Match | Opposition | Wickets | Runs | Economy | Status |\n"
                response += "|-------|------------|---------|------|---------|--------|\n"
                
                for i, match in enumerate(matches_data, 1):
                    bowl = match['bowling']
                    if bowl['balls'] > 0:
                        overs = bowl['balls'] / 6
                        economy = (bowl['runs'] / overs) if overs > 0 else 0
                        status = f"{'🔥' if bowl['wickets'] > 1 else '✅' if bowl['wickets'] == 1 else '⚪'}"
                        response += f"| {i} | {match['opposition'][:12]} | {bowl['wickets']} | {bowl['runs']} | {economy:.2f} | {status} |\n"
                
                response += "\n"
            
            return response
        
        except Exception as e:
            return f"Error analyzing form: {str(e)}"
    
    def _get_comparative_analysis_response(self, player1: Optional[str] = None, player2: Optional[str] = None,
                                          player_list: Optional[List[str]] = None,
                                          comparison_type: Optional[str] = None,
                                          match_phase: Optional[str] = None) -> str:
        """Compare multiple players or player vs league average"""
        try:
            if not player1 and not player_list:
                return "Please specify players to compare (e.g., 'kohli vs sharma' or 'top batters')."
            
            response = f"⚖️ **Comparative Analysis**\n\n"
            
            if player1 and player2:
                p1 = self.stats_engine.find_player(player1)
                p2 = self.stats_engine.find_player(player2)
                
                if not p1 or not p2:
                    return "One or both players not found."
                
                # Get full stats for both players
                stats1 = self.stats_engine.get_player_stats(p1)
                stats2 = self.stats_engine.get_player_stats(p2)
                
                response += f"**{p1} vs {p2}**\n\n"
                response += "| Metric | " + p1 + " | " + p2 + " | Advantage |\n"
                response += "|--------|--------|--------|----------|\n"
                
                # Batting comparison
                bat1 = stats1.get('batting', {})
                bat2 = stats2.get('batting', {})
                
                if bat1.get('runs', 0) > 0 or bat2.get('runs', 0) > 0:
                    response += f"| Runs | {bat1.get('runs', 0)} | {bat2.get('runs', 0)} | "
                    response += (p1 if bat1.get('runs', 0) > bat2.get('runs', 0) else (p2 if bat2.get('runs', 0) > bat1.get('runs', 0) else "Equal")) + " |\n"
                    
                    avg1 = bat1.get('average', 0)
                    avg2 = bat2.get('average', 0)
                    response += f"| Batting Average | {avg1:.2f} | {avg2:.2f} | "
                    response += (p1 if avg1 > avg2 else (p2 if avg2 > avg1 else "Equal")) + " |\n"
                    
                    sr1 = bat1.get('strike_rate', 0)
                    sr2 = bat2.get('strike_rate', 0)
                    response += f"| Strike Rate | {sr1:.2f} | {sr2:.2f} | "
                    response += (p1 if sr1 > sr2 else (p2 if sr2 > sr1 else "Equal")) + " |\n"
                
                # Bowling comparison
                bowl1 = stats1.get('bowling', {})
                bowl2 = stats2.get('bowling', {})
                
                if bowl1.get('wickets', 0) > 0 or bowl2.get('wickets', 0) > 0:
                    response += f"| Wickets | {bowl1.get('wickets', 0)} | {bowl2.get('wickets', 0)} | "
                    response += (p1 if bowl1.get('wickets', 0) > bowl2.get('wickets', 0) else (p2 if bowl2.get('wickets', 0) > bowl1.get('wickets', 0) else "Equal")) + " |\n"
                    
                    econ1 = bowl1.get('economy', 0)
                    econ2 = bowl2.get('economy', 0)
                    response += f"| Economy | {econ1:.2f} | {econ2:.2f} | "
                    response += (p2 if econ1 > econ2 else (p1 if econ2 > econ1 else "Equal")) + " |\n"  # Lower economy is better
                
                response += "\n**Summary**: Direct comparison of career statistics between players.\n"
            
            elif player_list and len(player_list) > 0:
                # Compare multiple players
                players = [self.stats_engine.find_player(p) for p in player_list if self.stats_engine.find_player(p)]
                
                if not players:
                    return "No players found for comparison."
                
                response += f"**Comparing {len(players)} Players**\n\n"
                response += "| Player | Runs | Wickets | Strike Rate | Economy |\n"
                response += "|--------|------|---------|-------------|----------|\n"
                
                for player in players:
                    stats = self.stats_engine.get_player_stats(player)
                    bat = stats.get('batting', {})
                    bowl = stats.get('bowling', {})
                    
                    runs = bat.get('runs', 0)
                    wickets = bowl.get('wickets', 0)
                    sr = bat.get('strike_rate', 0)
                    econ = bowl.get('economy', 0)
                    
                    response += f"| {player} | {runs} | {wickets} | {sr:.2f} | {econ:.2f} |\n"
            
            return response
        
        except Exception as e:
            return f"Error in comparative analysis: {str(e)}"
    
    def _get_predictions_response(self, opposition_team: Optional[str] = None,
                                 match_phase: Optional[str] = None) -> str:
        """Provide data-driven recommendations and predictions"""
        try:
            response = f"🎯 **Data-Driven Predictions & Recommendations**\n\n"
            
            # Get top performers who play in this phase
            if match_phase:
                phase_display = match_phase.replace('_', ' ').title()
            else:
                phase_display = "All Phases"
            
            # Get top run scorers
            top_batters = self.stats_engine.get_league_rankings(metric='runs', limit=5)
            if top_batters:
                response += f"📈 **Top Scorers (for {phase_display})**\n\n"
                for i, batter in enumerate(top_batters, 1):
                    response += f"{i}. **{batter['player']}** - {batter['value']} runs\n"
                response += "\n"
            
            # Get top bowlers
            top_bowlers = self.stats_engine.get_league_rankings(metric='wickets', limit=5)
            if top_bowlers:
                response += f"🎳 **Top Bowlers (for {phase_display})**\n\n"
                for i, bowler in enumerate(top_bowlers, 1):
                    response += f"{i}. **{bowler['player']}** - {bowler['value']} wickets\n"
                response += "\n"
            
            # Strategic recommendations
            response += "**Strategic Recommendations**\n\n"
            response += "| Aspect | Recommendation | Rationale |\n|--------|-----------------|----------|\n"
            
            if match_phase == 'powerplay' or match_phase == 'opening':
                response += "| Batting | Consolidate & Build | Field restrictions - settle in for good start |\n"
                response += "| Bowling | New ball attack | Early wickets critical with short boundaries |\n"
                response += "| Strategy | Aggressive Defense | Take calculated risks to build momentum |\n"
            elif match_phase == 'death_overs' or match_phase == 'closing':
                response += "| Batting | Maximum Risk-Taking | Push for big shots - maximize final overs |\n"
                response += "| Bowling | Vary pace & line | Yorkers and slower balls crucial |\n"
                response += "| Strategy | Defensive Placement | Block boundaries - slower approach |\n"
            else:
                response += "| Batting | Build Platform | Balance between scoring and stability |\n"
                response += "| Bowling | Control & Variation | Vary pace and spin - contain opposition |\n"
                response += "| Strategy | Flexible Approach | Adapt to match situation |\n"
            
            response += "\n📊 **Data-Driven Insight**: Recommendations based on IPL historical analysis and statistical trends."
            
            return response
        
        except Exception as e:
            return f"Error generating predictions: {str(e)}"
    
    def _get_team_summary_response(self, team: str) -> str:
        """Get comprehensive team profile/summary (like a team card)"""
        try:
            # Find team with fuzzy matching
            found_team = self.stats_engine.find_team(team)
            if not found_team:
                return f"❌ Team '{team}' not found in IPL dataset."
            
            stats = self.stats_engine.get_team_stats(found_team)
            
            if not stats or 'error' in stats:
                return f"❌ Team '{found_team}' not found in IPL dataset."
            
            wins = stats.get('wins', 0)
            matches = stats.get('matches', 0)
            losses = matches - wins
            win_pct = stats.get('win_percentage', 0)
            
            # Normalize team name for display
            display_team = self._normalize_team_name(found_team)
            
            response = f"**🏆 {display_team} - Team Profile**\n\n"
            
            # Core statistics - Compact format
            overall_stats = {
                'Matches': matches,
                'Wins': wins,
                'Losses': losses,
                'Win %': f"{win_pct:.1f}%",
            }
            response += self._format_compact_table("📊 Overall Performance", overall_stats)
            
            # Get IPL titles - count championship wins (final match of each season)
            ipl_titles = 0
            all_seasons = self.matches_df['season'].unique()
            championship_years = []
            
            for season in all_seasons:
                season_matches = self.matches_df[self.matches_df['season'] == season]
                if len(season_matches) > 0:
                    # Get the last match of the season (highest match date for finals)
                    season_matches_copy = season_matches.copy()
                    season_matches_copy['date'] = pd.to_datetime(season_matches_copy['date'])
                    final_match = season_matches_copy.loc[season_matches_copy['date'].idxmax()]
                    # Check if our team won this final match
                    if final_match['match_winner'] == found_team:
                        ipl_titles += 1
                        championship_years.append(season)
            
            response += f"**🏅 IPL Championships: {ipl_titles} Title{'s' if ipl_titles != 1 else ''}**\n"
            if championship_years:
                response += f"• Winning Seasons: {', '.join(str(y) for y in sorted(championship_years))}\n\n"
            else:
                response += "\n"
            
            # Get win/loss trends by season
            team_matches = self.matches_df[
                (self.matches_df['team1'] == found_team) | (self.matches_df['team2'] == found_team)
            ]
            
            # Season performance
            season_stats = []
            for season in sorted(self.matches_df['season'].unique()):
                season_matches = team_matches[team_matches['season'] == season]
                if len(season_matches) > 0:
                    season_wins = len(season_matches[season_matches['match_winner'] == found_team])
                    season_matches_count = len(season_matches)
                    season_stats.append({
                        'season': season,
                        'matches': season_matches_count,
                        'wins': season_wins,
                        'win_pct': (season_wins / season_matches_count * 100) if season_matches_count > 0 else 0
                    })
            
            # Ranking comparison
            all_teams = self.all_teams
            team_stats_list = []
            for team_name in all_teams:
                t_stats = self.stats_engine.get_team_stats(team_name)
                if t_stats and 'error' not in t_stats:
                    team_stats_list.append(t_stats)
            
            team_stats_list.sort(key=lambda x: x.get('win_percentage', 0), reverse=True)
            rank = next((i+1 for i, t in enumerate(team_stats_list) if t['team'] == found_team), 0)
            
            response += f"**📈 League Position: Rank #{rank} out of {len(team_stats_list)} teams**\n\n"
            
            # Recent performance
            if len(season_stats) > 0:
                response += f"**📅 Recent Seasons**\n"
                # Show last 5 seasons
                recent_seasons = sorted(season_stats, key=lambda x: x['season'], reverse=True)[:5]
                for season_data in recent_seasons:
                    s = season_data['season']
                    m = season_data['matches']
                    w = season_data['wins']
                    pct = season_data['win_pct']
                    response += f"• **{s}**: {w}W-{m-w}L ({pct:.0f}%)\n"
                response += "\n"
            
            # Home vs Away performance
            home_matches = team_matches[team_matches['team1'] == found_team]
            away_matches = team_matches[team_matches['team2'] == found_team]
            
            home_total = len(home_matches)
            away_total = len(away_matches)
            
            if home_total > 0 or away_total > 0:
                response += f"**🏟️ Home vs Away**\n"
                if home_total > 0:
                    home_wins = len(home_matches[home_matches['match_winner'] == found_team])
                    response += f"• **Home**: {home_wins}/{home_total} wins ({home_wins/home_total*100:.0f}%)\n"
                if away_total > 0:
                    away_wins = len(away_matches[away_matches['match_winner'] == found_team])
                    response += f"• **Away**: {away_wins}/{away_total} wins ({away_wins/away_total*100:.0f}%)\n"
                response += "\n"
            
            return response
        
        except Exception as e:
            return f"❌ Error getting team summary: {str(e)}"
    
    def _get_team_stats_response(self, team: str, metric: str = None) -> str:
        """Get comprehensive team statistics"""
        
        try:
            # Handle "best_team" queries (comparing all teams)
            if metric == 'best_team':
                # Get stats for all teams and rank them
                all_teams = self.all_teams
                team_stats_list = []
                
                for team_name in all_teams:
                    stats = self.stats_engine.get_team_stats(team_name)
                    if stats and 'error' not in stats:
                        team_stats_list.append(stats)
                
                # Sort by win percentage
                team_stats_list.sort(key=lambda x: x.get('win_percentage', 0), reverse=True)
                
                response = "**🏆 IPL Team Rankings (by Win Percentage)**\n\n"
                response += "| Team | Matches | Wins | Losses | Win % |\n"
                response += "|------|---------|------|--------|-------|\n"
                
                for i, stats in enumerate(team_stats_list[:5], 1):
                    wins = stats.get('wins', 0)
                    matches = stats.get('matches', 0)
                    losses = matches - wins
                    win_pct = stats.get('win_percentage', 0)
                    # Normalize team name for display
                    normalized_team = self._normalize_team_name(stats['team'])
                    response += f"| **{normalized_team}** | {matches} | {wins} | {losses} | {win_pct:.1f}% |\n"
                
                response += "\n📊 **Top Performer**: " + team_stats_list[0]['team'] + f" with {team_stats_list[0]['win_percentage']:.1f}% win rate"
                return response
            
            # Find team with fuzzy matching
            found_team = self.stats_engine.find_team(team)
            if not found_team:
                return f"❌ Team '{team}' not found in IPL dataset."
            
            stats = self.stats_engine.get_team_stats(found_team)
            
            if not stats or 'error' in stats:
                return f"❌ Team '{found_team}' not found in IPL dataset."
            
            wins = stats.get('wins', 0)
            matches = stats.get('matches', 0)
            losses = matches - wins
            win_pct = stats.get('win_percentage', 0)
            
            # Normalize team name for display
            display_team = self._normalize_team_name(found_team)
            response = f"**🏏 Team Statistics: {display_team}**\n\n"
            
            # Core statistics
            response += f"**📈 Overall Performance**\n"
            response += f"- Total Matches Played: **{matches}**\n"
            response += f"- Total Wins: **{wins}**\n"
            response += f"- Total Losses: **{losses}**\n"
            response += f"- Win Percentage: **{win_pct:.2f}%**\n\n"
            
            # Get IPL titles - count championship wins (final match of each season)
            # Find the final match of each season (last match ID for that season)
            ipl_titles = 0
            all_seasons = self.matches_df['season'].unique()
            
            for season in all_seasons:
                season_matches = self.matches_df[self.matches_df['season'] == season]
                if len(season_matches) > 0:
                    # Get the last match of the season (highest match ID)
                    final_match = season_matches.loc[season_matches['id'].idxmax()]
                    # Check if our team won this final match
                    if final_match['match_winner'] == found_team:
                        ipl_titles += 1
            
            response += f"**🏆 IPL Titles**\n"
            response += f"- IPL Championships Won: **{ipl_titles}**\n\n"
            
            # Get win/loss trends by season
            final_matches = self.matches_df[
                (self.matches_df['team1'] == found_team) | (self.matches_df['team2'] == found_team)
            ]
            season_stats = final_matches.groupby('season').apply(
                lambda x: {
                    'season': x['season'].iloc[0],
                    'matches': len(x),
                    'wins': len(x[x['match_winner'] == found_team])
                }
            ).values
            
            # Ranking comparison
            all_teams = self.all_teams
            team_stats_list = []
            for team_name in all_teams:
                t_stats = self.stats_engine.get_team_stats(team_name)
                if t_stats and 'error' not in t_stats:
                    team_stats_list.append(t_stats)
            
            team_stats_list.sort(key=lambda x: x.get('win_percentage', 0), reverse=True)
            rank = next((i+1 for i, t in enumerate(team_stats_list) if t['team'] == found_team), 0)
            
            response += f"**📊 Rankings**\n"
            response += f"- Overall Rank (by Win %): **#{rank}** out of {len(team_stats_list)} teams\n\n"
            
            if len(season_stats) > 0:
                response += f"**📅 Recent Performance (Last 3 Seasons)**\n"
                sorted_seasons = sorted(season_stats, key=lambda x: x['season'], reverse=True)[:3]
                for season_data in sorted_seasons:
                    s = season_data['season']
                    m = season_data['matches']
                    w = season_data['wins']
                    response += f"- Season {s}: {w} wins from {m} matches ({w/m*100 if m > 0 else 0:.1f}%)\n"
                response += "\n"
            
            response += f"💡 **Data Source**: IPL dataset with {len(self.matches_df)} matches analyzed"
            
            return response
        
        except Exception as e:
            return f"❌ Error getting team stats: {str(e)}"
    
    def _season_number_to_year(self, season_num: int) -> Optional[int]:
        """Convert IPL season number to year (1=2008, 2=2009, ..., 18=2025)"""
        season_to_year = {
            1: 2008, 2: 2009, 3: 2010, 4: 2011, 5: 2012, 6: 2013,
            7: 2014, 8: 2015, 9: 2016, 10: 2017, 11: 2018, 12: 2019,
            13: 2020, 14: 2021, 15: 2022, 16: 2023, 17: 2024, 18: 2025
        }
        return season_to_year.get(season_num)
    
    def _year_to_season_number(self, year: int) -> Optional[int]:
        """Convert IPL year to season number (1=2008, 2=2009, ..., 18=2025)"""
        season_mapping = {
            2007: 1, 2008: 1,  # IPL 1 was 2007/08
            2009: 2, 2010: 3,  # 2010 is stored as 2009/10, but first year extraction gives 2009
            2011: 4, 2012: 5, 2013: 6,
            2014: 7, 2015: 8, 2016: 9, 2017: 10, 2018: 11, 2019: 12,
            2020: 13, 2021: 14, 2022: 15, 2023: 16, 2024: 17, 2025: 18
        }
        return season_mapping.get(year)
    
    def _get_ipl_winner_response(self, year: int) -> str:
        """Get IPL champion for a specific year"""
        try:
            season_matches = None
            
            # Special handling for specific years
            if year == 2008:
                # IPL 1 is stored as '2007/08'
                season_matches = self.matches_df[self.matches_df['season'] == '2007/08']
            elif year == 2009:
                # IPL 2 is stored as '2009' (not '2009/10' which is 2010)
                season_matches = self.matches_df[self.matches_df['season'] == '2009']
            elif year == 2010:
                # IPL 3 is stored as '2009/10'
                season_matches = self.matches_df[self.matches_df['season'] == '2009/10']
            elif year == 2020:
                # IPL 13 is stored as '2020/21'
                season_matches = self.matches_df[self.matches_df['season'] == '2020/21']
            else:
                # For other years, match directly
                season_matches = self.matches_df[self.matches_df['season'] == str(year)]
            
            if len(season_matches) == 0:
                # Get available seasons
                available_seasons = sorted(self.matches_df['season'].unique())
                season_str = ", ".join([str(s) for s in available_seasons])
                return f"❌ No IPL data found for {year}. Available seasons: {season_str}"
            
            # Get the last match of the season by DATE (not ID, as IDs can be out of order)
            # Convert date column to datetime for proper comparison
            season_matches_copy = season_matches.copy()
            season_matches_copy['date'] = pd.to_datetime(season_matches_copy['date'])
            final_match = season_matches_copy.loc[season_matches_copy['date'].idxmax()]
            winner = final_match['match_winner']
            
            if not winner or pd.isna(winner):
                return f"❌ Could not determine winner for IPL {year}."
            
            # Normalize team names for display
            winner = self._normalize_team_name(winner)
            team1 = self._normalize_team_name(final_match.get('team1', 'TBD'))
            team2 = self._normalize_team_name(final_match.get('team2', 'TBD'))
            
            response = f"**🏆 IPL {year} Champion: {winner}**\n\n"
            response += f"- Final Match: {team1} vs {team2}\n"
            response += f"- Winner: **{winner}**\n"
            response += f"- Venue: {final_match.get('venue', 'Unknown')}\n"
            
            return response
        
        except Exception as e:
            return f"❌ Error getting IPL winner for {year}: {str(e)}"
    
    def _get_mom_count_response(self, player, seasons=None):
        """Get count of Man of the Match awards for a specific player"""
        try:
            # Get all matches where this player won MOM
            mom_matches = self.matches_df[self.matches_df['player_of_match'] == player]
            
            if mom_matches.empty:
                return f"❌ {player} has not won any Man of the Match awards."
            
            mom_count = len(mom_matches)
            
            # Filter by seasons if specified
            if seasons:
                filtered_mom = mom_matches[mom_matches['season'].isin([str(s) for s in seasons])]
                if not filtered_mom.empty:
                    mom_count = len(filtered_mom)
                    mom_matches = filtered_mom
            
            # Get breakdown by season
            season_breakdown = mom_matches['season'].value_counts().sort_index(ascending=False)
            
            response = f"🏆 **{player} - Man of the Match Awards**\n\n"
            response += f"**Total MOM Awards**: {mom_count}\n\n"
            response += "**Breakdown by Season**:\n"
            
            for season, count in season_breakdown.items():
                response += f"- IPL {season}: {count} award{'s' if count > 1 else ''}\n"
            
            # Get recent MOM wins (sorted by date string)
            recent_mom = mom_matches.nlargest(3, 'id')[['date', 'team1', 'team2', 'venue']]
            if not recent_mom.empty:
                response += f"\n**Recent MOM Wins** (Last 3):\n"
                for idx, match in recent_mom.iterrows():
                    response += f"- {match['date']}: {self._normalize_team_name(match['team1'])} vs {self._normalize_team_name(match['team2'])} at {match['venue']}\n"
            
            return response
            
        except Exception as e:
            return f"❌ Error retrieving MOM data for {player}: {str(e)}"
    
    def _get_top_mom_response(self, limit=15):
        """Get ranking of top Man of the Match award winners"""
        try:
            # Count MOM awards by player
            mom_counts = self.matches_df['player_of_match'].value_counts().head(limit)
            
            if mom_counts.empty:
                return "❌ No Man of the Match data available."
            
            response = f"🏆 **Top {limit} Man of the Match Award Winners**\n\n"
            
            for rank, (player, count) in enumerate(mom_counts.items(), 1):
                response += f"{rank}. **{player}**: {count} awards\n"
            
            # Add some stats
            total_unique = self.matches_df['player_of_match'].nunique()
            response += f"\n📊 **Total MOM Winners**: {total_unique} players\n"
            response += f"**Total IPL Matches**: {len(self.matches_df)}\n"
            
            return response
            
        except Exception as e:
            return f"❌ Error retrieving top MOM awards: {str(e)}"
    
    def _get_mom_by_season_response(self, seasons):
        """Get Man of the Match winners for specific season(s)"""
        try:
            season_strs = [str(s) for s in seasons]
            season_matches = self.matches_df[self.matches_df['season'].isin(season_strs)]
            
            if season_matches.empty:
                return f"❌ No data found for seasons: {', '.join(season_strs)}"
            
            response = f"🏆 **Man of the Match Winners**\n\n"
            
            # Get MOM by season
            for season in sorted(season_strs, reverse=True):
                season_data = season_matches[season_matches['season'] == season]
                mom_in_season = season_data['player_of_match'].value_counts()
                
                if not mom_in_season.empty:
                    response += f"**IPL {season}**:\n"
                    for player, count in mom_in_season.items():
                        response += f"- {player}: {count}\n"
                    response += "\n"
            
            return response
            
        except Exception as e:
            return f"❌ Error retrieving MOM by season: {str(e)}"
    
    def _get_mom_in_finals_response(self, seasons=None):
        """Get Man of the Match winners in IPL finals"""
        try:
            # Get all matches and identify finals (last match of each season)
            finals_data = []
            
            # Get all unique seasons
            all_seasons = sorted(self.matches_df['season'].unique())
            
            for season in all_seasons:
                season_matches = self.matches_df[self.matches_df['season'] == season]
                
                if season_matches.empty:
                    continue
                
                # Get the last match of the season by ID (usually the final)
                # Sort by 'id' to get the last match
                last_match = season_matches.nlargest(1, 'id').iloc[0]
                
                # Check if this is likely a final (it's the last match of the season)
                finals_data.append({
                    'season': season,
                    'date': last_match['date'],
                    'team1': last_match['team1'],
                    'team2': last_match['team2'],
                    'player_of_match': last_match['player_of_match'],
                    'venue': last_match['venue'],
                    'match_winner': last_match['match_winner']
                })
            
            # Convert to DataFrame for easier filtering
            finals_df = pd.DataFrame(finals_data)
            
            # Filter by seasons if specified
            if seasons:
                season_strs = [str(s) for s in seasons]
                finals_df = finals_df[finals_df['season'].isin(season_strs)]
            
            if finals_df.empty:
                return f"❌ No final match data found for the specified seasons."
            
            response = f"🏆 **Man of the Match in IPL Finals**\n\n"
            response += f"**Total Finals**: {len(finals_df)}\n\n"
            
            response += "**MOM Winners by Final**:\n"
            for idx, match in finals_df.iterrows():
                team1_norm = self._normalize_team_name(match['team1'])
                team2_norm = self._normalize_team_name(match['team2'])
                response += f"- IPL {match['season']}: **{match['player_of_match']}** ({team1_norm} vs {team2_norm})\n"
            
            # Get MOM frequency in finals
            mom_counts = finals_df['player_of_match'].value_counts()
            
            if len(mom_counts) > 0:
                response += f"\n**Most MOMs in Finals**:\n"
                for player, count in mom_counts.head(5).items():
                    response += f"- {player}: {count} final{'s' if count > 1 else ''}\n"
            
            return response
            
        except Exception as e:
            return f"❌ Error retrieving MOM in finals: {str(e)}"
    
    # ===== NEW ADVANCED METRICS HANDLERS =====
    
    def _get_strike_rate_response(self, player: str, seasons: List[int] = None) -> str:
        """Get strike rate analysis for a batter"""
        try:
            found_player = self.stats_engine.find_player(player)
            if not found_player:
                return f"❌ Player '{player}' not found."
            
            # Get all deliveries faced by this player
            player_deliveries = self.deliveries_df[self.deliveries_df['batter'] == found_player]
            
            if player_deliveries.empty:
                return f"❌ No batting data found for {found_player}."
            
            # Filter by seasons if provided  
            if seasons:
                # Season mapping: Season N = Year (2007 + N)
                # Season 1 = 2008, Season 18 = 2025, etc.
                # Season string "2007/08" = year 2008 (use second year)
                
                matches_with_season = self.matches_df[['id', 'season']].copy()
                
                def get_year_from_season(season_str):
                    season_str = str(season_str).strip()
                    if '/' in season_str:
                        # "2007/08" → 2008, "2024/25" → 2025 (second year)
                        parts = season_str.split('/')
                        second_year = int(parts[1])
                        # Handle 2-digit years: "08" → 2008, "25" → 2025
                        if second_year < 100:
                            return 2000 + second_year
                        return second_year
                    else:
                        # "2009" → 2009
                        return int(season_str)
                
                # Filter matches by requested years
                season_match_ids = []
                for _, row in matches_with_season.iterrows():
                    season_year = get_year_from_season(row['season'])
                    if season_year in seasons:
                        season_match_ids.append(row['id'])
                
                season_match_ids = set(season_match_ids)
                if not season_match_ids:
                    return f"❌ No data for {found_player} in {', '.join(str(s) for s in seasons)}"
                
                # Filter deliveries by match_id
                player_deliveries = player_deliveries[player_deliveries['match_id'].isin(season_match_ids)]
                if player_deliveries.empty:
                    return f"❌ No data for {found_player} in {', '.join(str(s) for s in seasons)}"
                period = f"IPL {', '.join(str(s) for s in seasons)}"
            else:
                period = "Career"
            
            # Calculate strike rate
            total_runs = player_deliveries['batsman_runs'].sum()
            total_balls = len(player_deliveries)
            strike_rate = (total_runs / total_balls * 100) if total_balls > 0 else 0
            
            # Format response - NO % sign
            response = f"⚡ **{found_player} - Strike Rate ({period})**\n\n"
            response += f"**Strike Rate**: {strike_rate:.2f}\n"
            response += f"- Total Runs: {total_runs}\n"
            response += f"- Total Balls: {total_balls}\n"
            response += f"- Matches: {player_deliveries['match_id'].nunique()}\n\n"
            
            if strike_rate > 140:
                response += "🔥 Excellent - Highly aggressive\n"
            elif strike_rate > 130:
                response += "✅ Very Good - Above average\n"
            else:
                response += "⚪ Solid striker\n"
            
            return response
        except Exception as e:
            return f"❌ Error analyzing strike rate: {str(e)}"
    def _get_economy_rate_response(self, player: str, seasons: List[int] = None) -> str:
        """Get economy rate analysis for a bowler"""
        try:
            found_player = self.stats_engine.find_player(player)
            if not found_player:
                return f"❌ Player '{player}' not found."
            
            # Get all deliveries bowled by this player
            player_deliveries = self.deliveries_df[self.deliveries_df['bowler'] == found_player]
            
            if player_deliveries.empty:
                return f"❌ No bowling data found for {found_player}."
            
            # Filter by seasons if provided
            if seasons:
                # Season mapping: Season N = Year (2007 + N)
                # Season 1 = 2008, Season 18 = 2025, etc.
                # Season string "2007/08" = year 2008 (use second year)
                
                matches_with_season = self.matches_df[['id', 'season']].copy()
                
                def get_year_from_season(season_str):
                    season_str = str(season_str).strip()
                    if '/' in season_str:
                        # "2007/08" → 2008, "2024/25" → 2025 (second year)
                        parts = season_str.split('/')
                        second_year = int(parts[1])
                        # Handle 2-digit years: "08" → 2008, "25" → 2025
                        if second_year < 100:
                            return 2000 + second_year
                        return second_year
                    else:
                        # "2009" → 2009
                        return int(season_str)
                
                # Filter matches by requested years
                season_match_ids = []
                for _, row in matches_with_season.iterrows():
                    season_year = get_year_from_season(row['season'])
                    if season_year in seasons:
                        season_match_ids.append(row['id'])
                
                season_match_ids = set(season_match_ids)
                if not season_match_ids:
                    return f"❌ No data for {found_player} in {', '.join(str(s) for s in seasons)}"
                
                # Filter deliveries by match_id
                player_deliveries = player_deliveries[player_deliveries['match_id'].isin(season_match_ids)]
                if player_deliveries.empty:
                    return f"❌ No data for {found_player} in {', '.join(str(s) for s in seasons)}"
                period = f"IPL {', '.join(str(s) for s in seasons)}"
            else:
                period = "Career"
            
            # Calculate economy
            total_runs_conceded = player_deliveries['total_runs'].sum()
            total_balls_bowled = len(player_deliveries)
            total_overs = total_balls_bowled / 6
            economy = (total_runs_conceded / total_overs) if total_overs > 0 else 0
            
            # Count wickets
            wickets = len(player_deliveries[player_deliveries['is_wicket'] == 1])
            
            # Format response
            response = f"🎯 **{found_player} - Economy ({period})**\n\n"
            response += f"**Economy Rate**: {economy:.2f} runs/over\n"
            response += f"- Runs Conceded: {total_runs_conceded}\n"
            response += f"- Balls: {total_balls_bowled} ({total_overs:.1f} overs)\n"
            response += f"- Wickets: {wickets}\n"
            response += f"- Matches: {player_deliveries['match_id'].nunique()}\n\n"
            
            if economy < 7:
                response += "🔥 Excellent - Best bowlers\n"
            elif economy < 8:
                response += "✅ Very Good - Above average\n"
            else:
                response += "⚠️ High economy\n"
            
            return response
        except Exception as e:
            return f"❌ Error analyzing economy rate: {str(e)}"
    
    def _get_powerplay_response(self, player: str, seasons: List[int] = None, opposition_team: str = None) -> str:
        """Get powerplay performance analysis"""
        try:
            found_player = self.stats_engine.find_player(player)
            if not found_player:
                return f"❌ Player '{player}' not found."
            
            # Get powerplay deliveries (overs 0-5)
            player_deliveries = self.deliveries_df[self.deliveries_df['batter'] == found_player]
            
            # Apply opposition team filter
            if opposition_team:
                opp_matches = self.matches_df[
                    (self.matches_df['team1'] == opposition_team) | (self.matches_df['team2'] == opposition_team)
                ]['id']
                player_deliveries = player_deliveries[player_deliveries['match_id'].isin(opp_matches)]
            
            # Filter by seasons if provided
            if seasons:
                # Season mapping: "2007/08" = 2008, "2024/25" = 2025
                
                matches_with_season = self.matches_df[['id', 'season']].copy()
                
                def get_year_from_season(season_str):
                    season_str = str(season_str).strip()
                    if '/' in season_str:
                        parts = season_str.split('/')
                        second_year = int(parts[1])
                        if second_year < 100:
                            return 2000 + second_year
                        return second_year
                    else:
                        return int(season_str)
                
                season_match_ids = []
                for _, row in matches_with_season.iterrows():
                    season_year = get_year_from_season(row['season'])
                    if season_year in seasons:
                        season_match_ids.append(row['id'])
                
                if season_match_ids:
                    player_deliveries = player_deliveries[player_deliveries['match_id'].isin(season_match_ids)]
                
                period = f"IPL {', '.join(str(s) for s in seasons)}"
            else:
                period = "Career"
            
            powerplay_data = player_deliveries[player_deliveries['overs'] < 6]
            
            if powerplay_data.empty:
                return f"❌ No powerplay batting data found for {found_player} in {period}."
            
            # Calculate powerplay stats
            pp_runs = powerplay_data['batsman_runs'].sum()
            pp_balls = len(powerplay_data)
            pp_sr = (pp_runs / pp_balls * 100) if pp_balls > 0 else 0
            pp_wickets = len(powerplay_data[powerplay_data['is_wicket'] == 1])
            
            # Compare with overall stats
            overall_runs = player_deliveries['batsman_runs'].sum()
            overall_balls = len(player_deliveries)
            overall_sr = (overall_runs / overall_balls * 100) if overall_balls > 0 else 0
            
            opp_label = f" vs {opposition_team}" if opposition_team else ""
            response = f"🌅 **{found_player} - Powerplay Performance (Overs 0-6){opp_label} - {period}**\n\n"
            response += f"**Powerplay Stats**:\n"
            response += f"- Runs: {pp_runs}\n"
            response += f"- Balls: {pp_balls}\n"
            response += f"- Strike Rate: {pp_sr:.2f}\n"
            response += f"- Wickets Lost: {pp_wickets}\n\n"
            
            response += f"**Comparison with Overall Performance**:\n"
            response += f"- Powerplay SR: {pp_sr:.2f} vs Overall SR: {overall_sr:.2f}\n"
            if pp_sr > overall_sr:
                response += f"- ✅ **Aggressive Powerplay** - {pp_sr - overall_sr:.2f} higher strike rate\n"
            else:
                response += f"- ⚠️ **Cautious Powerplay** - {overall_sr - pp_sr:.2f} lower strike rate\n"
            
            return response
        except Exception as e:
            return f"❌ Error analyzing powerplay performance: {str(e)}"
    
    def _get_death_overs_response(self, player: str, seasons: List[int] = None) -> str:
        """Get death overs performance analysis"""
        try:
            found_player = self.stats_engine.find_player(player)
            if not found_player:
                return f"❌ Player '{player}' not found."
            
            # Get death overs deliveries (overs 16-19, i.e., overs >= 16)
            player_deliveries = self.deliveries_df[self.deliveries_df['batter'] == found_player]
            
            # Apply opposition team filter
            if opposition_team:
                opp_matches = self.matches_df[
                    (self.matches_df['team1'] == opposition_team) | (self.matches_df['team2'] == opposition_team)
                ]['id']
                player_deliveries = player_deliveries[player_deliveries['match_id'].isin(opp_matches)]
            
            # Filter by seasons if provided
            if seasons:
                # Season mapping: "2007/08" = 2008, "2024/25" = 2025
                
                matches_with_season = self.matches_df[['id', 'season']].copy()
                
                def get_year_from_season(season_str):
                    season_str = str(season_str).strip()
                    if '/' in season_str:
                        parts = season_str.split('/')
                        second_year = int(parts[1])
                        if second_year < 100:
                            return 2000 + second_year
                        return second_year
                    else:
                        return int(season_str)
                
                season_match_ids = []
                for _, row in matches_with_season.iterrows():
                    season_year = get_year_from_season(row['season'])
                    if season_year in seasons:
                        season_match_ids.append(row['id'])
                
                if season_match_ids:
                    player_deliveries = player_deliveries[player_deliveries['match_id'].isin(season_match_ids)]
                
                period = f"IPL {', '.join(str(s) for s in seasons)}"
            else:
                period = "Career"
            
            death_data = player_deliveries[player_deliveries['overs'] >= 16]
            
            if death_data.empty:
                return f"❌ No death overs batting data found for {found_player} in {period}."
            
            # Calculate death overs stats
            death_runs = death_data['batsman_runs'].sum()
            death_balls = len(death_data)
            death_sr = (death_runs / death_balls * 100) if death_balls > 0 else 0
            death_fours = len(death_data[death_data['batsman_runs'] == 4])
            death_sixes = len(death_data[death_data['batsman_runs'] == 6])
            
            # Compare with overall stats
            overall_runs = player_deliveries['batsman_runs'].sum()
            overall_balls = len(player_deliveries)
            overall_sr = (overall_runs / overall_balls * 100) if overall_balls > 0 else 0
            
            response = f"💣 **{found_player} - Death Overs Performance (Overs 16-20) - {period}**\n\n"
            response += f"**Death Overs Stats**:\n"
            response += f"- Runs: {death_runs}\n"
            response += f"- Balls: {death_balls}\n"
            response += f"- Strike Rate: {death_sr:.2f}\n"
            response += f"- Fours: {death_fours} | Sixes: {death_sixes}\n\n"
            
            response += f"**Comparison with Overall Performance**:\n"
            response += f"- Death Overs SR: {death_sr:.2f} vs Overall SR: {overall_sr:.2f}\n"
            if death_sr > overall_sr:
                response += f"- ✅ **Strong Finisher** - {death_sr - overall_sr:.2f} higher in death overs\n"
            else:
                response += f"- ⚠️ **Struggles in Death** - {overall_sr - death_sr:.2f} lower in death overs\n"
            
            return response
        except Exception as e:
            return f"❌ Error analyzing death overs performance: {str(e)}"
    
    def _get_player_comparison_response(self, player1: str, player2: str, seasons: List[int] = None) -> str:
        """Compare two players' performance"""
        try:
            p1 = self.stats_engine.find_player(player1)
            p2 = self.stats_engine.find_player(player2)
            
            if not p1 or not p2:
                return f"❌ One or both players not found."
            
            # Get stats for both players
            p1_deliveries = self.deliveries_df[self.deliveries_df['batter'] == p1]
            p2_deliveries = self.deliveries_df[self.deliveries_df['batter'] == p2]
            
            # Filter by seasons if provided
            if p1_deliveries.empty or p2_deliveries.empty:
                return f"❌ Insufficient data for one or both players."
            
            if seasons:
                # Season mapping: "2007/08" = 2008, "2024/25" = 2025
                
                matches_with_season = self.matches_df[['id', 'season']].copy()
                
                def get_year_from_season(season_str):
                    season_str = str(season_str).strip()
                    if '/' in season_str:
                        parts = season_str.split('/')
                        second_year = int(parts[1])
                        if second_year < 100:
                            return 2000 + second_year
                        return second_year
                    else:
                        return int(season_str)
                
                season_match_ids = []
                for _, row in matches_with_season.iterrows():
                    season_year = get_year_from_season(row['season'])
                    if season_year in seasons:
                        season_match_ids.append(row['id'])
                
                season_match_ids = set(season_match_ids)
                if season_match_ids:
                    p1_deliveries = p1_deliveries[p1_deliveries['match_id'].isin(season_match_ids)]
                    p2_deliveries = p2_deliveries[p2_deliveries['match_id'].isin(season_match_ids)]
                
                period = f" - {', '.join(str(s) for s in seasons)}"
            else:
                period = ""
            
            if p1_deliveries.empty or p2_deliveries.empty:
                return f"❌ No data for comparison in selected years."
            
            # Calculate comparison metrics
            p1_runs = p1_deliveries['batsman_runs'].sum()
            p1_balls = len(p1_deliveries)
            p1_sr = (p1_runs / p1_balls * 100) if p1_balls > 0 else 0
            
            p2_runs = p2_deliveries['batsman_runs'].sum()
            p2_balls = len(p2_deliveries)
            p2_sr = (p2_runs / p2_balls * 100) if p2_balls > 0 else 0
            
            response = f"⚖️ **Comparison: {p1} vs {p2}{period}**\n\n"
            response += "| Metric | " + p1 + " | " + p2 + " | Leader |\n"
            response += "|--------|--------|--------|--------|\n"
            response += f"| Total Runs | {p1_runs} | {p2_runs} | {'🔴 ' + p1 if p1_runs > p2_runs else ('🔴 ' + p2 if p2_runs > p1_runs else '🟰')} |\n"
            response += f"| Strike Rate | {p1_sr:.2f} | {p2_sr:.2f} | {'🔴 ' + p1 if p1_sr > p2_sr else ('🔴 ' + p2 if p2_sr > p1_sr else '🟰')} |\n"
            response += f"| Matches | {p1_deliveries['match_id'].nunique()} | {p2_deliveries['match_id'].nunique()} | {'🔴 ' + p1 if p1_deliveries['match_id'].nunique() > p2_deliveries['match_id'].nunique() else ('🔴 ' + p2 if p2_deliveries['match_id'].nunique() > p1_deliveries['match_id'].nunique() else '🟰')} |\n"
            
            return response
        except Exception as e:
            return f"❌ Error comparing players: {str(e)}"