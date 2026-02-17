# 🏏 Statsman — IPL Analytics & AI Chatbot

A full-stack IPL (Indian Premier League) analytics app with an AI-powered cricket chatbot, player profiles, head-to-head comparisons, and current form analysis. Built with **Next.js 16** + **FastAPI**.

![Next.js](https://img.shields.io/badge/Next.js-16-black?logo=next.js)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-009688?logo=fastapi)
![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-412991?logo=openai)

---

## Features

### CricBot (AI Chatbot)
- Natural language cricket queries
- Smart player name resolution with nicknames (Thala, Gabbar, SKY, DK), full names, abbreviations
- Season/venue/powerplay filters
- IPL records: fastest fifties, centuries, best bowling figures
- Team-level queries

### Player Profiles
- Comprehensive batting and bowling career stats
- Season-wise breakdown
- Search any of 767+ IPL players

### Head-to-Head
- Batter vs Bowler matchups
- Team vs Team records
- All-Rounder vs All-Rounder comparisons
- Detailed dismissal patterns and phase-wise analysis

### Current Form
- Recent match form for any player
- Rolling averages and strike rates
- Latest season performance snapshots

---

## Quick Start

### Prerequisites
- **Node.js** 18+ and **npm**
- **Python** 3.10+
- **OpenAI API Key** ([get one here](https://platform.openai.com/api-keys))

### 1. Clone the repo
```bash
git clone https://github.com/vikrant058/statsman-ipl.git
cd statsman-ipl
```

### 2. Set up the backend
```bash
cd backend
pip install -r requirements.txt
export OPENAI_API_KEY="sk-your-key-here"
python main.py
```
The backend runs on **http://localhost:8000**

### 3. Set up the frontend
```bash
# In a new terminal, from the project root
npm install
npm run dev
```
The app opens at **http://localhost:3000**

---

## Project Structure
```
statsman-ipl/
|-- app/                     # Next.js frontend
|   |-- page.tsx             # Landing page + tab navigation
|   |-- components/
|       |-- CricbotTab.tsx   # AI chatbot interface
|       |-- ProfilesTab.tsx  # Player profile search
|       |-- H2HTab.tsx       # Head-to-head comparisons
|       |-- FormTab.tsx      # Current form analysis
|-- backend/                  # FastAPI backend
|   |-- main.py              # API routes and server entry
|   |-- openai_handler.py    # AI query processing and NLP
|   |-- stats_engine.py      # Statistical computation engine
|   |-- ai_engine.py         # AI response generation
|   |-- data_loader.py       # CSV data loading and caching
|   |-- player_aliases.json  # 5400+ player name aliases
|   |-- team_aliases.json    # Team name mappings
|   |-- deliveries.csv       # Ball-by-ball IPL data (2008-2025)
|   |-- matches.csv          # Match-level IPL data
|   |-- requirements.txt     # Python dependencies
|-- .env.example
|-- package.json
|-- README.md
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /api/highlights | Landing page IPL highlights |
| POST | /api/chat | AI chatbot query |
| GET | /api/player/{name} | Player career profile |
| GET | /api/h2h/{player1}/{player2} | Head-to-head comparison |
| GET | /api/form/{name} | Current form stats |
| GET | /api/rankings | Top IPL player rankings |

---

## Data

The app uses ball-by-ball IPL data covering:
- **1,169 matches** across **18 seasons** (2008-2025)
- **278,000+ deliveries** with detailed batting, bowling, and fielding data
- **767 unique players**

Data sourced from [Cricsheet](https://cricsheet.org/) (open data).

---

## How the Chatbot Works

1. **Query Classification** - Determines query type: player profile, head-to-head, records, team stats, or general cricket
2. **Player Resolution** - Multi-step name matching: first-name mappings (120+), alias database (5400+ entries), word matching, partial matching, fuzzy matching
3. **Filter Extraction** - Parses seasons, venues, match phases from natural language
4. **Stats Computation** - Runs against ball-by-ball data using pandas
5. **AI Response** - Formats results with GPT-4o-mini for natural language output

---

## Contributing

1. Fork the repo
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

This project is open source and available under the [MIT License](LICENSE).

---

## Acknowledgements

- [Cricsheet](https://cricsheet.org/) for the open IPL ball-by-ball data
- [OpenAI](https://openai.com/) for GPT-4o-mini
- [Next.js](https://nextjs.org/) and [FastAPI](https://fastapi.tiangolo.com/) frameworks
