"""
MLB Data Fetcher Module
Obtiene datos históricos y actuales de la MLB para el modelo de predicción.
"""

import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from bs4 import BeautifulSoup
import time
import json
import os

try:
    from src.injury_report import InjuryReportFetcher, InjuryImpactCalculator
    HAS_INJURY_MODULE = True
except ImportError:
    HAS_INJURY_MODULE = False

try:
    from src.pitcher_rest import PitcherRestCalculator, BullpenUsageTracker, WeatherFetcher
    HAS_REST_MODULE = True
except ImportError:
    HAS_REST_MODULE = False

try:
    from src.game_context import (UmpireAnalyzer, PitcherMatchup, 
                                   BullpenQuality, DayNightAnalyzer)
    HAS_CONTEXT_MODULE = True
except ImportError:
    HAS_CONTEXT_MODULE = False


class MLBDataFetcher:
    """Clase para obtener datos de la MLB desde múltiples fuentes."""
    
    def __init__(self):
        self.base_url = "https://statsapi.mlb.com/api/v1"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self.cache_dir = os.path.join(os.path.dirname(__file__), '..', 'cache')
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # Cache en memoria para reducir llamadas API
        self._standings_cache = {}
        self._pitcher_cache = {}
        self._team_stats_cache = {}
        
    def get_todays_games(self) -> List[Dict]:
        """Obtiene los juegos programados para hoy."""
        today = datetime.now().strftime('%Y-%m-%d')
        return self.get_games_by_date(today)
    
    def get_games_by_date(self, date: str) -> List[Dict]:
        """Obtiene juegos para una fecha específica."""
        url = f"{self.base_url}/schedule"
        params = {
            'sportId': 1,
            'date': date,
            'hydrate': 'team,probablePitcher,odds,weather,venue'
        }
        
        try:
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            games = []
            if data.get('dates'):
                for game_data in data['dates'][0].get('games', []):
                    game_info = self._parse_game_info(game_data)
                    if game_info:
                        games.append(game_info)
            return games
        except Exception as e:
            print(f"Error fetching games: {e}")
            return []
    
    def _parse_game_info(self, game_data: Dict) -> Optional[Dict]:
        """Parsea información de un juego."""
        try:
            away_team = game_data['teams']['away']['team']
            home_team = game_data['teams']['home']['team']
            
            away_pitcher = game_data['teams']['away'].get('probablePitcher', {})
            home_pitcher = game_data['teams']['home'].get('probablePitcher', {})
            
            return {
                'game_id': game_data['gamePk'],
                'game_date': game_data['gameDate'],
                'game_time': game_data.get('gameDate', ''),
                'status': game_data.get('status', {}).get('detailedState', 'Scheduled'),
                'venue': game_data.get('venue', {}).get('name', 'Unknown'),
                'away_team_id': away_team['id'],
                'away_team_name': away_team['name'],
                'away_team_abbr': away_team.get('abbreviation', ''),
                'home_team_id': home_team['id'],
                'home_team_name': home_team['name'],
                'home_team_abbr': home_team.get('abbreviation', ''),
                'away_pitcher_id': away_pitcher.get('id'),
                'away_pitcher_name': away_pitcher.get('fullName', 'TBD'),
                'home_pitcher_id': home_pitcher.get('id'),
                'home_pitcher_name': home_pitcher.get('fullName', 'TBD'),
            }
        except Exception as e:
            print(f"Error parsing game: {e}")
            return None
    
    def get_team_stats(self, team_id: int, season: int = None) -> Dict:
        """Obtiene estadísticas del equipo."""
        if season is None:
            season = datetime.now().year
            
        url = f"{self.base_url}/teams/{team_id}/stats"
        params = {
            'stats': 'season',
            'season': season,
            'group': 'hitting,pitching,fielding'
        }
        
        try:
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            return self._parse_team_stats(data)
        except Exception as e:
            print(f"Error fetching team stats: {e}")
            return {}
    
    def _parse_team_stats(self, data: Dict) -> Dict:
        """Parsea estadísticas del equipo."""
        stats = {}
        for stat_group in data.get('stats', []):
            group_name = stat_group.get('group', {}).get('displayName', '')
            for split in stat_group.get('splits', []):
                stat_data = split.get('stat', {})
                for key, value in stat_data.items():
                    stats[f"{group_name}_{key}"] = value
        return stats
    
    def get_team_recent_record(self, team_id: int, games: int = 10) -> Dict:
        """Obtiene el récord reciente del equipo."""
        url = f"{self.base_url}/schedule"
        end_date = datetime.now()
        start_date = end_date - timedelta(days=30)
        
        params = {
            'sportId': 1,
            'teamId': team_id,
            'startDate': start_date.strftime('%Y-%m-%d'),
            'endDate': end_date.strftime('%Y-%m-%d'),
            'gameType': 'R'
        }
        
        try:
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            wins = 0
            losses = 0
            runs_scored = 0
            runs_allowed = 0
            game_count = 0
            
            for date_data in data.get('dates', []):
                for game in date_data.get('games', []):
                    if game.get('status', {}).get('codedGameState') == 'F':
                        game_count += 1
                        if game_count > games:
                            break
                            
                        teams = game.get('teams', {})
                        if teams.get('away', {}).get('team', {}).get('id') == team_id:
                            team_data = teams['away']
                            opp_data = teams['home']
                        else:
                            team_data = teams['home']
                            opp_data = teams['away']
                        
                        if team_data.get('isWinner'):
                            wins += 1
                        else:
                            losses += 1
                        
                        runs_scored += team_data.get('score', 0)
                        runs_allowed += opp_data.get('score', 0)
                
                if game_count >= games:
                    break
            
            return {
                'recent_wins': wins,
                'recent_losses': losses,
                'recent_win_pct': wins / max(wins + losses, 1),
                'recent_runs_scored': runs_scored / max(game_count, 1),
                'recent_runs_allowed': runs_allowed / max(game_count, 1),
                'recent_run_diff': (runs_scored - runs_allowed) / max(game_count, 1)
            }
        except Exception as e:
            print(f"Error fetching recent record: {e}")
            return {
                'recent_wins': 0,
                'recent_losses': 0,
                'recent_win_pct': 0.5,
                'recent_runs_scored': 4.5,
                'recent_runs_allowed': 4.5,
                'recent_run_diff': 0
            }
    
    def get_pitcher_stats(self, pitcher_id: int, season: int = None) -> Dict:
        """Obtiene estadísticas del pitcher."""
        if pitcher_id is None:
            return self._default_pitcher_stats()
            
        if season is None:
            season = datetime.now().year
            
        url = f"{self.base_url}/people/{pitcher_id}/stats"
        params = {
            'stats': 'season',
            'season': season,
            'group': 'pitching'
        }
        
        try:
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            for stat_group in data.get('stats', []):
                for split in stat_group.get('splits', []):
                    stat = split.get('stat', {})
                    return {
                        'pitcher_era': float(stat.get('era', 4.50)),
                        'pitcher_whip': float(stat.get('whip', 1.30)),
                        'pitcher_wins': int(stat.get('wins', 0)),
                        'pitcher_losses': int(stat.get('losses', 0)),
                        'pitcher_strikeouts': int(stat.get('strikeOuts', 0)),
                        'pitcher_innings': float(stat.get('inningsPitched', 0)),
                        'pitcher_k_per_9': float(stat.get('strikeoutsPer9Inn', 8.0)),
                        'pitcher_bb_per_9': float(stat.get('walksPer9Inn', 3.0)),
                        'pitcher_hr_per_9': float(stat.get('homeRunsPer9', 1.0)),
                        'pitcher_avg_against': float(stat.get('avg', .250)),
                    }
            return self._default_pitcher_stats()
        except Exception as e:
            print(f"Error fetching pitcher stats: {e}")
            return self._default_pitcher_stats()
    
    def _default_pitcher_stats(self) -> Dict:
        """Retorna estadísticas por defecto para un pitcher desconocido."""
        return {
            'pitcher_era': 4.50,
            'pitcher_whip': 1.30,
            'pitcher_wins': 0,
            'pitcher_losses': 0,
            'pitcher_strikeouts': 0,
            'pitcher_innings': 0,
            'pitcher_k_per_9': 8.0,
            'pitcher_bb_per_9': 3.0,
            'pitcher_hr_per_9': 1.0,
            'pitcher_avg_against': 0.250,
        }
    
    def get_head_to_head(self, team1_id: int, team2_id: int, season: int = None) -> Dict:
        """Obtiene el historial de enfrentamientos entre dos equipos."""
        if season is None:
            season = datetime.now().year
            
        url = f"{self.base_url}/schedule"
        params = {
            'sportId': 1,
            'teamId': team1_id,
            'opponentId': team2_id,
            'season': season,
            'gameType': 'R'
        }
        
        try:
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            team1_wins = 0
            team2_wins = 0
            
            for date_data in data.get('dates', []):
                for game in date_data.get('games', []):
                    if game.get('status', {}).get('codedGameState') == 'F':
                        teams = game.get('teams', {})
                        if teams.get('away', {}).get('team', {}).get('id') == team1_id:
                            if teams['away'].get('isWinner'):
                                team1_wins += 1
                            else:
                                team2_wins += 1
                        else:
                            if teams['home'].get('isWinner'):
                                team1_wins += 1
                            else:
                                team2_wins += 1
            
            total_games = team1_wins + team2_wins
            return {
                'h2h_team1_wins': team1_wins,
                'h2h_team2_wins': team2_wins,
                'h2h_team1_pct': team1_wins / max(total_games, 1),
                'h2h_total_games': total_games
            }
        except Exception as e:
            print(f"Error fetching H2H: {e}")
            return {
                'h2h_team1_wins': 0,
                'h2h_team2_wins': 0,
                'h2h_team1_pct': 0.5,
                'h2h_total_games': 0
            }
    
    def get_team_standings(self, team_id: int, season: int = None) -> Dict:
        """Obtiene la posición del equipo en la tabla."""
        if season is None:
            season = datetime.now().year
            
        url = f"{self.base_url}/standings"
        params = {
            'leagueId': '103,104',
            'season': season,
            'standingsTypes': 'regularSeason'
        }
        
        try:
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            for record in data.get('records', []):
                for team_record in record.get('teamRecords', []):
                    if team_record.get('team', {}).get('id') == team_id:
                        return {
                            'wins': team_record.get('wins', 0),
                            'losses': team_record.get('losses', 0),
                            'win_pct': float(team_record.get('winningPercentage', 0.500)),
                            'games_back': float(team_record.get('gamesBack', '-').replace('-', '0')),
                            'runs_scored': team_record.get('runsScored', 0),
                            'runs_allowed': team_record.get('runsAllowed', 0),
                            'run_differential': team_record.get('runDifferential', 0),
                            'home_wins': team_record.get('records', {}).get('splitRecords', [{}])[0].get('wins', 0),
                            'home_losses': team_record.get('records', {}).get('splitRecords', [{}])[0].get('losses', 0),
                            'away_wins': team_record.get('records', {}).get('splitRecords', [{}])[1].get('wins', 0),
                            'away_losses': team_record.get('records', {}).get('splitRecords', [{}])[1].get('losses', 0),
                            'streak': team_record.get('streak', {}).get('streakNumber', 0),
                            'streak_type': team_record.get('streak', {}).get('streakType', 'W'),
                            'last_10_wins': team_record.get('records', {}).get('splitRecords', [{}])[2].get('wins', 5),
                            'last_10_losses': team_record.get('records', {}).get('splitRecords', [{}])[2].get('losses', 5),
                        }
            return self._default_standings()
        except Exception as e:
            print(f"Error fetching standings: {e}")
            return self._default_standings()
    
    def _default_standings(self) -> Dict:
        """Retorna standings por defecto."""
        return {
            'wins': 40,
            'losses': 40,
            'win_pct': 0.500,
            'games_back': 0,
            'runs_scored': 300,
            'runs_allowed': 300,
            'run_differential': 0,
            'home_wins': 20,
            'home_losses': 20,
            'away_wins': 20,
            'away_losses': 20,
            'streak': 0,
            'streak_type': 'W',
            'last_10_wins': 5,
            'last_10_losses': 5,
        }
    
    def get_all_teams(self) -> List[Dict]:
        """Obtiene todos los equipos de la MLB."""
        url = f"{self.base_url}/teams"
        params = {'sportId': 1}
        
        try:
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            teams = []
            for team in data.get('teams', []):
                teams.append({
                    'id': team['id'],
                    'name': team['name'],
                    'abbreviation': team.get('abbreviation', ''),
                    'division': team.get('division', {}).get('name', ''),
                    'league': team.get('league', {}).get('name', ''),
                })
            return teams
        except Exception as e:
            print(f"Error fetching teams: {e}")
            return []
    
    def compile_game_features(self, game: Dict) -> Dict:
        """Compila todas las características para un juego específico."""
        features = {}
        
        # Información básica del juego
        features['game_id'] = game['game_id']
        features['away_team'] = game['away_team_name']
        features['home_team'] = game['home_team_name']
        features['away_pitcher'] = game['away_pitcher_name']
        features['home_pitcher'] = game['home_pitcher_name']
        features['venue'] = game.get('venue', 'Unknown')
        
        # Estadísticas del equipo visitante
        away_standings = self.get_team_standings(game['away_team_id'])
        for key, value in away_standings.items():
            features[f'away_{key}'] = value
        
        away_recent = self.get_team_recent_record(game['away_team_id'])
        for key, value in away_recent.items():
            features[f'away_{key}'] = value
        
        # Estadísticas del equipo local
        home_standings = self.get_team_standings(game['home_team_id'])
        for key, value in home_standings.items():
            features[f'home_{key}'] = value
        
        home_recent = self.get_team_recent_record(game['home_team_id'])
        for key, value in home_recent.items():
            features[f'home_{key}'] = value
        
        # Estadísticas de pitchers
        away_pitcher_stats = self.get_pitcher_stats(game['away_pitcher_id'])
        for key, value in away_pitcher_stats.items():
            features[f'away_{key}'] = value
        
        home_pitcher_stats = self.get_pitcher_stats(game['home_pitcher_id'])
        for key, value in home_pitcher_stats.items():
            features[f'home_{key}'] = value
        
        # Head to Head
        h2h = self.get_head_to_head(game['home_team_id'], game['away_team_id'])
        features['h2h_home_wins'] = h2h['h2h_team1_wins']
        features['h2h_away_wins'] = h2h['h2h_team2_wins']
        features['h2h_home_pct'] = h2h['h2h_team1_pct']
        
        # Ventaja de local
        features['is_home'] = 1
        
        # Características derivadas para el modelo
        features['win_pct_diff'] = features.get('home_win_pct', 0.5) - features.get('away_win_pct', 0.5)
        features['run_diff_diff'] = features.get('home_run_differential', 0) - features.get('away_run_differential', 0)
        features['recent_form_diff'] = features.get('home_recent_win_pct', 0.5) - features.get('away_recent_win_pct', 0.5)
        
        # Calcular porcentajes de home/away
        home_home_games = features.get('home_home_wins', 0) + features.get('home_home_losses', 0)
        features['home_home_pct'] = features.get('home_home_wins', 0) / max(home_home_games, 1)
        
        away_away_games = features.get('away_away_wins', 0) + features.get('away_away_losses', 0)
        features['away_away_pct'] = features.get('away_away_wins', 0) / max(away_away_games, 1)
        
        features['home_away_advantage'] = features['home_home_pct'] - features['away_away_pct']
        
        # Streak values
        home_streak_mult = 1 if features.get('home_streak_type', 'W') == 'W' else -1
        features['home_streak_value'] = features.get('home_streak', 0) * home_streak_mult
        
        away_streak_mult = 1 if features.get('away_streak_type', 'W') == 'W' else -1
        features['away_streak_value'] = features.get('away_streak', 0) * away_streak_mult
        
        features['streak_diff'] = features['home_streak_value'] - features['away_streak_value']
        
        # Runs per game
        home_games = features.get('home_wins', 0) + features.get('home_losses', 0)
        features['home_runs_per_game'] = features.get('home_runs_scored', 0) / max(home_games, 1)
        features['home_runs_allowed_per_game'] = features.get('home_runs_allowed', 0) / max(home_games, 1)
        features['home_run_diff'] = features['home_runs_per_game'] - features['home_runs_allowed_per_game']
        
        away_games = features.get('away_wins', 0) + features.get('away_losses', 0)
        features['away_runs_per_game'] = features.get('away_runs_scored', 0) / max(away_games, 1)
        features['away_runs_allowed_per_game'] = features.get('away_runs_allowed', 0) / max(away_games, 1)
        features['away_run_diff'] = features['away_runs_per_game'] - features['away_runs_allowed_per_game']
        
        # Last 10 stats (from recent record)
        features['home_last_10_pct'] = features.get('home_recent_win_pct', 0.5)
        features['away_last_10_pct'] = features.get('away_recent_win_pct', 0.5)
        features['home_last_10_wins'] = features.get('home_recent_wins', 5)
        features['away_last_10_wins'] = features.get('away_recent_wins', 5)
        
        # Season win pct (same as win_pct for current data)
        features['home_season_win_pct'] = features.get('home_win_pct', 0.5)
        features['away_season_win_pct'] = features.get('away_win_pct', 0.5)
        features['season_win_pct_diff'] = features['home_season_win_pct'] - features['away_season_win_pct']
        
        # ERA diff (lower is better, so away - home)
        features['era_diff'] = features.get('away_pitcher_era', 4.5) - features.get('home_pitcher_era', 4.5)
        
        # === INJURY REPORT ===
        if HAS_INJURY_MODULE:
            try:
                injury_fetcher = InjuryReportFetcher()
                home_injuries = injury_fetcher.get_team_injuries(game['home_team_id'])
                away_injuries = injury_fetcher.get_team_injuries(game['away_team_id'])
                
                injury_features = InjuryImpactCalculator.get_injury_features(home_injuries, away_injuries)
                features.update(injury_features)
            except Exception as e:
                # Valores por defecto si falla
                features['home_injury_score'] = 0.0
                features['away_injury_score'] = 0.0
                features['injury_score_diff'] = 0.0
                features['home_il_count'] = 0
                features['away_il_count'] = 0
        
        # === DÍAS DE DESCANSO Y BULLPEN ===
        if HAS_REST_MODULE:
            try:
                # Días de descanso del pitcher
                rest_calc = PitcherRestCalculator()
                home_pitcher_id = features.get('home_pitcher_id')
                away_pitcher_id = features.get('away_pitcher_id')
                
                rest_features = rest_calc.get_pitcher_rest_features(
                    home_pitcher_id, away_pitcher_id
                )
                features.update(rest_features)
                
                # Uso del bullpen
                bullpen_tracker = BullpenUsageTracker()
                bullpen_features = bullpen_tracker.get_bullpen_features(
                    game['home_team_id'], game['away_team_id']
                )
                features.update(bullpen_features)
                
                # Clima
                weather_features = WeatherFetcher.get_weather_features(game['home_team_id'])
                features.update(weather_features)
                
            except Exception as e:
                # Valores por defecto
                features['home_pitcher_rest_days'] = 4
                features['away_pitcher_rest_days'] = 4
                features['rest_days_diff'] = 0
                features['home_bullpen_fatigue'] = 0.3
                features['away_bullpen_fatigue'] = 0.3
        
        # === CONTEXTO DEL JUEGO (Umpire, Matchup, Bullpen ERA) ===
        if HAS_CONTEXT_MODULE:
            try:
                # Pitcher matchup (zurdo/diestro)
                matchup = PitcherMatchup()
                matchup_features = matchup.get_matchup_features(
                    features.get('home_pitcher_id'),
                    features.get('away_pitcher_id')
                )
                features.update(matchup_features)
                
                # Bullpen quality (ERA)
                bp_quality = BullpenQuality()
                bp_features = bp_quality.get_bullpen_features(
                    game['home_team_id'], game['away_team_id']
                )
                features.update(bp_features)
                
                # Day/Night
                day_night_features = DayNightAnalyzer.get_day_night_features(
                    is_day_game=game.get('day_night') == 'day'
                )
                features.update(day_night_features)
                
                # Umpire (solo si tenemos game_id)
                if game.get('game_id'):
                    ump = UmpireAnalyzer()
                    ump_features = ump.get_umpire_features(game['game_id'])
                    features.update(ump_features)
                    
            except Exception as e:
                pass
        
        return features


class HistoricalDataCollector:
    """Recolecta datos históricos para entrenamiento del modelo."""
    
    def __init__(self):
        self.fetcher = MLBDataFetcher()
        self.data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        os.makedirs(self.data_dir, exist_ok=True)
    
    def collect_season_data(self, season: int) -> pd.DataFrame:
        """Recolecta datos de una temporada completa."""
        cache_file = os.path.join(self.data_dir, f'season_{season}.csv')
        
        if os.path.exists(cache_file):
            return pd.read_csv(cache_file)
        
        # Recolectar datos de juegos finalizados
        games_data = []
        start_date = datetime(season, 3, 20)
        end_date = datetime(season, 10, 5)
        
        current_date = start_date
        while current_date <= end_date:
            date_str = current_date.strftime('%Y-%m-%d')
            games = self.fetcher.get_games_by_date(date_str)
            
            for game in games:
                if game['status'] == 'Final':
                    try:
                        features = self.fetcher.compile_game_features(game)
                        games_data.append(features)
                    except Exception as e:
                        print(f"Error processing game: {e}")
            
            current_date += timedelta(days=1)
            time.sleep(0.1)  # Rate limiting
        
        df = pd.DataFrame(games_data)
        df.to_csv(cache_file, index=False)
        return df
    
    def load_or_create_training_data(self, seasons: List[int] = None) -> pd.DataFrame:
        """Carga o crea datos de entrenamiento."""
        if seasons is None:
            current_year = datetime.now().year
            seasons = [current_year - 1, current_year - 2]
        
        all_data = []
        for season in seasons:
            try:
                df = self.collect_season_data(season)
                all_data.append(df)
            except Exception as e:
                print(f"Error collecting season {season}: {e}")
        
        if all_data:
            return pd.concat(all_data, ignore_index=True)
        return pd.DataFrame()
