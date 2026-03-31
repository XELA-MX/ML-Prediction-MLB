"""
Historical Data Module
Módulo para descargar y procesar datos históricos de la MLB para entrenamiento.
Usa pybaseball para obtener datos detallados de temporadas pasadas.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import json
import time
import requests

try:
    import pybaseball as pyb
    pyb.cache.enable()
    HAS_PYBASEBALL = True
except ImportError:
    HAS_PYBASEBALL = False

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count

try:
    from src.advanced_features import ParkFactors, WeatherData, RestDaysCalculator
    HAS_ADVANCED_FEATURES = True
except ImportError:
    HAS_ADVANCED_FEATURES = False

try:
    from src.calendar_features import CalendarFeatures, SeriesFeatures
    HAS_CALENDAR_FEATURES = True
except ImportError:
    HAS_CALENDAR_FEATURES = False

try:
    from src.injury_report import estimate_historical_injuries
    HAS_INJURY_MODULE = True
except ImportError:
    HAS_INJURY_MODULE = False

try:
    from src.pitcher_rest import WeatherFetcher
    HAS_WEATHER_MODULE = True
except ImportError:
    HAS_WEATHER_MODULE = False

try:
    from src.game_context import BullpenQuality
    HAS_CONTEXT_MODULE = True
except ImportError:
    HAS_CONTEXT_MODULE = False


class HistoricalDataManager:
    """Gestiona datos históricos de MLB para entrenamiento del modelo."""
    
    def __init__(self):
        self.data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        self.cache_dir = os.path.join(os.path.dirname(__file__), '..', 'cache')
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)
        
        self.base_url = "https://statsapi.mlb.com/api/v1"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        
        # Cache de equipos
        self._teams_cache = {}
        self._load_teams()
    
    def _load_teams(self):
        """Carga información de equipos."""
        cache_file = os.path.join(self.cache_dir, 'teams.json')
        
        if os.path.exists(cache_file):
            with open(cache_file, 'r') as f:
                self._teams_cache = json.load(f)
            return
        
        try:
            url = f"{self.base_url}/teams"
            response = self.session.get(url, params={'sportId': 1}, timeout=10)
            response.raise_for_status()
            
            for team in response.json().get('teams', []):
                self._teams_cache[team['id']] = {
                    'name': team['name'],
                    'abbreviation': team.get('abbreviation', ''),
                    'division': team.get('division', {}).get('name', ''),
                    'league': team.get('league', {}).get('name', '')
                }
            
            with open(cache_file, 'w') as f:
                json.dump(self._teams_cache, f)
        except Exception as e:
            print(f"Error loading teams: {e}")
    
    def get_season_games(self, season: int, game_type: str = 'R') -> pd.DataFrame:
        """
        Obtiene todos los juegos de una temporada.
        
        Args:
            season: Año de la temporada
            game_type: 'R' regular, 'P' playoffs, 'A' all-star
        """
        cache_file = os.path.join(self.data_dir, f'games_{season}.parquet')
        
        if os.path.exists(cache_file):
            print(f"Cargando juegos de {season} desde cache...")
            return pd.read_parquet(cache_file)
        
        print(f"Descargando juegos de la temporada {season}...")
        
        # Fechas de temporada regular
        if season >= 2020:
            start_date = f"{season}-03-25"
            end_date = f"{season}-10-05"
        else:
            start_date = f"{season}-03-20"
            end_date = f"{season}-10-01"
        
        url = f"{self.base_url}/schedule"
        params = {
            'sportId': 1,
            'startDate': start_date,
            'endDate': end_date,
            'gameType': game_type,
            'hydrate': 'team,decisions,probablePitcher'
        }
        
        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            games = []
            for date_data in data.get('dates', []):
                for game in date_data.get('games', []):
                    if game.get('status', {}).get('codedGameState') == 'F':
                        game_info = self._parse_historical_game(game, season)
                        if game_info:
                            games.append(game_info)
            
            df = pd.DataFrame(games)
            
            if not df.empty:
                df.to_parquet(cache_file, index=False)
                print(f"Guardados {len(df)} juegos de {season}")
            
            return df
            
        except Exception as e:
            print(f"Error fetching season {season}: {e}")
            return pd.DataFrame()
    
    def _parse_historical_game(self, game: Dict, season: int) -> Optional[Dict]:
        """Parsea un juego histórico para obtener características."""
        try:
            teams = game.get('teams', {})
            away = teams.get('away', {})
            home = teams.get('home', {})
            
            away_team = away.get('team', {})
            home_team = home.get('team', {})
            
            away_score = away.get('score', 0)
            home_score = home.get('score', 0)
            
            # Determinar ganador
            home_win = 1 if home_score > away_score else 0
            
            # Pitchers
            away_pitcher = away.get('probablePitcher', {})
            home_pitcher = home.get('probablePitcher', {})
            
            return {
                'game_id': game.get('gamePk'),
                'game_date': game.get('officialDate', game.get('gameDate', '')[:10]),
                'season': season,
                'away_team_id': away_team.get('id'),
                'away_team_name': away_team.get('name', ''),
                'home_team_id': home_team.get('id'),
                'home_team_name': home_team.get('name', ''),
                'away_score': away_score,
                'home_score': home_score,
                'home_win': home_win,
                'total_runs': away_score + home_score,
                'run_diff': home_score - away_score,
                'away_pitcher_id': away_pitcher.get('id'),
                'away_pitcher_name': away_pitcher.get('fullName', 'Unknown'),
                'home_pitcher_id': home_pitcher.get('id'),
                'home_pitcher_name': home_pitcher.get('fullName', 'Unknown'),
                'venue_id': game.get('venue', {}).get('id'),
                'venue_name': game.get('venue', {}).get('name', ''),
                'day_night': game.get('dayNight', 'night'),
                'double_header': game.get('doubleHeader', 'N'),
            }
        except Exception as e:
            return None
    
    def get_team_season_stats(self, season: int) -> pd.DataFrame:
        """Obtiene estadísticas de todos los equipos para una temporada."""
        cache_file = os.path.join(self.cache_dir, f'team_stats_{season}.parquet')
        
        if os.path.exists(cache_file):
            return pd.read_parquet(cache_file)
        
        print(f"Descargando estadísticas de equipos {season}...")
        
        all_stats = []
        
        # Obtener standings
        url = f"{self.base_url}/standings"
        params = {
            'leagueId': '103,104',
            'season': season,
            'standingsTypes': 'regularSeason',
            'hydrate': 'team'
        }
        
        try:
            response = self.session.get(url, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()
            
            for record in data.get('records', []):
                for team_record in record.get('teamRecords', []):
                    team = team_record.get('team', {})
                    
                    stats = {
                        'team_id': team.get('id'),
                        'team_name': team.get('name', ''),
                        'season': season,
                        'wins': team_record.get('wins', 0),
                        'losses': team_record.get('losses', 0),
                        'win_pct': float(team_record.get('winningPercentage', 0.5)),
                        'runs_scored': team_record.get('runsScored', 0),
                        'runs_allowed': team_record.get('runsAllowed', 0),
                        'run_diff': team_record.get('runDifferential', 0),
                        'games_back': self._parse_games_back(team_record.get('gamesBack', '0')),
                        'streak_number': team_record.get('streak', {}).get('streakNumber', 0),
                        'streak_type': team_record.get('streak', {}).get('streakType', 'W'),
                    }
                    
                    # Agregar splits si están disponibles
                    split_records = team_record.get('records', {}).get('splitRecords', [])
                    for split in split_records:
                        split_type = split.get('type', '').lower().replace(' ', '_')
                        if split_type:
                            stats[f'{split_type}_wins'] = split.get('wins', 0)
                            stats[f'{split_type}_losses'] = split.get('losses', 0)
                    
                    all_stats.append(stats)
            
            df = pd.DataFrame(all_stats)
            
            if not df.empty:
                df.to_parquet(cache_file, index=False)
            
            return df
            
        except Exception as e:
            print(f"Error fetching team stats: {e}")
            return pd.DataFrame()
    
    def _parse_games_back(self, gb: str) -> float:
        """Parsea games back a float."""
        if gb == '-' or gb == '':
            return 0.0
        try:
            return float(gb)
        except:
            return 0.0
    
    def get_pitcher_season_stats(self, season: int) -> pd.DataFrame:
        """Obtiene estadísticas de pitchers para una temporada usando pybaseball."""
        cache_file = os.path.join(self.cache_dir, f'pitcher_stats_{season}.parquet')
        
        if os.path.exists(cache_file):
            return pd.read_parquet(cache_file)
        
        print(f"Descargando estadísticas de pitchers {season}...")
        
        if HAS_PYBASEBALL:
            try:
                # Obtener estadísticas de pitchers
                pitching = pyb.pitching_stats(season, qual=1)
                
                # Seleccionar columnas relevantes
                cols_to_keep = [
                    'Name', 'Team', 'W', 'L', 'ERA', 'G', 'GS', 'IP', 'H', 'R', 'ER',
                    'HR', 'BB', 'SO', 'WHIP', 'K/9', 'BB/9', 'HR/9', 'AVG', 'FIP', 'xFIP',
                    'WAR', 'K%', 'BB%', 'K-BB%', 'BABIP', 'LOB%', 'GB%', 'FB%'
                ]
                
                available_cols = [c for c in cols_to_keep if c in pitching.columns]
                df = pitching[available_cols].copy()
                df['season'] = season
                
                # Limpiar nombres de columnas
                df.columns = [c.lower().replace('/', '_').replace('%', '_pct').replace('-', '_') 
                             for c in df.columns]
                
                df.to_parquet(cache_file, index=False)
                print(f"Guardadas estadísticas de {len(df)} pitchers")
                return df
                
            except Exception as e:
                print(f"Error con pybaseball: {e}")
        
        return pd.DataFrame()
    
    def get_batting_season_stats(self, season: int) -> pd.DataFrame:
        """Obtiene estadísticas de bateo para una temporada."""
        cache_file = os.path.join(self.cache_dir, f'batting_stats_{season}.parquet')
        
        if os.path.exists(cache_file):
            return pd.read_parquet(cache_file)
        
        print(f"Descargando estadísticas de bateo {season}...")
        
        if HAS_PYBASEBALL:
            try:
                batting = pyb.batting_stats(season, qual=1)
                
                cols_to_keep = [
                    'Name', 'Team', 'G', 'PA', 'AB', 'H', 'R', 'HR', 'RBI', 'SB',
                    'BB', 'SO', 'AVG', 'OBP', 'SLG', 'OPS', 'wOBA', 'wRC+', 'WAR',
                    'K%', 'BB%', 'ISO', 'BABIP', 'GB%', 'FB%', 'Hard%'
                ]
                
                available_cols = [c for c in cols_to_keep if c in batting.columns]
                df = batting[available_cols].copy()
                df['season'] = season
                
                df.columns = [c.lower().replace('/', '_').replace('%', '_pct').replace('-', '_').replace('+', '_plus') 
                             for c in df.columns]
                
                df.to_parquet(cache_file, index=False)
                print(f"Guardadas estadísticas de {len(df)} bateadores")
                return df
                
            except Exception as e:
                print(f"Error con pybaseball batting: {e}")
        
        return pd.DataFrame()
    
    def _process_season(self, season: int) -> pd.DataFrame:
        """Procesa una temporada individual (para paralelización)."""
        print(f"[Thread] Procesando temporada {season}...")
        
        # Obtener juegos
        games_df = self.get_season_games(season)
        if games_df.empty:
            return pd.DataFrame()
        
        # Obtener estadísticas de equipos
        team_stats = self.get_team_season_stats(season)
        
        # Ordenar por fecha
        games_df['game_date'] = pd.to_datetime(games_df['game_date'])
        games_df = games_df.sort_values('game_date')
        
        # Calcular características rolling para cada juego
        games_with_features = self._add_rolling_features(games_df, team_stats)
        
        print(f"[Thread] Temporada {season} completada: {len(games_with_features)} juegos")
        return games_with_features
    
    def build_training_dataset(self, seasons: List[int] = None, 
                               min_games_for_stats: int = 20,
                               parallel: bool = True) -> pd.DataFrame:
        """
        Construye el dataset completo de entrenamiento.
        
        Args:
            seasons: Lista de temporadas a incluir
            min_games_for_stats: Mínimo de juegos para calcular estadísticas rolling
            parallel: Si True, procesa temporadas en paralelo
        """
        if seasons is None:
            current_year = datetime.now().year
            seasons = list(range(current_year - 3, current_year))
        
        cache_file = os.path.join(self.data_dir, f'training_data_{"_".join(map(str, seasons))}.parquet')
        
        if os.path.exists(cache_file):
            print("Cargando dataset de entrenamiento desde cache...")
            return pd.read_parquet(cache_file)
        
        print(f"Construyendo dataset de entrenamiento para temporadas: {seasons}")
        
        all_games = []
        
        if parallel and len(seasons) > 1:
            # Procesamiento paralelo de temporadas
            n_workers = min(len(seasons), cpu_count())
            print(f"Procesamiento paralelo con {n_workers} workers...")
            
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                # Enviar todas las temporadas a procesar
                future_to_season = {
                    executor.submit(self._process_season, season): season 
                    for season in seasons
                }
                
                # Recoger resultados conforme terminan
                for future in as_completed(future_to_season):
                    season = future_to_season[future]
                    try:
                        result = future.result()
                        if not result.empty:
                            all_games.append(result)
                            print(f"Temporada {season} agregada al dataset")
                    except Exception as e:
                        print(f"Error en temporada {season}: {e}")
        else:
            # Procesamiento secuencial
            for season in seasons:
                print(f"\n=== Procesando temporada {season} ===")
                result = self._process_season(season)
                if not result.empty:
                    all_games.append(result)
        
        if not all_games:
            return pd.DataFrame()
        
        # Combinar todos los datos
        df = pd.concat(all_games, ignore_index=True)
        
        # Ordenar por fecha (importante después de paralelización)
        if 'game_date' in df.columns:
            df = df.sort_values('game_date')
        
        # Eliminar filas con muchos valores nulos
        df = df.dropna(thresh=len(df.columns) * 0.5)
        
        print(f"\nDataset final: {len(df)} juegos con {len(df.columns)} características")
        
        df.to_parquet(cache_file, index=False)
        
        return df
    
    def _add_rolling_features(self, games_df: pd.DataFrame, 
                              team_stats: pd.DataFrame) -> pd.DataFrame:
        """Agrega características rolling a cada juego."""
        
        # Crear diccionarios de estadísticas de equipo
        team_stats_dict = {}
        if not team_stats.empty:
            for _, row in team_stats.iterrows():
                team_stats_dict[row['team_id']] = row.to_dict()
        
        # Tracking de estadísticas por equipo
        team_records = {}  # {team_id: {'wins': 0, 'losses': 0, 'runs_scored': [], ...}}
        
        features_list = []
        
        for idx, game in games_df.iterrows():
            away_id = game['away_team_id']
            home_id = game['home_team_id']
            
            # Inicializar equipos si es necesario
            for team_id in [away_id, home_id]:
                if team_id not in team_records:
                    team_records[team_id] = {
                        'wins': 0, 'losses': 0,
                        'runs_scored': [], 'runs_allowed': [],
                        'home_wins': 0, 'home_losses': 0,
                        'away_wins': 0, 'away_losses': 0,
                        'last_10_results': [],
                        'streak': 0, 'streak_type': 'W'
                    }
            
            # Calcular características ANTES del juego
            features = self._calculate_pre_game_features(
                game, team_records, team_stats_dict
            )
            
            features_list.append(features)
            
            # Actualizar registros DESPUÉS del juego
            self._update_team_records(game, team_records)
        
        # Crear DataFrame con características
        features_df = pd.DataFrame(features_list)
        
        # Combinar con datos originales
        result = pd.concat([games_df.reset_index(drop=True), features_df], axis=1)
        
        return result
    
    def _calculate_pre_game_features(self, game: Dict, team_records: Dict, 
                                     team_stats_dict: Dict) -> Dict:
        """Calcula características del juego antes de que ocurra."""
        away_id = game['away_team_id']
        home_id = game['home_team_id']
        
        away_rec = team_records.get(away_id, {})
        home_rec = team_records.get(home_id, {})
        
        away_season = team_stats_dict.get(away_id, {})
        home_season = team_stats_dict.get(home_id, {})
        
        features = {}
        
        # --- Estadísticas del equipo visitante ---
        away_games = away_rec.get('wins', 0) + away_rec.get('losses', 0)
        features['away_wins'] = away_rec.get('wins', 0)
        features['away_losses'] = away_rec.get('losses', 0)
        features['away_win_pct'] = away_rec['wins'] / max(away_games, 1)
        
        away_rs = away_rec.get('runs_scored', [])
        away_ra = away_rec.get('runs_allowed', [])
        features['away_runs_per_game'] = np.mean(away_rs[-30:]) if away_rs else 4.5
        features['away_runs_allowed_per_game'] = np.mean(away_ra[-30:]) if away_ra else 4.5
        features['away_run_diff'] = features['away_runs_per_game'] - features['away_runs_allowed_per_game']
        
        # Récord reciente (últimos 10)
        away_last10 = away_rec.get('last_10_results', [])
        features['away_last_10_wins'] = sum(away_last10[-10:]) if away_last10 else 5
        features['away_last_10_pct'] = features['away_last_10_wins'] / 10
        
        # Récord como visitante
        away_away_games = away_rec.get('away_wins', 0) + away_rec.get('away_losses', 0)
        features['away_away_wins'] = away_rec.get('away_wins', 0)
        features['away_away_losses'] = away_rec.get('away_losses', 0)
        features['away_away_pct'] = away_rec['away_wins'] / max(away_away_games, 1)
        
        # Racha
        features['away_streak'] = away_rec.get('streak', 0)
        features['away_streak_positive'] = 1 if away_rec.get('streak_type', 'W') == 'W' else -1
        features['away_streak_value'] = features['away_streak'] * features['away_streak_positive']
        
        # --- Estadísticas del equipo local ---
        home_games = home_rec.get('wins', 0) + home_rec.get('losses', 0)
        features['home_wins'] = home_rec.get('wins', 0)
        features['home_losses'] = home_rec.get('losses', 0)
        features['home_win_pct'] = home_rec['wins'] / max(home_games, 1)
        
        home_rs = home_rec.get('runs_scored', [])
        home_ra = home_rec.get('runs_allowed', [])
        features['home_runs_per_game'] = np.mean(home_rs[-30:]) if home_rs else 4.5
        features['home_runs_allowed_per_game'] = np.mean(home_ra[-30:]) if home_ra else 4.5
        features['home_run_diff'] = features['home_runs_per_game'] - features['home_runs_allowed_per_game']
        
        # Récord reciente
        home_last10 = home_rec.get('last_10_results', [])
        features['home_last_10_wins'] = sum(home_last10[-10:]) if home_last10 else 5
        features['home_last_10_pct'] = features['home_last_10_wins'] / 10
        
        # Récord como local
        home_home_games = home_rec.get('home_wins', 0) + home_rec.get('home_losses', 0)
        features['home_home_wins'] = home_rec.get('home_wins', 0)
        features['home_home_losses'] = home_rec.get('home_losses', 0)
        features['home_home_pct'] = home_rec['home_wins'] / max(home_home_games, 1)
        
        # Racha
        features['home_streak'] = home_rec.get('streak', 0)
        features['home_streak_positive'] = 1 if home_rec.get('streak_type', 'W') == 'W' else -1
        features['home_streak_value'] = features['home_streak'] * features['home_streak_positive']
        
        # --- Características derivadas ---
        features['win_pct_diff'] = features['home_win_pct'] - features['away_win_pct']
        features['run_diff_diff'] = features['home_run_diff'] - features['away_run_diff']
        features['recent_form_diff'] = features['home_last_10_pct'] - features['away_last_10_pct']
        features['home_away_advantage'] = features['home_home_pct'] - features['away_away_pct']
        features['streak_diff'] = features['home_streak_value'] - features['away_streak_value']
        
        # Estadísticas de temporada (si están disponibles)
        features['away_season_win_pct'] = away_season.get('win_pct', 0.5)
        features['home_season_win_pct'] = home_season.get('win_pct', 0.5)
        features['season_win_pct_diff'] = features['home_season_win_pct'] - features['away_season_win_pct']
        
        # === CARACTERÍSTICAS AVANZADAS ===
        if HAS_ADVANCED_FEATURES:
            # Park Factors
            park = ParkFactors.get_all_factors(home_id)
            features['park_runs_factor'] = park.get('runs', 1.0)
            features['park_hr_factor'] = park.get('hr', 1.0)
            features['park_hits_factor'] = park.get('hits', 1.0)
            
            # Es estadio con domo
            features['is_dome'] = 1 if WeatherData.is_dome_stadium(home_id) else 0
            
            # Distancia de viaje del visitante
            travel_distance = RestDaysCalculator.calculate_travel_distance(away_id, home_id)
            features['travel_distance'] = travel_distance
            features['travel_fatigue'] = RestDaysCalculator.get_travel_fatigue_factor(travel_distance)
        
        # Pythagorean Expectation (predictor de win%)
        home_rs = features['home_runs_per_game']
        home_ra = features['home_runs_allowed_per_game']
        away_rs = features['away_runs_per_game']
        away_ra = features['away_runs_allowed_per_game']
        
        # Pythagorean con exponente 1.83
        if home_rs + home_ra > 0:
            features['home_pythag'] = (home_rs ** 1.83) / ((home_rs ** 1.83) + (home_ra ** 1.83) + 0.001)
        else:
            features['home_pythag'] = 0.5
            
        if away_rs + away_ra > 0:
            features['away_pythag'] = (away_rs ** 1.83) / ((away_rs ** 1.83) + (away_ra ** 1.83) + 0.001)
        else:
            features['away_pythag'] = 0.5
        
        features['pythag_diff'] = features['home_pythag'] - features['away_pythag']
        
        # Momentum score (combinación de racha y forma reciente)
        features['home_momentum'] = (features['home_streak_value'] * 0.3 + 
                                    features['home_last_10_pct'] * 10 * 0.7)
        features['away_momentum'] = (features['away_streak_value'] * 0.3 + 
                                    features['away_last_10_pct'] * 10 * 0.7)
        features['momentum_diff'] = features['home_momentum'] - features['away_momentum']
        
        # Home/Away boost (diferencia entre rendimiento home/away y general)
        features['home_home_boost'] = features['home_home_pct'] - features['home_win_pct']
        features['away_away_boost'] = features['away_away_pct'] - features['away_win_pct']
        
        # Run scoring consistency (desviación estándar de carreras)
        home_rs_list = home_rec.get('runs_scored', [])
        away_rs_list = away_rec.get('runs_scored', [])
        
        if len(home_rs_list) >= 5:
            features['home_runs_std'] = np.std(home_rs_list[-10:])
        else:
            features['home_runs_std'] = 2.0
            
        if len(away_rs_list) >= 5:
            features['away_runs_std'] = np.std(away_rs_list[-10:])
        else:
            features['away_runs_std'] = 2.0
        
        # Clutch factor: rendimiento en últimos 5 juegos vs últimos 10
        if len(home_last10) >= 10:
            last_5_pct = sum(home_last10[-5:]) / 5
            last_10_pct = sum(home_last10[-10:]) / 10
            features['home_clutch'] = last_5_pct - last_10_pct
        else:
            features['home_clutch'] = 0
            
        if len(away_last10) >= 10:
            last_5_pct = sum(away_last10[-5:]) / 5
            last_10_pct = sum(away_last10[-10:]) / 10
            features['away_clutch'] = last_5_pct - last_10_pct
        else:
            features['away_clutch'] = 0
        
        features['clutch_diff'] = features['home_clutch'] - features['away_clutch']
        
        # === CARACTERÍSTICAS DE CALENDARIO ===
        if HAS_CALENDAR_FEATURES:
            game_date = game.get('game_date', '')
            cal_features = CalendarFeatures.extract_calendar_features(game_date)
            features.update(cal_features)
        
        # === CARACTERÍSTICAS DE LESIONES ===
        if HAS_INJURY_MODULE:
            # Para datos históricos, estimamos lesiones basadas en promedio
            home_games_played = features['home_wins'] + features['home_losses']
            away_games_played = features['away_wins'] + features['away_losses']
            
            season = game.get('season', datetime.now().year)
            
            home_injuries = estimate_historical_injuries(home_id, season, home_games_played)
            away_injuries = estimate_historical_injuries(away_id, season, away_games_played)
            
            features['home_injury_score'] = home_injuries['injury_impact_score']
            features['away_injury_score'] = away_injuries['injury_impact_score']
            features['injury_score_diff'] = away_injuries['injury_impact_score'] - home_injuries['injury_impact_score']
            features['home_il_count'] = home_injuries['total_injured']
            features['away_il_count'] = away_injuries['total_injured']
            features['il_count_diff'] = away_injuries['total_injured'] - home_injuries['total_injured']
        
        # === DÍAS DE DESCANSO DEL PITCHER (estimado para históricos) ===
        # Para datos históricos, usamos valores promedio ya que no tenemos
        # el historial exacto de cada pitcher
        features['home_pitcher_rest_days'] = 4  # Descanso normal
        features['away_pitcher_rest_days'] = 4
        features['rest_days_diff'] = 0
        features['home_rest_impact'] = 1.0
        features['away_rest_impact'] = 1.0
        features['rest_impact_diff'] = 0.0
        
        # === BULLPEN FATIGUE (estimado basado en juegos recientes) ===
        # Aproximar fatiga basada en si hubo juegos en días consecutivos
        features['home_bullpen_fatigue'] = 0.3  # Promedio
        features['away_bullpen_fatigue'] = 0.3
        features['bullpen_fatigue_diff'] = 0.0
        
        # === CLIMA ===
        if HAS_WEATHER_MODULE:
            game_date = game.get('game_date', '')
            weather_features = WeatherFetcher.get_weather_features(home_id, game_date)
            features.update(weather_features)
        
        # === BULLPEN QUALITY ===
        if HAS_CONTEXT_MODULE:
            try:
                bp_quality = BullpenQuality()
                season = game.get('season', datetime.now().year)
                
                home_bp = bp_quality.get_team_bullpen_stats(home_id, season)
                away_bp = bp_quality.get_team_bullpen_stats(away_id, season)
                
                features['home_bullpen_era'] = home_bp['bullpen_era']
                features['away_bullpen_era'] = away_bp['bullpen_era']
                features['bullpen_era_diff'] = away_bp['bullpen_era'] - home_bp['bullpen_era']
                features['home_bullpen_quality'] = home_bp['bullpen_quality_score']
                features['away_bullpen_quality'] = away_bp['bullpen_quality_score']
                features['bullpen_quality_diff'] = home_bp['bullpen_quality_score'] - away_bp['bullpen_quality_score']
            except:
                features['home_bullpen_era'] = 4.0
                features['away_bullpen_era'] = 4.0
                features['bullpen_era_diff'] = 0.0
                features['bullpen_quality_diff'] = 0.0
        
        # === DAY/NIGHT (estimado para históricos) ===
        # Aproximadamente 30% de juegos son de día
        features['is_day_game'] = 0
        features['is_night_game'] = 1
        
        return features
    
    def _update_team_records(self, game: Dict, team_records: Dict):
        """Actualiza los registros de equipos después de un juego."""
        away_id = game['away_team_id']
        home_id = game['home_team_id']
        home_win = game['home_win']
        
        # Actualizar equipo local
        home_rec = team_records[home_id]
        if home_win:
            home_rec['wins'] += 1
            home_rec['home_wins'] += 1
            home_rec['last_10_results'].append(1)
            if home_rec['streak_type'] == 'W':
                home_rec['streak'] += 1
            else:
                home_rec['streak'] = 1
                home_rec['streak_type'] = 'W'
        else:
            home_rec['losses'] += 1
            home_rec['home_losses'] += 1
            home_rec['last_10_results'].append(0)
            if home_rec['streak_type'] == 'L':
                home_rec['streak'] += 1
            else:
                home_rec['streak'] = 1
                home_rec['streak_type'] = 'L'
        
        home_rec['runs_scored'].append(game['home_score'])
        home_rec['runs_allowed'].append(game['away_score'])
        
        # Actualizar equipo visitante
        away_rec = team_records[away_id]
        if not home_win:
            away_rec['wins'] += 1
            away_rec['away_wins'] += 1
            away_rec['last_10_results'].append(1)
            if away_rec['streak_type'] == 'W':
                away_rec['streak'] += 1
            else:
                away_rec['streak'] = 1
                away_rec['streak_type'] = 'W'
        else:
            away_rec['losses'] += 1
            away_rec['away_losses'] += 1
            away_rec['last_10_results'].append(0)
            if away_rec['streak_type'] == 'L':
                away_rec['streak'] += 1
            else:
                away_rec['streak'] = 1
                away_rec['streak_type'] = 'L'
        
        away_rec['runs_scored'].append(game['away_score'])
        away_rec['runs_allowed'].append(game['home_score'])
    
    def get_data_summary(self) -> Dict:
        """Retorna un resumen de los datos disponibles."""
        summary = {
            'data_dir': self.data_dir,
            'cache_dir': self.cache_dir,
            'seasons_available': [],
            'total_games': 0,
            'files': []
        }
        
        # Buscar archivos de datos
        for f in os.listdir(self.data_dir):
            if f.endswith('.parquet') or f.endswith('.csv'):
                filepath = os.path.join(self.data_dir, f)
                size = os.path.getsize(filepath) / 1024  # KB
                summary['files'].append({'name': f, 'size_kb': round(size, 1)})
                
                if 'games_' in f:
                    try:
                        year = int(f.split('_')[1].split('.')[0])
                        summary['seasons_available'].append(year)
                    except:
                        pass
        
        summary['seasons_available'] = sorted(summary['seasons_available'])
        
        return summary
