"""
Advanced Features Module
Características avanzadas para mejorar predicciones MLB.
Incluye: Park Factors, Bullpen Stats, Splits, Rest Days, Weather, etc.
"""

import os
import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from functools import lru_cache

try:
    import pybaseball as pyb
    pyb.cache.enable()
    HAS_PYBASEBALL = True
except ImportError:
    HAS_PYBASEBALL = False


class ParkFactors:
    """Park factors para cada estadio de MLB."""
    
    # Park factors 2024 (1.0 = neutral, >1 = hitter friendly, <1 = pitcher friendly)
    # Fuente: FanGraphs/Baseball Reference
    PARK_FACTORS = {
        # Team ID: {'runs': factor, 'hr': factor, 'hits': factor}
        108: {'runs': 0.96, 'hr': 0.85, 'hits': 0.98, 'name': 'Los Angeles Angels'},
        109: {'runs': 1.05, 'hr': 1.15, 'hits': 1.02, 'name': 'Arizona Diamondbacks'},
        110: {'runs': 0.98, 'hr': 0.92, 'hits': 0.99, 'name': 'Baltimore Orioles'},
        111: {'runs': 1.02, 'hr': 1.08, 'hits': 1.00, 'name': 'Boston Red Sox'},
        112: {'runs': 1.05, 'hr': 1.12, 'hits': 1.03, 'name': 'Chicago Cubs'},
        113: {'runs': 1.02, 'hr': 1.05, 'hits': 1.01, 'name': 'Cincinnati Reds'},
        114: {'runs': 0.97, 'hr': 0.90, 'hits': 0.98, 'name': 'Cleveland Guardians'},
        115: {'runs': 1.15, 'hr': 1.25, 'hits': 1.08, 'name': 'Colorado Rockies'},  # Coors Field
        116: {'runs': 0.98, 'hr': 0.95, 'hits': 0.99, 'name': 'Detroit Tigers'},
        117: {'runs': 0.95, 'hr': 0.88, 'hits': 0.97, 'name': 'Houston Astros'},
        118: {'runs': 1.00, 'hr': 1.02, 'hits': 1.00, 'name': 'Kansas City Royals'},
        119: {'runs': 1.03, 'hr': 1.10, 'hits': 1.01, 'name': 'Los Angeles Dodgers'},
        120: {'runs': 0.95, 'hr': 0.82, 'hits': 0.97, 'name': 'Washington Nationals'},
        121: {'runs': 1.02, 'hr': 1.05, 'hits': 1.01, 'name': 'New York Mets'},
        133: {'runs': 0.96, 'hr': 0.90, 'hits': 0.98, 'name': 'Oakland Athletics'},
        134: {'runs': 0.98, 'hr': 0.95, 'hits': 0.99, 'name': 'Pittsburgh Pirates'},
        135: {'runs': 0.97, 'hr': 0.92, 'hits': 0.98, 'name': 'San Diego Padres'},
        136: {'runs': 0.92, 'hr': 0.78, 'hits': 0.95, 'name': 'Seattle Mariners'},
        137: {'runs': 0.93, 'hr': 0.80, 'hits': 0.96, 'name': 'San Francisco Giants'},
        138: {'runs': 1.00, 'hr': 1.00, 'hits': 1.00, 'name': 'St. Louis Cardinals'},
        139: {'runs': 0.95, 'hr': 0.88, 'hits': 0.97, 'name': 'Tampa Bay Rays'},
        140: {'runs': 1.05, 'hr': 1.15, 'hits': 1.02, 'name': 'Texas Rangers'},
        141: {'runs': 1.00, 'hr': 1.02, 'hits': 1.00, 'name': 'Toronto Blue Jays'},
        142: {'runs': 1.02, 'hr': 1.05, 'hits': 1.01, 'name': 'Minnesota Twins'},
        143: {'runs': 1.03, 'hr': 1.08, 'hits': 1.01, 'name': 'Philadelphia Phillies'},
        144: {'runs': 1.02, 'hr': 1.05, 'hits': 1.01, 'name': 'Atlanta Braves'},
        145: {'runs': 1.08, 'hr': 1.18, 'hits': 1.04, 'name': 'Chicago White Sox'},
        146: {'runs': 0.98, 'hr': 0.95, 'hits': 0.99, 'name': 'Miami Marlins'},
        147: {'runs': 1.05, 'hr': 1.12, 'hits': 1.02, 'name': 'New York Yankees'},
        158: {'runs': 1.00, 'hr': 1.02, 'hits': 1.00, 'name': 'Milwaukee Brewers'},
    }
    
    @classmethod
    def get_park_factor(cls, team_id: int, factor_type: str = 'runs') -> float:
        """Obtiene el park factor para un equipo."""
        if team_id in cls.PARK_FACTORS:
            return cls.PARK_FACTORS[team_id].get(factor_type, 1.0)
        return 1.0
    
    @classmethod
    def get_all_factors(cls, team_id: int) -> Dict:
        """Obtiene todos los park factors para un equipo."""
        return cls.PARK_FACTORS.get(team_id, {'runs': 1.0, 'hr': 1.0, 'hits': 1.0})


class AdvancedStatsCollector:
    """Recolecta estadísticas avanzadas de pitchers y bateadores."""
    
    def __init__(self):
        self.cache_dir = os.path.join(os.path.dirname(__file__), '..', 'cache')
        os.makedirs(self.cache_dir, exist_ok=True)
        self.base_url = "https://statsapi.mlb.com/api/v1"
        self.session = requests.Session()
        
        # Cache en memoria
        self._pitcher_advanced_cache = {}
        self._team_batting_cache = {}
        self._bullpen_cache = {}
    
    def get_pitcher_advanced_stats(self, pitcher_id: int, season: int = None) -> Dict:
        """
        Obtiene estadísticas avanzadas del pitcher.
        Incluye: FIP, xFIP, SIERA, K-BB%, GB%, etc.
        """
        if pitcher_id is None:
            return self._default_pitcher_advanced()
        
        if season is None:
            season = datetime.now().year
        
        cache_key = f"{pitcher_id}_{season}"
        if cache_key in self._pitcher_advanced_cache:
            return self._pitcher_advanced_cache[cache_key]
        
        stats = self._default_pitcher_advanced()
        
        # Intentar obtener de pybaseball
        if HAS_PYBASEBALL:
            try:
                # Buscar estadísticas del pitcher en FanGraphs
                pitching = pyb.pitching_stats(season, qual=1)
                
                if not pitching.empty:
                    # Buscar por nombre aproximado (pybaseball no usa IDs de MLB)
                    # Por ahora usamos estadísticas de liga
                    league_avg = {
                        'fip': pitching['FIP'].mean() if 'FIP' in pitching.columns else 4.00,
                        'xfip': pitching['xFIP'].mean() if 'xFIP' in pitching.columns else 4.00,
                        'siera': pitching['SIERA'].mean() if 'SIERA' in pitching.columns else 4.00,
                        'k_pct': pitching['K%'].mean() if 'K%' in pitching.columns else 22.0,
                        'bb_pct': pitching['BB%'].mean() if 'BB%' in pitching.columns else 8.0,
                        'gb_pct': pitching['GB%'].mean() if 'GB%' in pitching.columns else 43.0,
                    }
                    
                    # Usar promedios como base y ajustar con datos de MLB API
                    stats.update(league_avg)
            except Exception as e:
                pass
        
        # Obtener datos básicos de MLB API
        try:
            url = f"{self.base_url}/people/{pitcher_id}/stats"
            params = {'stats': 'season', 'season': season, 'group': 'pitching'}
            response = self.session.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                for stat_group in data.get('stats', []):
                    for split in stat_group.get('splits', []):
                        s = split.get('stat', {})
                        
                        # Calcular FIP aproximado
                        hr = float(s.get('homeRuns', 0))
                        bb = float(s.get('baseOnBalls', 0))
                        hbp = float(s.get('hitByPitch', 0))
                        k = float(s.get('strikeOuts', 0))
                        ip = float(s.get('inningsPitched', 0.1))
                        
                        if ip > 0:
                            # FIP = ((13*HR)+(3*(BB+HBP))-(2*K))/IP + constant
                            fip_constant = 3.10  # Varía por año
                            stats['fip'] = ((13*hr) + (3*(bb+hbp)) - (2*k)) / ip + fip_constant
                            stats['k_pct'] = (k / (ip * 4.3)) * 100  # Aproximado
                            stats['bb_pct'] = (bb / (ip * 4.3)) * 100
                            stats['k_bb_pct'] = stats['k_pct'] - stats['bb_pct']
                        
                        stats['era'] = float(s.get('era', 4.50))
                        stats['whip'] = float(s.get('whip', 1.30))
                        stats['avg_against'] = float(s.get('avg', 0.250))
                        stats['ops_against'] = float(s.get('ops', 0.720))
                        
                        # Ground ball rate (si disponible)
                        go = float(s.get('groundOuts', 0))
                        ao = float(s.get('airOuts', 0))
                        if go + ao > 0:
                            stats['gb_pct'] = (go / (go + ao)) * 100
                        
                        break
        except Exception as e:
            pass
        
        self._pitcher_advanced_cache[cache_key] = stats
        return stats
    
    def _default_pitcher_advanced(self) -> Dict:
        """Estadísticas avanzadas por defecto."""
        return {
            'fip': 4.20,
            'xfip': 4.20,
            'siera': 4.20,
            'era': 4.50,
            'whip': 1.30,
            'k_pct': 22.0,
            'bb_pct': 8.0,
            'k_bb_pct': 14.0,
            'gb_pct': 43.0,
            'fb_pct': 35.0,
            'hr_fb_pct': 12.0,
            'avg_against': 0.250,
            'ops_against': 0.720,
            'babip': 0.295,
            'lob_pct': 72.0,
        }
    
    def get_team_batting_advanced(self, team_id: int, season: int = None) -> Dict:
        """
        Obtiene estadísticas avanzadas de bateo del equipo.
        Incluye: wOBA, wRC+, ISO, Hard%, K%, BB%, etc.
        """
        if season is None:
            season = datetime.now().year
        
        cache_key = f"{team_id}_{season}"
        if cache_key in self._team_batting_cache:
            return self._team_batting_cache[cache_key]
        
        stats = self._default_batting_advanced()
        
        try:
            url = f"{self.base_url}/teams/{team_id}/stats"
            params = {'stats': 'season', 'season': season, 'group': 'hitting'}
            response = self.session.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                for stat_group in data.get('stats', []):
                    for split in stat_group.get('splits', []):
                        s = split.get('stat', {})
                        
                        stats['avg'] = float(s.get('avg', 0.250))
                        stats['obp'] = float(s.get('obp', 0.320))
                        stats['slg'] = float(s.get('slg', 0.400))
                        stats['ops'] = float(s.get('ops', 0.720))
                        
                        # Calcular ISO (Isolated Power)
                        stats['iso'] = stats['slg'] - stats['avg']
                        
                        # Calcular wOBA aproximado
                        # wOBA = (0.69×BB + 0.72×HBP + 0.89×1B + 1.27×2B + 1.62×3B + 2.10×HR) / PA
                        bb = float(s.get('baseOnBalls', 0))
                        hbp = float(s.get('hitByPitch', 0))
                        h = float(s.get('hits', 0))
                        doubles = float(s.get('doubles', 0))
                        triples = float(s.get('triples', 0))
                        hr = float(s.get('homeRuns', 0))
                        pa = float(s.get('plateAppearances', 1))
                        singles = h - doubles - triples - hr
                        
                        if pa > 0:
                            stats['woba'] = (0.69*bb + 0.72*hbp + 0.89*singles + 
                                           1.27*doubles + 1.62*triples + 2.10*hr) / pa
                        
                        # K% y BB%
                        so = float(s.get('strikeOuts', 0))
                        ab = float(s.get('atBats', 1))
                        if pa > 0:
                            stats['k_pct'] = (so / pa) * 100
                            stats['bb_pct'] = (bb / pa) * 100
                        
                        # Runs per game
                        games = float(s.get('gamesPlayed', 1))
                        runs = float(s.get('runs', 0))
                        stats['runs_per_game'] = runs / games if games > 0 else 4.5
                        
                        break
        except Exception as e:
            pass
        
        self._team_batting_cache[cache_key] = stats
        return stats
    
    def _default_batting_advanced(self) -> Dict:
        """Estadísticas de bateo avanzadas por defecto."""
        return {
            'avg': 0.250,
            'obp': 0.320,
            'slg': 0.400,
            'ops': 0.720,
            'iso': 0.150,
            'woba': 0.315,
            'wrc_plus': 100,
            'k_pct': 22.0,
            'bb_pct': 8.5,
            'babip': 0.295,
            'runs_per_game': 4.5,
            'hard_pct': 35.0,
        }
    
    def get_bullpen_stats(self, team_id: int, season: int = None) -> Dict:
        """
        Obtiene estadísticas del bullpen del equipo.
        """
        if season is None:
            season = datetime.now().year
        
        cache_key = f"bullpen_{team_id}_{season}"
        if cache_key in self._bullpen_cache:
            return self._bullpen_cache[cache_key]
        
        stats = {
            'bullpen_era': 4.00,
            'bullpen_whip': 1.30,
            'bullpen_k_per_9': 9.0,
            'bullpen_bb_per_9': 3.5,
            'bullpen_hr_per_9': 1.1,
            'save_pct': 65.0,
            'holds': 0,
            'blown_saves': 0,
        }
        
        try:
            # Obtener roster de pitchers
            url = f"{self.base_url}/teams/{team_id}/roster"
            params = {'rosterType': 'active', 'season': season}
            response = self.session.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                
                relievers_era = []
                relievers_whip = []
                
                for player in data.get('roster', []):
                    if player.get('position', {}).get('code') == '1':  # Pitcher
                        person = player.get('person', {})
                        pitcher_id = person.get('id')
                        
                        # Obtener stats del pitcher
                        p_url = f"{self.base_url}/people/{pitcher_id}/stats"
                        p_params = {'stats': 'season', 'season': season, 'group': 'pitching'}
                        p_response = self.session.get(p_url, params=p_params, timeout=5)
                        
                        if p_response.status_code == 200:
                            p_data = p_response.json()
                            for sg in p_data.get('stats', []):
                                for split in sg.get('splits', []):
                                    s = split.get('stat', {})
                                    gs = int(s.get('gamesStarted', 0))
                                    g = int(s.get('gamesPlayed', 0))
                                    
                                    # Si tiene más apariciones que aperturas, es reliever
                                    if g > gs and g - gs > 5:
                                        era = float(s.get('era', 0))
                                        whip = float(s.get('whip', 0))
                                        if era > 0:
                                            relievers_era.append(era)
                                        if whip > 0:
                                            relievers_whip.append(whip)
                                        
                                        stats['holds'] += int(s.get('holds', 0))
                                        stats['blown_saves'] += int(s.get('blownSaves', 0))
                
                if relievers_era:
                    stats['bullpen_era'] = np.mean(relievers_era)
                if relievers_whip:
                    stats['bullpen_whip'] = np.mean(relievers_whip)
                    
        except Exception as e:
            pass
        
        self._bullpen_cache[cache_key] = stats
        return stats


class RestDaysCalculator:
    """Calcula días de descanso y fatiga de viaje."""
    
    # Ubicaciones de estadios (lat, lon) para calcular distancias
    STADIUM_LOCATIONS = {
        108: (33.8003, -117.8827),   # Angels - Anaheim
        109: (33.4453, -112.0667),   # Diamondbacks - Phoenix
        110: (39.2838, -76.6218),    # Orioles - Baltimore
        111: (42.3467, -71.0972),    # Red Sox - Boston
        112: (41.9484, -87.6553),    # Cubs - Chicago
        113: (39.0975, -84.5069),    # Reds - Cincinnati
        114: (41.4962, -81.6852),    # Guardians - Cleveland
        115: (39.7559, -104.9942),   # Rockies - Denver
        116: (42.3390, -83.0485),    # Tigers - Detroit
        117: (29.7573, -95.3555),    # Astros - Houston
        118: (39.0517, -94.4803),    # Royals - Kansas City
        119: (34.0739, -118.2400),   # Dodgers - Los Angeles
        120: (38.8730, -77.0074),    # Nationals - Washington
        121: (40.7571, -73.8458),    # Mets - New York
        133: (37.7516, -122.2005),   # Athletics - Oakland
        134: (40.4468, -80.0057),    # Pirates - Pittsburgh
        135: (32.7076, -117.1570),   # Padres - San Diego
        136: (47.5914, -122.3325),   # Mariners - Seattle
        137: (37.7786, -122.3893),   # Giants - San Francisco
        138: (38.6226, -90.1928),    # Cardinals - St. Louis
        139: (27.7682, -82.6534),    # Rays - Tampa Bay
        140: (32.7512, -97.0832),    # Rangers - Arlington
        141: (43.6414, -79.3894),    # Blue Jays - Toronto
        142: (44.9817, -93.2776),    # Twins - Minneapolis
        143: (39.9061, -75.1665),    # Phillies - Philadelphia
        144: (33.8907, -84.4677),    # Braves - Atlanta
        145: (41.8299, -87.6338),    # White Sox - Chicago
        146: (25.7781, -80.2196),    # Marlins - Miami
        147: (40.8296, -73.9262),    # Yankees - New York
        158: (43.0280, -87.9712),    # Brewers - Milwaukee
    }
    
    @classmethod
    def calculate_travel_distance(cls, from_team_id: int, to_team_id: int) -> float:
        """Calcula distancia de viaje en millas entre estadios."""
        if from_team_id not in cls.STADIUM_LOCATIONS or to_team_id not in cls.STADIUM_LOCATIONS:
            return 0
        
        lat1, lon1 = cls.STADIUM_LOCATIONS[from_team_id]
        lat2, lon2 = cls.STADIUM_LOCATIONS[to_team_id]
        
        # Haversine formula
        R = 3959  # Radio de la Tierra en millas
        
        lat1_rad = np.radians(lat1)
        lat2_rad = np.radians(lat2)
        delta_lat = np.radians(lat2 - lat1)
        delta_lon = np.radians(lon2 - lon1)
        
        a = np.sin(delta_lat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon/2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
        
        return R * c
    
    @classmethod
    def get_travel_fatigue_factor(cls, distance: float) -> float:
        """
        Calcula factor de fatiga por viaje.
        Retorna valor entre 0 (sin fatiga) y 1 (máxima fatiga).
        """
        if distance < 500:
            return 0.0
        elif distance < 1000:
            return 0.1
        elif distance < 1500:
            return 0.2
        elif distance < 2000:
            return 0.3
        elif distance < 2500:
            return 0.4
        else:
            return 0.5


class WeatherData:
    """Obtiene datos climáticos para los juegos."""
    
    # Condiciones ideales para bateo
    IDEAL_TEMP = 75  # Fahrenheit
    
    @classmethod
    def get_weather_factor(cls, temperature: float = None, wind_speed: float = None,
                          wind_direction: str = None, dome: bool = False) -> Dict:
        """
        Calcula factores climáticos que afectan el juego.
        """
        if dome:
            return {
                'temp_factor': 1.0,
                'wind_factor': 1.0,
                'is_dome': True,
                'weather_advantage': 0
            }
        
        factors = {
            'temp_factor': 1.0,
            'wind_factor': 1.0,
            'is_dome': False,
            'weather_advantage': 0
        }
        
        # Factor de temperatura (calor = más jonrones)
        if temperature:
            if temperature > 85:
                factors['temp_factor'] = 1.05
            elif temperature > 75:
                factors['temp_factor'] = 1.02
            elif temperature < 50:
                factors['temp_factor'] = 0.95
            elif temperature < 60:
                factors['temp_factor'] = 0.98
        
        # Factor de viento
        if wind_speed and wind_direction:
            if wind_speed > 15:
                if wind_direction.lower() in ['out', 'out to cf', 'out to lf', 'out to rf']:
                    factors['wind_factor'] = 1.08  # Viento hacia afuera
                elif wind_direction.lower() in ['in', 'in from cf', 'in from lf', 'in from rf']:
                    factors['wind_factor'] = 0.92  # Viento hacia adentro
        
        return factors
    
    # Estadios con domo/techo retráctil
    DOME_STADIUMS = {
        117: True,   # Houston - Minute Maid (retractable)
        136: True,   # Seattle - T-Mobile (retractable)
        139: True,   # Tampa Bay - Tropicana (dome)
        140: True,   # Texas - Globe Life (retractable)
        141: True,   # Toronto - Rogers Centre (retractable)
        109: True,   # Arizona - Chase Field (retractable)
        146: True,   # Miami - LoanDepot (retractable)
        158: True,   # Milwaukee - American Family (retractable)
    }
    
    @classmethod
    def is_dome_stadium(cls, team_id: int) -> bool:
        """Verifica si el estadio tiene domo."""
        return cls.DOME_STADIUMS.get(team_id, False)


class AdvancedFeatureEngine:
    """Motor principal para generar características avanzadas."""
    
    def __init__(self):
        self.stats_collector = AdvancedStatsCollector()
        self.base_url = "https://statsapi.mlb.com/api/v1"
        self.session = requests.Session()
        self._schedule_cache = {}
    
    def compile_advanced_features(self, game: Dict, 
                                  include_weather: bool = False) -> Dict:
        """
        Compila todas las características avanzadas para un juego.
        """
        features = {}
        
        home_id = game.get('home_team_id')
        away_id = game.get('away_team_id')
        home_pitcher_id = game.get('home_pitcher_id')
        away_pitcher_id = game.get('away_pitcher_id')
        
        # === PARK FACTORS ===
        park = ParkFactors.get_all_factors(home_id)
        features['park_runs_factor'] = park['runs']
        features['park_hr_factor'] = park['hr']
        features['park_hits_factor'] = park['hits']
        
        # === ESTADÍSTICAS AVANZADAS DE PITCHERS ===
        home_pitcher = self.stats_collector.get_pitcher_advanced_stats(home_pitcher_id)
        away_pitcher = self.stats_collector.get_pitcher_advanced_stats(away_pitcher_id)
        
        for key, value in home_pitcher.items():
            features[f'home_pitcher_{key}'] = value
        
        for key, value in away_pitcher.items():
            features[f'away_pitcher_{key}'] = value
        
        # Diferencias de pitchers
        features['fip_diff'] = away_pitcher['fip'] - home_pitcher['fip']  # Menor es mejor
        features['xfip_diff'] = away_pitcher.get('xfip', 4.2) - home_pitcher.get('xfip', 4.2)
        features['k_pct_pitcher_diff'] = home_pitcher['k_pct'] - away_pitcher['k_pct']
        features['bb_pct_pitcher_diff'] = away_pitcher['bb_pct'] - home_pitcher['bb_pct']
        
        # === ESTADÍSTICAS AVANZADAS DE BATEO ===
        home_batting = self.stats_collector.get_team_batting_advanced(home_id)
        away_batting = self.stats_collector.get_team_batting_advanced(away_id)
        
        for key, value in home_batting.items():
            features[f'home_batting_{key}'] = value
        
        for key, value in away_batting.items():
            features[f'away_batting_{key}'] = value
        
        # Diferencias de bateo
        features['woba_diff'] = home_batting['woba'] - away_batting['woba']
        features['ops_diff'] = home_batting['ops'] - away_batting['ops']
        features['iso_diff'] = home_batting['iso'] - away_batting['iso']
        
        # === BULLPEN ===
        home_bullpen = self.stats_collector.get_bullpen_stats(home_id)
        away_bullpen = self.stats_collector.get_bullpen_stats(away_id)
        
        features['home_bullpen_era'] = home_bullpen['bullpen_era']
        features['away_bullpen_era'] = away_bullpen['bullpen_era']
        features['bullpen_era_diff'] = away_bullpen['bullpen_era'] - home_bullpen['bullpen_era']
        
        # === DÍAS DE DESCANSO ===
        rest_days = self._calculate_rest_days(home_id, away_id, game.get('game_date'))
        features['home_rest_days'] = rest_days['home']
        features['away_rest_days'] = rest_days['away']
        features['rest_advantage'] = rest_days['home'] - rest_days['away']
        
        # === FATIGA DE VIAJE ===
        travel = self._calculate_travel_fatigue(home_id, away_id, game.get('game_date'))
        features['home_travel_fatigue'] = travel['home_fatigue']
        features['away_travel_fatigue'] = travel['away_fatigue']
        features['travel_advantage'] = travel['away_fatigue'] - travel['home_fatigue']
        
        # === ESTADIO DOMO ===
        features['is_dome'] = 1 if WeatherData.is_dome_stadium(home_id) else 0
        
        # === MATCHUP ESPECÍFICO ===
        # Pitcher zurdo/derecho vs lineup
        features['home_pitcher_handedness'] = self._get_pitcher_handedness(home_pitcher_id)
        features['away_pitcher_handedness'] = self._get_pitcher_handedness(away_pitcher_id)
        
        return features
    
    def _calculate_rest_days(self, home_id: int, away_id: int, 
                            game_date: str = None) -> Dict:
        """Calcula días de descanso para cada equipo."""
        result = {'home': 1, 'away': 1}  # Default: 1 día de descanso
        
        if not game_date:
            return result
        
        try:
            if isinstance(game_date, str):
                current_date = datetime.strptime(game_date[:10], '%Y-%m-%d')
            else:
                current_date = game_date
            
            # Buscar últimos juegos de cada equipo
            for team_id, key in [(home_id, 'home'), (away_id, 'away')]:
                for days_back in range(1, 5):
                    check_date = current_date - timedelta(days=days_back)
                    
                    cache_key = f"{team_id}_{check_date.strftime('%Y-%m-%d')}"
                    
                    if cache_key not in self._schedule_cache:
                        url = f"{self.base_url}/schedule"
                        params = {
                            'sportId': 1,
                            'teamId': team_id,
                            'date': check_date.strftime('%Y-%m-%d')
                        }
                        
                        try:
                            response = self.session.get(url, params=params, timeout=5)
                            if response.status_code == 200:
                                data = response.json()
                                has_game = len(data.get('dates', [])) > 0 and \
                                          len(data['dates'][0].get('games', [])) > 0
                                self._schedule_cache[cache_key] = has_game
                            else:
                                self._schedule_cache[cache_key] = False
                        except:
                            self._schedule_cache[cache_key] = False
                    
                    if self._schedule_cache[cache_key]:
                        result[key] = days_back
                        break
                        
        except Exception as e:
            pass
        
        return result
    
    def _calculate_travel_fatigue(self, home_id: int, away_id: int,
                                  game_date: str = None) -> Dict:
        """Calcula fatiga de viaje."""
        result = {
            'home_fatigue': 0.0,
            'away_fatigue': 0.0,
            'home_distance': 0,
            'away_distance': 0
        }
        
        # El equipo local no viaja (a menos que venga de un road trip)
        # El equipo visitante siempre viaja
        
        # Calcular distancia del visitante desde su casa
        distance = RestDaysCalculator.calculate_travel_distance(away_id, home_id)
        result['away_distance'] = distance
        result['away_fatigue'] = RestDaysCalculator.get_travel_fatigue_factor(distance)
        
        return result
    
    def _get_pitcher_handedness(self, pitcher_id: int) -> int:
        """
        Obtiene la mano del pitcher.
        Retorna: 0 = desconocido, 1 = derecho, -1 = zurdo
        """
        if pitcher_id is None:
            return 0
        
        try:
            url = f"{self.base_url}/people/{pitcher_id}"
            response = self.session.get(url, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                person = data.get('people', [{}])[0]
                hand = person.get('pitchHand', {}).get('code', 'R')
                return 1 if hand == 'R' else -1
        except:
            pass
        
        return 0


def enhance_training_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mejora el dataset de entrenamiento con características avanzadas.
    """
    print("Agregando características avanzadas al dataset...")
    
    enhanced_features = []
    engine = AdvancedFeatureEngine()
    
    total = len(df)
    
    for idx, row in df.iterrows():
        if idx % 500 == 0:
            print(f"  Procesando {idx}/{total} ({idx/total*100:.1f}%)")
        
        game_dict = row.to_dict()
        
        try:
            # Agregar park factors (rápido, no requiere API)
            home_id = game_dict.get('home_team_id')
            park = ParkFactors.get_all_factors(home_id)
            game_dict['park_runs_factor'] = park['runs']
            game_dict['park_hr_factor'] = park['hr']
            
            # Agregar si es domo
            game_dict['is_dome'] = 1 if WeatherData.is_dome_stadium(home_id) else 0
            
        except Exception as e:
            pass
        
        enhanced_features.append(game_dict)
    
    result = pd.DataFrame(enhanced_features)
    print(f"Dataset mejorado: {len(result.columns)} características")
    
    return result
