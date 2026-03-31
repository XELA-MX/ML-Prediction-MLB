"""
Pitcher Rest & Bullpen Module
Días de descanso del pitcher abridor y uso del bullpen.
"""

import os
import json
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple


class PitcherRestCalculator:
    """
    Calcula días de descanso del pitcher abridor.
    Crítico para predicciones - pitchers con menos descanso rinden peor.
    """
    
    def __init__(self):
        self.base_url = "https://statsapi.mlb.com/api/v1"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self._cache = {}
    
    # Impacto de días de descanso en rendimiento (basado en análisis MLB)
    # Días -> Ajuste de ERA esperado
    REST_IMPACT = {
        0: 1.50,   # Mismo día (relevo de emergencia) - muy malo
        1: 1.30,   # 1 día - malo
        2: 1.15,   # 2 días - subóptimo
        3: 1.05,   # 3 días - mínimo aceptable
        4: 1.00,   # 4 días - óptimo (descanso normal)
        5: 0.98,   # 5 días - muy bien descansado
        6: 1.02,   # 6+ días - puede estar oxidado
        7: 1.05,   # 7+ días - oxidado
    }
    
    def get_pitcher_last_start(self, pitcher_id: int, before_date: str = None) -> Optional[Dict]:
        """
        Obtiene la última apertura del pitcher antes de una fecha.
        """
        if pitcher_id is None:
            return None
        
        if before_date is None:
            before_date = datetime.now().strftime('%Y-%m-%d')
        
        cache_key = f"{pitcher_id}_{before_date}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        try:
            # Obtener juegos del pitcher en la temporada
            year = int(before_date[:4])
            url = f"{self.base_url}/people/{pitcher_id}/stats"
            params = {
                'stats': 'gameLog',
                'season': year,
                'group': 'pitching'
            }
            
            response = self.session.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                
                target_date = datetime.strptime(before_date, '%Y-%m-%d')
                last_start = None
                
                for stat_group in data.get('stats', []):
                    for split in stat_group.get('splits', []):
                        game_date_str = split.get('date', '')
                        if not game_date_str:
                            continue
                        
                        game_date = datetime.strptime(game_date_str, '%Y-%m-%d')
                        
                        # Solo mirar juegos antes de la fecha objetivo
                        if game_date >= target_date:
                            continue
                        
                        stats = split.get('stat', {})
                        gs = int(stats.get('gamesStarted', 0))
                        
                        # Si fue apertura
                        if gs > 0:
                            if last_start is None or game_date > last_start['date']:
                                last_start = {
                                    'date': game_date,
                                    'date_str': game_date_str,
                                    'innings': float(stats.get('inningsPitched', 0)),
                                    'pitches': int(stats.get('numberOfPitches', 0)) if stats.get('numberOfPitches') else 90,
                                    'earned_runs': int(stats.get('earnedRuns', 0)),
                                }
                
                self._cache[cache_key] = last_start
                return last_start
        
        except Exception as e:
            pass
        
        return None
    
    def calculate_rest_days(self, pitcher_id: int, game_date: str) -> int:
        """
        Calcula días de descanso del pitcher.
        """
        last_start = self.get_pitcher_last_start(pitcher_id, game_date)
        
        if last_start is None:
            return 5  # Asumir descanso normal si no hay datos
        
        target = datetime.strptime(game_date, '%Y-%m-%d')
        days = (target - last_start['date']).days
        
        return max(0, min(days, 10))  # Cap en 10 días
    
    def get_rest_impact(self, rest_days: int) -> float:
        """
        Obtiene el factor de impacto por días de descanso.
        """
        if rest_days >= 7:
            return self.REST_IMPACT[7]
        return self.REST_IMPACT.get(rest_days, 1.0)
    
    def get_pitcher_rest_features(self, home_pitcher_id: int, away_pitcher_id: int,
                                  game_date: str = None) -> Dict:
        """
        Genera features de descanso para ambos pitchers.
        """
        if game_date is None:
            game_date = datetime.now().strftime('%Y-%m-%d')
        
        home_rest = self.calculate_rest_days(home_pitcher_id, game_date)
        away_rest = self.calculate_rest_days(away_pitcher_id, game_date)
        
        home_impact = self.get_rest_impact(home_rest)
        away_impact = self.get_rest_impact(away_rest)
        
        return {
            'home_pitcher_rest_days': home_rest,
            'away_pitcher_rest_days': away_rest,
            'rest_days_diff': home_rest - away_rest,
            
            'home_rest_impact': home_impact,
            'away_rest_impact': away_impact,
            'rest_impact_diff': away_impact - home_impact,  # + = ventaja home
            
            'home_well_rested': 1 if home_rest >= 4 else 0,
            'away_well_rested': 1 if away_rest >= 4 else 0,
            'home_short_rest': 1 if home_rest < 4 else 0,
            'away_short_rest': 1 if away_rest < 4 else 0,
            
            'rest_advantage_home': 1 if home_rest > away_rest + 1 else 0,
            'rest_advantage_away': 1 if away_rest > home_rest + 1 else 0,
        }


class BullpenUsageTracker:
    """
    Rastrea el uso del bullpen en días recientes.
    Bullpen cansado = peor rendimiento en innings finales.
    """
    
    def __init__(self):
        self.base_url = "https://statsapi.mlb.com/api/v1"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self._cache = {}
    
    def get_team_recent_bullpen_usage(self, team_id: int, before_date: str = None,
                                      days_back: int = 3) -> Dict:
        """
        Obtiene el uso del bullpen en los últimos N días.
        """
        if before_date is None:
            before_date = datetime.now().strftime('%Y-%m-%d')
        
        cache_key = f"{team_id}_{before_date}_{days_back}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        result = {
            'bullpen_innings': 0.0,
            'bullpen_pitches': 0,
            'games_analyzed': 0,
            'avg_bullpen_innings': 0.0,
            'bullpen_fatigue_score': 0.0,
        }
        
        try:
            end_date = datetime.strptime(before_date, '%Y-%m-%d')
            start_date = end_date - timedelta(days=days_back)
            
            # Obtener juegos del equipo
            url = f"{self.base_url}/schedule"
            params = {
                'sportId': 1,
                'teamId': team_id,
                'startDate': start_date.strftime('%Y-%m-%d'),
                'endDate': (end_date - timedelta(days=1)).strftime('%Y-%m-%d'),
                'hydrate': 'linescore'
            }
            
            response = self.session.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                
                total_innings = 0.0
                games = 0
                
                for date_entry in data.get('dates', []):
                    for game in date_entry.get('games', []):
                        if game.get('status', {}).get('abstractGameState') != 'Final':
                            continue
                        
                        linescore = game.get('linescore', {})
                        total_innings_game = int(linescore.get('currentInning', 9))
                        
                        # Estimar innings del bullpen (total - 5.5 del abridor promedio)
                        bullpen_innings = max(0, total_innings_game - 5.5)
                        total_innings += bullpen_innings
                        games += 1
                
                if games > 0:
                    result['bullpen_innings'] = total_innings
                    result['games_analyzed'] = games
                    result['avg_bullpen_innings'] = total_innings / games
                    
                    # Fatigue score: >4 innings/juego = cansancio
                    avg_usage = total_innings / games
                    if avg_usage > 5:
                        result['bullpen_fatigue_score'] = 0.8
                    elif avg_usage > 4:
                        result['bullpen_fatigue_score'] = 0.5
                    elif avg_usage > 3.5:
                        result['bullpen_fatigue_score'] = 0.3
                    else:
                        result['bullpen_fatigue_score'] = 0.1
            
            self._cache[cache_key] = result
            
        except Exception as e:
            pass
        
        return result
    
    def get_bullpen_features(self, home_team_id: int, away_team_id: int,
                            game_date: str = None) -> Dict:
        """
        Genera features de uso del bullpen para ambos equipos.
        """
        if game_date is None:
            game_date = datetime.now().strftime('%Y-%m-%d')
        
        home_usage = self.get_team_recent_bullpen_usage(home_team_id, game_date)
        away_usage = self.get_team_recent_bullpen_usage(away_team_id, game_date)
        
        return {
            'home_bullpen_innings_3d': home_usage['bullpen_innings'],
            'away_bullpen_innings_3d': away_usage['bullpen_innings'],
            'bullpen_innings_diff': away_usage['bullpen_innings'] - home_usage['bullpen_innings'],
            
            'home_bullpen_fatigue': home_usage['bullpen_fatigue_score'],
            'away_bullpen_fatigue': away_usage['bullpen_fatigue_score'],
            'bullpen_fatigue_diff': away_usage['bullpen_fatigue_score'] - home_usage['bullpen_fatigue_score'],
            
            'home_bullpen_rested': 1 if home_usage['bullpen_fatigue_score'] < 0.3 else 0,
            'away_bullpen_rested': 1 if away_usage['bullpen_fatigue_score'] < 0.3 else 0,
            'home_bullpen_tired': 1 if home_usage['bullpen_fatigue_score'] > 0.5 else 0,
            'away_bullpen_tired': 1 if away_usage['bullpen_fatigue_score'] > 0.5 else 0,
        }


class WeatherFetcher:
    """
    Obtiene datos meteorológicos para el estadio.
    Temperatura y viento afectan el juego (especialmente HR).
    """
    
    # Coordenadas de estadios MLB
    STADIUM_COORDS = {
        # AL East
        110: (42.3467, -71.0972),   # Red Sox - Fenway
        111: (42.3467, -71.0972),   # Red Sox
        147: (40.8296, -73.9262),   # Yankees - Yankee Stadium
        141: (39.2838, -76.6217),   # Orioles - Camden Yards
        139: (43.6414, -79.3894),   # Blue Jays - Rogers Centre
        142: (27.7682, -82.6534),   # Rays - Tropicana (dome)
        
        # AL Central
        114: (41.4962, -81.6852),   # Guardians - Progressive
        116: (42.3390, -83.0485),   # Tigers - Comerica
        118: (44.9817, -93.2776),   # Twins - Target Field
        145: (41.8299, -87.6338),   # White Sox - Guaranteed Rate
        
        # AL West
        108: (33.8003, -117.8827),  # Angels - Angel Stadium
        117: (47.5914, -122.3325),  # Mariners - T-Mobile
        133: (37.7516, -122.2005),  # Athletics - Coliseum
        140: (32.7512, -97.0832),   # Rangers - Globe Life (roof)
        
        # NL East
        144: (33.8908, -84.4678),   # Braves - Truist Park
        146: (25.9581, -80.2389),   # Marlins - LoanDepot (roof)
        121: (40.7571, -73.8458),   # Mets - Citi Field
        143: (39.9061, -75.1665),   # Phillies - Citizens Bank
        120: (38.8730, -77.0074),   # Nationals - Nationals Park
        
        # NL Central
        112: (41.9484, -87.6553),   # Cubs - Wrigley
        113: (39.0974, -84.5082),   # Reds - Great American
        158: (43.0280, -87.9712),   # Brewers - American Family
        134: (40.4468, -80.0057),   # Pirates - PNC Park
        138: (38.6226, -90.1928),   # Cardinals - Busch
        
        # NL West
        109: (33.4453, -112.0667),  # Diamondbacks - Chase (roof)
        115: (39.7559, -104.9942),  # Rockies - Coors Field
        119: (34.0739, -118.2400),  # Dodgers - Dodger Stadium
        135: (32.7076, -117.1570),  # Padres - Petco
        137: (37.7786, -122.3893),  # Giants - Oracle Park
        136: (32.7076, -117.1570),  # Padres
    }
    
    # Estadios con techo (clima controlado)
    DOME_STADIUMS = {142, 139, 146, 109, 140}  # Rays, Jays, Marlins, DBacks, Rangers
    
    # Impacto de temperatura en carreras (vs 70°F baseline)
    @staticmethod
    def get_temp_impact(temp_f: float) -> float:
        """
        Factor de ajuste por temperatura.
        Temperaturas altas = más HR/carreras.
        """
        if temp_f < 50:
            return 0.92  # Frío = menos carreras
        elif temp_f < 60:
            return 0.96
        elif temp_f < 70:
            return 0.98
        elif temp_f < 80:
            return 1.00  # Baseline
        elif temp_f < 90:
            return 1.03
        else:
            return 1.06  # Muy caliente = más carreras
    
    @staticmethod
    def get_wind_impact(wind_mph: float, wind_dir: str = 'calm') -> float:
        """
        Factor de ajuste por viento.
        Viento hacia afuera = más HR.
        """
        if wind_mph < 5:
            return 1.00  # Sin efecto
        elif wind_dir in ['out', 'outfield', 'S', 'SW', 'SE']:
            # Viento hacia afuera
            if wind_mph < 10:
                return 1.03
            elif wind_mph < 15:
                return 1.06
            else:
                return 1.10
        elif wind_dir in ['in', 'infield', 'N', 'NW', 'NE']:
            # Viento hacia adentro
            if wind_mph < 10:
                return 0.97
            elif wind_mph < 15:
                return 0.94
            else:
                return 0.90
        else:
            return 1.00  # Cruzado = neutral
    
    @classmethod
    def get_weather_features(cls, team_id: int, game_date = None) -> Dict:
        """
        Genera features de clima (usando promedios históricos si no hay API).
        """
        is_dome = team_id in cls.DOME_STADIUMS
        
        if is_dome:
            return {
                'is_dome': 1,
                'temperature': 72,  # Controlado
                'wind_speed': 0,
                'temp_impact': 1.00,
                'wind_impact': 1.00,
                'weather_runs_factor': 1.00,
                'extreme_weather': 0,
            }
        
        # Para estadios abiertos, usar promedios estacionales
        if game_date:
            # Manejar diferentes tipos de fecha
            if hasattr(game_date, 'month'):
                # Es un Timestamp o datetime
                month = game_date.month
            elif isinstance(game_date, str) and len(game_date) >= 7:
                month = int(game_date[5:7])
            else:
                month = datetime.now().month
        else:
            month = datetime.now().month
        
        # Temperaturas promedio por mes (aproximado)
        avg_temps = {
            3: 55, 4: 62, 5: 70, 6: 78, 7: 85, 8: 83, 9: 75, 10: 65
        }
        temp = avg_temps.get(month, 72)
        
        # Viento promedio
        wind = 8  # mph promedio
        
        temp_impact = cls.get_temp_impact(temp)
        wind_impact = 1.0  # Sin dirección específica
        
        return {
            'is_dome': 0,
            'temperature': temp,
            'wind_speed': wind,
            'temp_impact': temp_impact,
            'wind_impact': wind_impact,
            'weather_runs_factor': temp_impact * wind_impact,
            'extreme_weather': 1 if temp < 50 or temp > 90 else 0,
        }


def get_all_game_context_features(home_team_id: int, away_team_id: int,
                                  home_pitcher_id: int, away_pitcher_id: int,
                                  game_date: str = None) -> Dict:
    """
    Obtiene todas las features de contexto del juego.
    """
    if game_date is None:
        game_date = datetime.now().strftime('%Y-%m-%d')
    
    features = {}
    
    # Días de descanso del pitcher
    rest_calc = PitcherRestCalculator()
    rest_features = rest_calc.get_pitcher_rest_features(
        home_pitcher_id, away_pitcher_id, game_date
    )
    features.update(rest_features)
    
    # Uso del bullpen
    bullpen_tracker = BullpenUsageTracker()
    bullpen_features = bullpen_tracker.get_bullpen_features(
        home_team_id, away_team_id, game_date
    )
    features.update(bullpen_features)
    
    # Clima
    weather_features = WeatherFetcher.get_weather_features(home_team_id, game_date)
    features.update(weather_features)
    
    return features
