"""
Game Context Module
Features adicionales: Umpire, Day/Night, Pitcher Handedness, Bullpen ERA
"""

import os
import json
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional


class UmpireAnalyzer:
    """
    Analiza tendencias del umpire de home plate.
    Algunos umpires tienen zonas de strike más grandes/pequeñas.
    """
    
    def __init__(self):
        self.base_url = "https://statsapi.mlb.com/api/v1"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self._cache = {}
    
    # Umpires conocidos por zonas de strike amplias (favorecen pitchers)
    # Basado en análisis de MLB (runs per game below average)
    PITCHER_FRIENDLY_UMPS = {
        'Pat Hoberg', 'John Tumpane', 'Dan Iassogna', 'Nic Lentz',
        'David Rackley', 'Ramon De Jesus', 'Ben May', 'Jansen Visconti'
    }
    
    # Umpires con zonas pequeñas (favorecen bateadores)
    HITTER_FRIENDLY_UMPS = {
        'Angel Hernandez', 'CB Bucknor', 'Hunter Wendelstedt', 
        'Marvin Hudson', 'Joe West', 'Tom Hallion', 'Doug Eddings'
    }
    
    def get_game_umpire(self, game_id: int) -> Optional[Dict]:
        """Obtiene el umpire de home plate para un juego."""
        if game_id in self._cache:
            return self._cache[game_id]
        
        try:
            url = f"{self.base_url}/game/{game_id}/boxscore"
            response = self.session.get(url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                officials = data.get('officials', [])
                
                for official in officials:
                    if official.get('officialType') == 'Home Plate':
                        ump_info = {
                            'id': official.get('official', {}).get('id'),
                            'name': official.get('official', {}).get('fullName', ''),
                        }
                        self._cache[game_id] = ump_info
                        return ump_info
        except:
            pass
        
        return None
    
    def get_umpire_features(self, game_id: int = None, umpire_name: str = None) -> Dict:
        """Genera features basadas en el umpire."""
        if game_id:
            ump_info = self.get_game_umpire(game_id)
            umpire_name = ump_info.get('name', '') if ump_info else ''
        
        # Determinar tendencia del umpire
        pitcher_friendly = 1 if umpire_name in self.PITCHER_FRIENDLY_UMPS else 0
        hitter_friendly = 1 if umpire_name in self.HITTER_FRIENDLY_UMPS else 0
        
        # Factor de ajuste de runs (-0.3 a +0.3)
        if pitcher_friendly:
            runs_factor = -0.15  # Menos carreras esperadas
        elif hitter_friendly:
            runs_factor = 0.15   # Más carreras esperadas
        else:
            runs_factor = 0.0
        
        return {
            'umpire_pitcher_friendly': pitcher_friendly,
            'umpire_hitter_friendly': hitter_friendly,
            'umpire_runs_factor': runs_factor,
            'umpire_neutral': 1 if not pitcher_friendly and not hitter_friendly else 0,
        }


class PitcherMatchup:
    """
    Analiza matchups de pitcher vs lineup.
    Zurdo vs diestro afecta significativamente.
    """
    
    def __init__(self):
        self.base_url = "https://statsapi.mlb.com/api/v1"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self._cache = {}
    
    def get_pitcher_handedness(self, pitcher_id: int) -> str:
        """Obtiene si el pitcher es zurdo (L) o derecho (R)."""
        if pitcher_id is None:
            return 'R'  # Default derecho
        
        cache_key = f"hand_{pitcher_id}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        try:
            url = f"{self.base_url}/people/{pitcher_id}"
            response = self.session.get(url, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                people = data.get('people', [{}])
                if people:
                    hand = people[0].get('pitchHand', {}).get('code', 'R')
                    self._cache[cache_key] = hand
                    return hand
        except:
            pass
        
        return 'R'
    
    def get_matchup_features(self, home_pitcher_id: int, away_pitcher_id: int) -> Dict:
        """Genera features de matchup de pitchers."""
        home_hand = self.get_pitcher_handedness(home_pitcher_id)
        away_hand = self.get_pitcher_handedness(away_pitcher_id)
        
        return {
            'home_pitcher_lefty': 1 if home_hand == 'L' else 0,
            'away_pitcher_lefty': 1 if away_hand == 'L' else 0,
            'both_righties': 1 if home_hand == 'R' and away_hand == 'R' else 0,
            'both_lefties': 1 if home_hand == 'L' and away_hand == 'L' else 0,
            'lefty_vs_righty': 1 if home_hand != away_hand else 0,
            # Zurdos son menos comunes, pueden dar ventaja por no-familiaridad
            'home_handedness_advantage': 1 if home_hand == 'L' else 0,
            'away_handedness_advantage': 1 if away_hand == 'L' else 0,
        }


class BullpenQuality:
    """
    Analiza la calidad del bullpen (ERA, WHIP).
    No solo fatiga, sino qué tan bueno es el bullpen.
    """
    
    def __init__(self):
        self.base_url = "https://statsapi.mlb.com/api/v1"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self._cache = {}
    
    def get_team_bullpen_stats(self, team_id: int, season: int = None) -> Dict:
        """Obtiene estadísticas del bullpen del equipo."""
        if season is None:
            season = datetime.now().year
        
        cache_key = f"{team_id}_{season}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        result = {
            'bullpen_era': 4.00,  # Liga promedio
            'bullpen_whip': 1.30,
            'bullpen_k_per_9': 9.0,
            'bullpen_quality_score': 0.5,  # 0 = malo, 1 = excelente
        }
        
        try:
            # Obtener stats del equipo
            url = f"{self.base_url}/teams/{team_id}/stats"
            params = {
                'stats': 'season',
                'season': season,
                'group': 'pitching'
            }
            
            response = self.session.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                for stat_group in data.get('stats', []):
                    for split in stat_group.get('splits', []):
                        stats = split.get('stat', {})
                        
                        era = float(stats.get('era', 4.00))
                        whip = float(stats.get('whip', 1.30))
                        k9 = float(stats.get('strikeoutsPer9Inn', 9.0))
                        
                        # Ajustar para bullpen (generalmente mejor que starters)
                        result['bullpen_era'] = era * 0.95
                        result['bullpen_whip'] = whip * 0.95
                        result['bullpen_k_per_9'] = k9 * 1.05
                        
                        # Calcular quality score (normalizado)
                        # ERA bajo = bueno, K/9 alto = bueno
                        era_score = max(0, min(1, (5.0 - era) / 3.0))
                        k_score = max(0, min(1, (k9 - 6.0) / 6.0))
                        result['bullpen_quality_score'] = (era_score * 0.7 + k_score * 0.3)
                        
                        break
            
            self._cache[cache_key] = result
            
        except:
            pass
        
        return result
    
    def get_bullpen_features(self, home_team_id: int, away_team_id: int) -> Dict:
        """Genera features de calidad del bullpen."""
        home_bp = self.get_team_bullpen_stats(home_team_id)
        away_bp = self.get_team_bullpen_stats(away_team_id)
        
        return {
            'home_bullpen_era': home_bp['bullpen_era'],
            'away_bullpen_era': away_bp['bullpen_era'],
            'bullpen_era_diff': away_bp['bullpen_era'] - home_bp['bullpen_era'],  # + = ventaja home
            
            'home_bullpen_quality': home_bp['bullpen_quality_score'],
            'away_bullpen_quality': away_bp['bullpen_quality_score'],
            'bullpen_quality_diff': home_bp['bullpen_quality_score'] - away_bp['bullpen_quality_score'],
            
            'home_elite_bullpen': 1 if home_bp['bullpen_quality_score'] > 0.7 else 0,
            'away_elite_bullpen': 1 if away_bp['bullpen_quality_score'] > 0.7 else 0,
            'home_weak_bullpen': 1 if home_bp['bullpen_quality_score'] < 0.3 else 0,
            'away_weak_bullpen': 1 if away_bp['bullpen_quality_score'] < 0.3 else 0,
        }


class DayNightAnalyzer:
    """
    Analiza rendimiento día vs noche.
    Algunos equipos/jugadores rinden diferente.
    """
    
    @staticmethod
    def get_day_night_features(game_time: str = None, is_day_game: bool = None) -> Dict:
        """Genera features de día/noche."""
        if is_day_game is None:
            if game_time:
                try:
                    # Parsear hora del juego
                    hour = int(game_time.split(':')[0])
                    is_day_game = hour < 17  # Antes de 5pm = día
                except:
                    is_day_game = False  # Default noche
            else:
                is_day_game = False
        
        return {
            'is_day_game': 1 if is_day_game else 0,
            'is_night_game': 0 if is_day_game else 1,
            # Juegos de día tienen diferentes dinámicas
            # (sombras afectan visibilidad, temperatura diferente)
            'day_game_factor': 0.02 if is_day_game else 0.0,
        }


class StreakMomentum:
    """
    Analiza rachas y momentum más detallado.
    """
    
    @staticmethod
    def calculate_advanced_momentum(wins_last_10: int, wins_last_5: int = None,
                                    current_streak: int = 0) -> Dict:
        """Calcula momentum avanzado."""
        if wins_last_5 is None:
            wins_last_5 = int(wins_last_10 * 0.5)
        
        # Momentum reciente (últimos 5) vs últimos 10
        recent_pct = wins_last_5 / 5 if wins_last_5 else 0.5
        extended_pct = wins_last_10 / 10 if wins_last_10 else 0.5
        
        # Tendencia: si reciente > extendido, equipo mejorando
        trend = recent_pct - extended_pct
        
        # Momentum score combinado
        momentum_score = (recent_pct * 0.6 + extended_pct * 0.3 + 
                         (0.1 if current_streak > 0 else -0.1 if current_streak < 0 else 0))
        
        return {
            'recent_form_5g': recent_pct,
            'extended_form_10g': extended_pct,
            'form_trend': trend,
            'momentum_score': momentum_score,
            'hot_streak': 1 if current_streak >= 5 else 0,
            'cold_streak': 1 if current_streak <= -5 else 0,
            'improving': 1 if trend > 0.1 else 0,
            'declining': 1 if trend < -0.1 else 0,
        }


def get_complete_game_context(game: Dict) -> Dict:
    """
    Obtiene contexto completo del juego.
    Combina todas las features de contexto.
    """
    features = {}
    
    home_team_id = game.get('home_team_id')
    away_team_id = game.get('away_team_id')
    home_pitcher_id = game.get('home_pitcher_id')
    away_pitcher_id = game.get('away_pitcher_id')
    game_id = game.get('game_id')
    
    # Umpire (solo para juegos actuales con game_id)
    if game_id:
        ump = UmpireAnalyzer()
        features.update(ump.get_umpire_features(game_id))
    else:
        features.update({
            'umpire_pitcher_friendly': 0,
            'umpire_hitter_friendly': 0,
            'umpire_runs_factor': 0.0,
            'umpire_neutral': 1,
        })
    
    # Pitcher matchup
    matchup = PitcherMatchup()
    features.update(matchup.get_matchup_features(home_pitcher_id, away_pitcher_id))
    
    # Bullpen quality
    bp_quality = BullpenQuality()
    features.update(bp_quality.get_bullpen_features(home_team_id, away_team_id))
    
    # Day/Night
    features.update(DayNightAnalyzer.get_day_night_features(
        is_day_game=game.get('day_night') == 'day'
    ))
    
    return features
