"""
Injury Report Module
Obtiene y procesa datos de lesiones (Injured List) de MLB.
"""

import os
import json
import requests
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from functools import lru_cache


class InjuryReportFetcher:
    """
    Obtiene datos de lesiones desde la MLB API.
    Incluye jugadores en IL (Injured List) de 10, 15 y 60 días.
    """
    
    def __init__(self):
        self.base_url = "https://statsapi.mlb.com/api/v1"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self.cache_dir = os.path.join(os.path.dirname(__file__), '..', 'cache')
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # Cache en memoria
        self._injury_cache = {}
        self._roster_cache = {}
    
    def get_team_injuries(self, team_id: int, date: str = None) -> Dict:
        """
        Obtiene jugadores lesionados de un equipo.
        
        Returns:
            Dict con información de lesiones:
            - total_injured: número total de jugadores en IL
            - pitchers_injured: pitchers en IL
            - position_players_injured: jugadores de posición en IL
            - key_players_injured: jugadores clave (alto WAR) en IL
            - injured_war: WAR total perdido por lesiones
            - injury_impact_score: score de impacto (0-1)
        """
        if date is None:
            date = datetime.now().strftime('%Y-%m-%d')
        
        cache_key = f"{team_id}_{date}"
        if cache_key in self._injury_cache:
            return self._injury_cache[cache_key]
        
        result = {
            'total_injured': 0,
            'pitchers_injured': 0,
            'starters_injured': 0,
            'relievers_injured': 0,
            'position_players_injured': 0,
            'key_players_injured': 0,
            'injured_list': [],
            'injury_impact_score': 0.0,
        }
        
        try:
            # Obtener roster del equipo (incluye IL)
            url = f"{self.base_url}/teams/{team_id}/roster"
            params = {
                'rosterType': 'fullRoster',
                'date': date
            }
            
            response = self.session.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                
                for player in data.get('roster', []):
                    status = player.get('status', {}).get('code', 'A')
                    
                    # Códigos de IL: IL10, IL15, IL60, IL7 (paternity), etc.
                    if status.startswith('IL') or status in ['D7', 'D10', 'D15', 'D60']:
                        result['total_injured'] += 1
                        
                        person = player.get('person', {})
                        position = player.get('position', {}).get('code', '')
                        position_type = player.get('position', {}).get('type', '')
                        
                        player_info = {
                            'id': person.get('id'),
                            'name': person.get('fullName', 'Unknown'),
                            'position': position,
                            'status': status,
                        }
                        
                        result['injured_list'].append(player_info)
                        
                        # Clasificar por posición
                        if position == '1' or position_type == 'Pitcher':
                            result['pitchers_injured'] += 1
                            
                            # Verificar si es abridor (obtener stats)
                            if self._is_starter(person.get('id')):
                                result['starters_injured'] += 1
                            else:
                                result['relievers_injured'] += 1
                        else:
                            result['position_players_injured'] += 1
                
                # Calcular impacto
                result['injury_impact_score'] = self._calculate_injury_impact(result)
            
        except Exception as e:
            pass
        
        self._injury_cache[cache_key] = result
        return result
    
    def _is_starter(self, pitcher_id: int) -> bool:
        """Determina si un pitcher es abridor."""
        if pitcher_id is None:
            return False
        
        try:
            url = f"{self.base_url}/people/{pitcher_id}/stats"
            params = {
                'stats': 'season',
                'season': datetime.now().year,
                'group': 'pitching'
            }
            
            response = self.session.get(url, params=params, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                for stat_group in data.get('stats', []):
                    for split in stat_group.get('splits', []):
                        stats = split.get('stat', {})
                        gs = int(stats.get('gamesStarted', 0))
                        g = int(stats.get('gamesPlayed', 0))
                        
                        # Si más del 50% son aperturas, es starter
                        if g > 0 and gs / g > 0.5:
                            return True
        except:
            pass
        
        return False
    
    def _calculate_injury_impact(self, injury_data: Dict) -> float:
        """
        Calcula el impacto de las lesiones en el equipo.
        Score de 0 (sin impacto) a 1 (impacto severo).
        """
        score = 0.0
        
        # Impacto base por número de lesionados
        total = injury_data['total_injured']
        if total == 0:
            return 0.0
        elif total <= 2:
            score += 0.1
        elif total <= 4:
            score += 0.2
        elif total <= 6:
            score += 0.35
        elif total <= 8:
            score += 0.5
        else:
            score += 0.65
        
        # Impacto adicional por abridores
        starters = injury_data['starters_injured']
        if starters >= 1:
            score += 0.1 * starters
        
        # Impacto por jugadores de posición
        position = injury_data['position_players_injured']
        if position >= 3:
            score += 0.15
        elif position >= 1:
            score += 0.05
        
        return min(score, 1.0)
    
    def get_injury_comparison(self, home_team_id: int, away_team_id: int, 
                             date: str = None) -> Dict:
        """
        Compara las lesiones entre dos equipos.
        """
        home_injuries = self.get_team_injuries(home_team_id, date)
        away_injuries = self.get_team_injuries(away_team_id, date)
        
        return {
            # Home team
            'home_total_injured': home_injuries['total_injured'],
            'home_pitchers_injured': home_injuries['pitchers_injured'],
            'home_starters_injured': home_injuries['starters_injured'],
            'home_position_injured': home_injuries['position_players_injured'],
            'home_injury_impact': home_injuries['injury_impact_score'],
            
            # Away team
            'away_total_injured': away_injuries['total_injured'],
            'away_pitchers_injured': away_injuries['pitchers_injured'],
            'away_starters_injured': away_injuries['starters_injured'],
            'away_position_injured': away_injuries['position_players_injured'],
            'away_injury_impact': away_injuries['injury_impact_score'],
            
            # Diferencias (positivo = ventaja para home)
            'injury_diff': away_injuries['total_injured'] - home_injuries['total_injured'],
            'injury_impact_diff': away_injuries['injury_impact_score'] - home_injuries['injury_impact_score'],
            'pitcher_injury_diff': away_injuries['pitchers_injured'] - home_injuries['pitchers_injured'],
            
            # Flags
            'home_heavily_injured': 1 if home_injuries['injury_impact_score'] > 0.4 else 0,
            'away_heavily_injured': 1 if away_injuries['injury_impact_score'] > 0.4 else 0,
            'injury_advantage_home': 1 if home_injuries['injury_impact_score'] < away_injuries['injury_impact_score'] - 0.1 else 0,
            'injury_advantage_away': 1 if away_injuries['injury_impact_score'] < home_injuries['injury_impact_score'] - 0.1 else 0,
        }


class InjuryImpactCalculator:
    """
    Calcula el impacto de lesiones en el rendimiento del equipo.
    Basado en análisis histórico de MLB.
    """
    
    # Impacto promedio por posición (basado en WAR)
    POSITION_IMPACT = {
        'SP': 0.15,    # Starting Pitcher - alto impacto
        'RP': 0.05,    # Relief Pitcher
        'C': 0.08,     # Catcher
        '1B': 0.06,    # First Base
        '2B': 0.07,    # Second Base
        '3B': 0.07,    # Third Base
        'SS': 0.09,    # Shortstop
        'LF': 0.06,    # Left Field
        'CF': 0.08,    # Center Field
        'RF': 0.06,    # Right Field
        'DH': 0.05,    # Designated Hitter
    }
    
    @classmethod
    def estimate_win_impact(cls, injury_data: Dict) -> float:
        """
        Estima el impacto en probabilidad de victoria por lesiones.
        
        Returns:
            Ajuste de probabilidad (-0.15 a 0.15)
        """
        impact_score = injury_data.get('injury_impact_score', 0)
        
        # Convertir a ajuste de probabilidad
        # Alto impacto de lesiones reduce probabilidad de ganar
        return -impact_score * 0.15
    
    @classmethod
    def get_injury_features(cls, home_injuries: Dict, away_injuries: Dict) -> Dict:
        """
        Genera features de lesiones para el modelo ML.
        """
        home_impact = home_injuries.get('injury_impact_score', 0)
        away_impact = away_injuries.get('injury_impact_score', 0)
        
        return {
            # Scores de impacto
            'home_injury_score': home_impact,
            'away_injury_score': away_impact,
            'injury_score_diff': away_impact - home_impact,
            
            # Conteos
            'home_il_count': home_injuries.get('total_injured', 0),
            'away_il_count': away_injuries.get('total_injured', 0),
            'il_count_diff': away_injuries.get('total_injured', 0) - home_injuries.get('total_injured', 0),
            
            # Pitchers específicamente
            'home_pitchers_il': home_injuries.get('pitchers_injured', 0),
            'away_pitchers_il': away_injuries.get('pitchers_injured', 0),
            'pitchers_il_diff': away_injuries.get('pitchers_injured', 0) - home_injuries.get('pitchers_injured', 0),
            
            # Flags binarios
            'home_injury_disadvantage': 1 if home_impact > away_impact + 0.15 else 0,
            'away_injury_disadvantage': 1 if away_impact > home_impact + 0.15 else 0,
            'both_healthy': 1 if home_impact < 0.1 and away_impact < 0.1 else 0,
            'both_injured': 1 if home_impact > 0.3 and away_impact > 0.3 else 0,
        }


def add_injury_features_to_game(game: Dict, injury_fetcher: InjuryReportFetcher = None) -> Dict:
    """
    Agrega features de lesiones a un juego.
    """
    if injury_fetcher is None:
        injury_fetcher = InjuryReportFetcher()
    
    home_id = game.get('home_team_id')
    away_id = game.get('away_team_id')
    game_date = game.get('game_date', datetime.now().strftime('%Y-%m-%d'))
    
    # Obtener lesiones de ambos equipos
    home_injuries = injury_fetcher.get_team_injuries(home_id, game_date)
    away_injuries = injury_fetcher.get_team_injuries(away_id, game_date)
    
    # Generar features
    injury_features = InjuryImpactCalculator.get_injury_features(home_injuries, away_injuries)
    
    # Agregar al diccionario del juego
    game.update(injury_features)
    
    return game


# Datos estáticos de lesiones promedio por equipo (para entrenamiento histórico)
# Estos son promedios aproximados cuando no se pueden obtener datos históricos
HISTORICAL_INJURY_AVERAGES = {
    # team_id: {'avg_injured': X, 'avg_impact': Y}
    'default': {'avg_injured': 4, 'avg_impact': 0.2}
}


def estimate_historical_injuries(team_id: int, season: int, 
                                 games_played: int) -> Dict:
    """
    Estima lesiones históricas cuando no hay datos exactos.
    Usa promedios de la liga y ajusta por momento de la temporada.
    """
    # Las lesiones aumentan a lo largo de la temporada
    season_progress = min(games_played / 162, 1.0)
    
    # Más lesiones al final de temporada
    injury_multiplier = 0.7 + (0.6 * season_progress)
    
    base_injured = 3.5 * injury_multiplier
    base_impact = 0.15 * injury_multiplier
    
    return {
        'total_injured': int(base_injured),
        'pitchers_injured': int(base_injured * 0.4),
        'position_players_injured': int(base_injured * 0.6),
        'injury_impact_score': min(base_impact, 0.5),
        'starters_injured': max(0, int(base_injured * 0.15)),
        'relievers_injured': max(0, int(base_injured * 0.25)),
        'injured_list': [],
    }
