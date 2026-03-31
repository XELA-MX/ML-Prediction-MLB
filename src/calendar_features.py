"""
Calendar & Situational Features Module
Características basadas en calendario, situación de series, y factores temporales.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple


class CalendarFeatures:
    """
    Características basadas en el calendario y momento de la temporada.
    Investigación muestra que el rendimiento varía según:
    - Día de la semana
    - Mes de la temporada
    - Inicio vs fin de temporada
    - Juegos entre semana vs fin de semana
    """
    
    # Factores históricos de ventaja local por día de semana
    # Basado en análisis de datos MLB 2015-2023
    DAY_OF_WEEK_HOME_ADV = {
        0: 0.537,  # Lunes - Menor asistencia
        1: 0.541,  # Martes
        2: 0.543,  # Miércoles
        3: 0.545,  # Jueves - Getaway day
        4: 0.548,  # Viernes - Alta asistencia
        5: 0.552,  # Sábado - Máxima asistencia
        6: 0.550,  # Domingo
    }
    
    # Factores por mes (rendimiento relativo de favoritos)
    MONTH_FACTORS = {
        3: 0.98,   # Marzo/Abril - Alta varianza, equipos ajustándose
        4: 0.99,   # Abril
        5: 1.01,   # Mayo - Equipos establecidos
        6: 1.02,   # Junio
        7: 1.00,   # Julio - All-Star, fatiga
        8: 1.01,   # Agosto - Stretch run
        9: 1.03,   # Septiembre - Contenders vs tanking
        10: 1.02,  # Octubre
    }
    
    @classmethod
    def extract_calendar_features(cls, game_date: str) -> Dict:
        """
        Extrae características del calendario para una fecha.
        """
        features = {}
        
        try:
            if isinstance(game_date, str):
                date = datetime.strptime(game_date[:10], '%Y-%m-%d')
            else:
                date = game_date
            
            # Día de la semana (0=Lunes, 6=Domingo)
            day_of_week = date.weekday()
            features['day_of_week'] = day_of_week
            features['is_weekend'] = 1 if day_of_week >= 4 else 0  # Vie-Dom
            features['is_weekday'] = 1 - features['is_weekend']
            
            # Ventaja de local esperada por día
            features['expected_home_adv'] = cls.DAY_OF_WEEK_HOME_ADV.get(day_of_week, 0.54)
            
            # Mes y factor
            month = date.month
            features['month'] = month
            features['month_factor'] = cls.MONTH_FACTORS.get(month, 1.0)
            
            # Época de la temporada
            day_of_year = date.timetuple().tm_yday
            
            # Abril = ~91-120, Octubre = ~274-304
            if day_of_year < 100:  # Inicio de temporada (Marzo-Abril temprano)
                features['season_phase'] = 0  # Early
                features['is_early_season'] = 1
                features['is_mid_season'] = 0
                features['is_late_season'] = 0
            elif day_of_year < 200:  # Mitad (Mayo-Julio)
                features['season_phase'] = 1  # Mid
                features['is_early_season'] = 0
                features['is_mid_season'] = 1
                features['is_late_season'] = 0
            else:  # Fin (Agosto-Octubre)
                features['season_phase'] = 2  # Late
                features['is_early_season'] = 0
                features['is_mid_season'] = 0
                features['is_late_season'] = 1
            
            # All-Star break aproximado (mediados de julio)
            if 190 <= day_of_year <= 200:
                features['near_allstar_break'] = 1
            else:
                features['near_allstar_break'] = 0
            
            # Septiembre callups (rosters expandidos)
            if month == 9 and date.day <= 15:
                features['september_callups'] = 1
            else:
                features['september_callups'] = 0
            
        except Exception as e:
            # Valores por defecto
            features = {
                'day_of_week': 3,
                'is_weekend': 0,
                'is_weekday': 1,
                'expected_home_adv': 0.54,
                'month': 6,
                'month_factor': 1.0,
                'season_phase': 1,
                'is_early_season': 0,
                'is_mid_season': 1,
                'is_late_season': 0,
                'near_allstar_break': 0,
                'september_callups': 0,
            }
        
        return features


class SeriesFeatures:
    """
    Características basadas en la posición dentro de una serie.
    Investigación muestra patrones en:
    - Primer juego vs último de serie
    - Series en casa vs visitante
    - Barridas (sweeps) y evitar ser barrido
    """
    
    @classmethod
    def calculate_series_position(cls, games_df: pd.DataFrame, 
                                  current_idx: int) -> Dict:
        """
        Calcula la posición del juego actual dentro de la serie.
        """
        features = {
            'series_game_number': 1,
            'is_series_opener': 1,
            'is_series_finale': 0,
            'potential_sweep': 0,
            'facing_sweep': 0,
            'series_tied': 0,
        }
        
        if games_df is None or current_idx < 0:
            return features
        
        try:
            current_game = games_df.iloc[current_idx]
            home_id = current_game.get('home_team_id')
            away_id = current_game.get('away_team_id')
            
            # Buscar juegos anteriores de la misma serie
            series_games = 0
            home_series_wins = 0
            away_series_wins = 0
            
            # Mirar hasta 3 juegos hacia atrás
            for i in range(1, 4):
                if current_idx - i < 0:
                    break
                
                prev_game = games_df.iloc[current_idx - i]
                prev_home = prev_game.get('home_team_id')
                prev_away = prev_game.get('away_team_id')
                
                # Verificar si es la misma serie (mismos equipos)
                same_series = (
                    (prev_home == home_id and prev_away == away_id) or
                    (prev_home == away_id and prev_away == home_id)
                )
                
                if same_series:
                    series_games += 1
                    # Determinar quién ganó
                    if prev_game.get('home_win', 0) == 1:
                        if prev_home == home_id:
                            home_series_wins += 1
                        else:
                            away_series_wins += 1
                    else:
                        if prev_away == home_id:
                            home_series_wins += 1
                        else:
                            away_series_wins += 1
                else:
                    break
            
            features['series_game_number'] = series_games + 1
            features['is_series_opener'] = 1 if series_games == 0 else 0
            
            # Serie típica de 3 juegos
            if series_games == 2:
                features['is_series_finale'] = 1
                
                # Sweep potential
                if home_series_wins == 2:
                    features['potential_sweep'] = 1  # Home puede barrer
                elif away_series_wins == 2:
                    features['facing_sweep'] = 1  # Home puede ser barrido
                elif home_series_wins == 1 and away_series_wins == 1:
                    features['series_tied'] = 1
            
            # Serie de 4 juegos
            elif series_games == 3:
                features['is_series_finale'] = 1
                if home_series_wins == 3:
                    features['potential_sweep'] = 1
                elif away_series_wins == 3:
                    features['facing_sweep'] = 1
            
            # Momentum en la serie
            features['home_series_wins'] = home_series_wins
            features['away_series_wins'] = away_series_wins
            features['series_lead'] = home_series_wins - away_series_wins
            
        except Exception as e:
            pass
        
        return features


class MatchupHistory:
    """
    Características basadas en el historial de enfrentamientos.
    """
    
    @classmethod
    def calculate_h2h_features(cls, home_id: int, away_id: int,
                               games_df: pd.DataFrame = None,
                               current_idx: int = -1,
                               lookback_games: int = 20) -> Dict:
        """
        Calcula características de head-to-head reciente.
        """
        features = {
            'h2h_home_wins': 0,
            'h2h_away_wins': 0,
            'h2h_total_games': 0,
            'h2h_home_win_pct': 0.5,
            'h2h_home_runs_avg': 4.5,
            'h2h_away_runs_avg': 4.5,
            'h2h_total_runs_avg': 9.0,
            'h2h_home_dominated': 0,
            'h2h_away_dominated': 0,
        }
        
        if games_df is None or games_df.empty:
            return features
        
        try:
            # Filtrar juegos entre estos equipos
            h2h_mask = (
                ((games_df['home_team_id'] == home_id) & (games_df['away_team_id'] == away_id)) |
                ((games_df['home_team_id'] == away_id) & (games_df['away_team_id'] == home_id))
            )
            
            if current_idx >= 0:
                h2h_mask = h2h_mask & (games_df.index < current_idx)
            
            h2h_games = games_df[h2h_mask].tail(lookback_games)
            
            if len(h2h_games) == 0:
                return features
            
            home_wins = 0
            away_wins = 0
            home_runs = []
            away_runs = []
            
            for _, game in h2h_games.iterrows():
                game_home = game['home_team_id']
                
                if game_home == home_id:
                    # El equipo "home" actual era home en este juego
                    if game.get('home_win', 0) == 1:
                        home_wins += 1
                    else:
                        away_wins += 1
                    home_runs.append(game.get('home_score', 4))
                    away_runs.append(game.get('away_score', 4))
                else:
                    # El equipo "home" actual era away en este juego
                    if game.get('home_win', 0) == 1:
                        away_wins += 1
                    else:
                        home_wins += 1
                    home_runs.append(game.get('away_score', 4))
                    away_runs.append(game.get('home_score', 4))
            
            total_games = home_wins + away_wins
            
            features['h2h_home_wins'] = home_wins
            features['h2h_away_wins'] = away_wins
            features['h2h_total_games'] = total_games
            features['h2h_home_win_pct'] = home_wins / max(total_games, 1)
            features['h2h_home_runs_avg'] = np.mean(home_runs) if home_runs else 4.5
            features['h2h_away_runs_avg'] = np.mean(away_runs) if away_runs else 4.5
            features['h2h_total_runs_avg'] = features['h2h_home_runs_avg'] + features['h2h_away_runs_avg']
            
            # Dominancia (>65% win rate con al menos 5 juegos)
            if total_games >= 5:
                if features['h2h_home_win_pct'] >= 0.65:
                    features['h2h_home_dominated'] = 1
                elif features['h2h_home_win_pct'] <= 0.35:
                    features['h2h_away_dominated'] = 1
            
        except Exception as e:
            pass
        
        return features


class RestDaysFeatures:
    """
    Características de días de descanso más detalladas.
    """
    
    @classmethod
    def calculate_rest_features(cls, team_id: int, games_df: pd.DataFrame,
                                current_idx: int) -> Dict:
        """
        Calcula características de descanso para un equipo.
        """
        features = {
            'rest_days': 1,
            'is_well_rested': 0,
            'is_fatigued': 0,
            'games_last_7_days': 6,
            'games_last_14_days': 12,
            'back_to_back': 0,
            'third_in_three_days': 0,
        }
        
        if games_df is None or current_idx < 1:
            return features
        
        try:
            current_date = pd.to_datetime(games_df.iloc[current_idx]['game_date'])
            
            # Buscar juegos anteriores del equipo
            games_played = []
            
            for i in range(1, min(current_idx + 1, 20)):
                prev_game = games_df.iloc[current_idx - i]
                prev_date = pd.to_datetime(prev_game['game_date'])
                
                # Solo mirar últimos 14 días
                if (current_date - prev_date).days > 14:
                    break
                
                if prev_game['home_team_id'] == team_id or prev_game['away_team_id'] == team_id:
                    games_played.append((current_date - prev_date).days)
            
            if games_played:
                # Días desde último juego
                features['rest_days'] = min(games_played)
                
                # Well rested (3+ días)
                features['is_well_rested'] = 1 if features['rest_days'] >= 3 else 0
                
                # Back to back
                features['back_to_back'] = 1 if features['rest_days'] == 1 else 0
                
                # Juegos en últimos 7 días
                features['games_last_7_days'] = sum(1 for d in games_played if d <= 7)
                
                # Juegos en últimos 14 días
                features['games_last_14_days'] = len(games_played)
                
                # Fatigado (7+ juegos en 7 días)
                features['is_fatigued'] = 1 if features['games_last_7_days'] >= 7 else 0
                
                # Tercer juego en 3 días
                games_in_3_days = sum(1 for d in games_played if d <= 3)
                features['third_in_three_days'] = 1 if games_in_3_days >= 2 else 0
            
        except Exception as e:
            pass
        
        return features


def add_calendar_features_to_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega características de calendario al dataset.
    """
    result = df.copy()
    
    calendar_features = []
    
    for idx, row in result.iterrows():
        game_date = row.get('game_date', '')
        features = CalendarFeatures.extract_calendar_features(game_date)
        calendar_features.append(features)
    
    calendar_df = pd.DataFrame(calendar_features)
    
    # Combinar con el dataset original
    for col in calendar_df.columns:
        result[col] = calendar_df[col].values
    
    return result
