"""
Feature Engineering Module
Módulo avanzado de ingeniería de características para maximizar el poder predictivo.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.preprocessing import PolynomialFeatures
from datetime import datetime


class AdvancedFeatureEngineer:
    """
    Ingeniería de características avanzada para predicción MLB.
    Incluye interacciones, transformaciones y features derivadas.
    """
    
    # Weights para diferentes factores basados en análisis empírico
    FACTOR_WEIGHTS = {
        'recent_form': 0.35,      # Forma reciente es muy importante
        'season_record': 0.25,    # Récord de temporada
        'pitching': 0.20,         # Pitching
        'home_advantage': 0.10,   # Ventaja de local
        'momentum': 0.10,         # Momentum/racha
    }
    
    @staticmethod
    def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Crea características de interacción entre variables.
        """
        result = df.copy()
        
        # === INTERACCIONES DE WIN PERCENTAGE ===
        if 'home_win_pct' in result.columns and 'away_win_pct' in result.columns:
            # Ratio de win%
            result['win_pct_ratio'] = result['home_win_pct'] / (result['away_win_pct'] + 0.001)
            
            # Producto (indica cuando ambos equipos son fuertes o débiles)
            result['win_pct_product'] = result['home_win_pct'] * result['away_win_pct']
            
            # Diferencia cuadrada (penaliza diferencias grandes)
            result['win_pct_diff_sq'] = result['win_pct_diff'] ** 2 if 'win_pct_diff' in result.columns else 0
        
        # === INTERACCIONES PYTHAGOREAN ===
        if 'home_pythag' in result.columns and 'away_pythag' in result.columns:
            result['pythag_ratio'] = result['home_pythag'] / (result['away_pythag'] + 0.001)
            result['pythag_product'] = result['home_pythag'] * result['away_pythag']
        
        # === COMBINACIÓN DE FACTORES ===
        # Momentum combinado con win%
        if 'home_momentum' in result.columns and 'home_win_pct' in result.columns:
            result['home_momentum_weighted'] = result['home_momentum'] * result['home_win_pct']
        
        if 'away_momentum' in result.columns and 'away_win_pct' in result.columns:
            result['away_momentum_weighted'] = result['away_momentum'] * result['away_win_pct']
        
        # === HOME/AWAY SPLITS INTERACTION ===
        if 'home_home_pct' in result.columns and 'away_away_pct' in result.columns:
            result['splits_interaction'] = result['home_home_pct'] * (1 - result['away_away_pct'])
        
        # === PARK FACTOR INTERACTIONS ===
        if 'park_runs_factor' in result.columns:
            # Ajustar runs esperadas por park factor
            if 'home_runs_per_game' in result.columns:
                result['home_runs_park_adj'] = result['home_runs_per_game'] * result['park_runs_factor']
            if 'away_runs_per_game' in result.columns:
                result['away_runs_park_adj'] = result['away_runs_per_game'] * result['park_runs_factor']
        
        return result
    
    @staticmethod
    def create_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Crea características basadas en tendencias.
        """
        result = df.copy()
        
        # === TENDENCIA DE FORMA ===
        # Comparar últimos 5 vs últimos 10 juegos
        if 'home_last_10_pct' in result.columns:
            # Si clutch ya existe, usarlo como tendencia
            if 'home_clutch' not in result.columns:
                result['home_clutch'] = 0
            
            # Tendencia positiva si clutch > 0
            result['home_trending_up'] = (result['home_clutch'] > 0).astype(int)
        
        if 'away_clutch' in result.columns:
            result['away_trending_up'] = (result['away_clutch'] > 0).astype(int)
        
        # === STREAK MOMENTUM ===
        if 'home_streak_value' in result.columns:
            # Racha larga (>3 juegos) indica fuerte momentum
            result['home_hot_streak'] = (result['home_streak_value'] >= 3).astype(int)
            result['home_cold_streak'] = (result['home_streak_value'] <= -3).astype(int)
        
        if 'away_streak_value' in result.columns:
            result['away_hot_streak'] = (result['away_streak_value'] >= 3).astype(int)
            result['away_cold_streak'] = (result['away_streak_value'] <= -3).astype(int)
        
        return result
    
    @staticmethod
    def create_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Crea características categóricas basadas en umbrales.
        """
        result = df.copy()
        
        # === CLASIFICACIÓN DE EQUIPOS ===
        if 'home_win_pct' in result.columns:
            # Equipo élite (>60%), bueno (50-60%), malo (<50%)
            result['home_is_elite'] = (result['home_win_pct'] >= 0.600).astype(int)
            result['home_is_good'] = ((result['home_win_pct'] >= 0.500) & (result['home_win_pct'] < 0.600)).astype(int)
            result['home_is_bad'] = (result['home_win_pct'] < 0.450).astype(int)
        
        if 'away_win_pct' in result.columns:
            result['away_is_elite'] = (result['away_win_pct'] >= 0.600).astype(int)
            result['away_is_good'] = ((result['away_win_pct'] >= 0.500) & (result['away_win_pct'] < 0.600)).astype(int)
            result['away_is_bad'] = (result['away_win_pct'] < 0.450).astype(int)
        
        # === MATCHUP TYPE ===
        if 'home_is_elite' in result.columns and 'away_is_elite' in result.columns:
            # Elite vs Elite
            result['elite_matchup'] = (result['home_is_elite'] & result['away_is_elite']).astype(int)
            # Elite vs Bad (missmatch)
            result['mismatch_home_fav'] = (result['home_is_elite'] & result['away_is_bad']).astype(int)
            result['mismatch_away_fav'] = (result['away_is_elite'] & result['home_is_bad']).astype(int)
        
        # === CLASIFICACIÓN DE DIFERENCIAS ===
        if 'win_pct_diff' in result.columns:
            # Juego cerrado vs dominante
            result['close_game'] = (abs(result['win_pct_diff']) < 0.05).astype(int)
            result['dominant_home'] = (result['win_pct_diff'] > 0.10).astype(int)
            result['dominant_away'] = (result['win_pct_diff'] < -0.10).astype(int)
        
        return result
    
    @staticmethod
    def create_composite_scores(df: pd.DataFrame) -> pd.DataFrame:
        """
        Crea scores compuestos que combinan múltiples factores.
        """
        result = df.copy()
        
        # === HOME TEAM COMPOSITE SCORE ===
        home_score_components = []
        
        if 'home_win_pct' in result.columns:
            # Normalizar a 0-1 y ponderar
            home_score_components.append(result['home_win_pct'] * 0.25)
        
        if 'home_pythag' in result.columns:
            home_score_components.append(result['home_pythag'] * 0.20)
        
        if 'home_last_10_pct' in result.columns:
            home_score_components.append(result['home_last_10_pct'] * 0.25)
        
        if 'home_home_pct' in result.columns:
            home_score_components.append(result['home_home_pct'] * 0.15)
        
        if 'home_momentum' in result.columns:
            # Normalizar momentum (-10 a 10 aprox) a 0-1
            momentum_norm = (result['home_momentum'] + 10) / 20
            momentum_norm = momentum_norm.clip(0, 1)
            home_score_components.append(momentum_norm * 0.15)
        
        if home_score_components:
            result['home_composite_score'] = sum(home_score_components)
        
        # === AWAY TEAM COMPOSITE SCORE ===
        away_score_components = []
        
        if 'away_win_pct' in result.columns:
            away_score_components.append(result['away_win_pct'] * 0.25)
        
        if 'away_pythag' in result.columns:
            away_score_components.append(result['away_pythag'] * 0.20)
        
        if 'away_last_10_pct' in result.columns:
            away_score_components.append(result['away_last_10_pct'] * 0.25)
        
        if 'away_away_pct' in result.columns:
            away_score_components.append(result['away_away_pct'] * 0.15)
        
        if 'away_momentum' in result.columns:
            momentum_norm = (result['away_momentum'] + 10) / 20
            momentum_norm = momentum_norm.clip(0, 1)
            away_score_components.append(momentum_norm * 0.15)
        
        if away_score_components:
            result['away_composite_score'] = sum(away_score_components)
        
        # === COMPOSITE SCORE DIFFERENCE ===
        if 'home_composite_score' in result.columns and 'away_composite_score' in result.columns:
            result['composite_score_diff'] = result['home_composite_score'] - result['away_composite_score']
            
            # Ajustar por ventaja de local (~4%)
            result['composite_score_diff_adj'] = result['composite_score_diff'] + 0.04
        
        return result
    
    @staticmethod
    def create_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Crea características relacionadas con volatilidad/variabilidad.
        """
        result = df.copy()
        
        # === VOLATILIDAD DE CARRERAS ===
        if 'home_runs_std' in result.columns and 'away_runs_std' in result.columns:
            # Alta volatilidad = más incertidumbre
            result['total_volatility'] = result['home_runs_std'] + result['away_runs_std']
            result['volatility_diff'] = result['home_runs_std'] - result['away_runs_std']
            
            # Flag de juego volátil
            result['high_volatility_game'] = (result['total_volatility'] > 5).astype(int)
        
        # === CONSISTENCIA ===
        # Equipo consistente tiene menor std
        if 'home_runs_std' in result.columns:
            result['home_consistent'] = (result['home_runs_std'] < 2.5).astype(int)
        
        if 'away_runs_std' in result.columns:
            result['away_consistent'] = (result['away_runs_std'] < 2.5).astype(int)
        
        return result
    
    @classmethod
    def engineer_all_features(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica toda la ingeniería de características.
        """
        result = df.copy()
        
        # Aplicar todas las transformaciones
        result = cls.create_interaction_features(result)
        result = cls.create_rolling_features(result)
        result = cls.create_categorical_features(result)
        result = cls.create_composite_scores(result)
        result = cls.create_volatility_features(result)
        
        return result
    
    @staticmethod
    def get_feature_groups() -> Dict[str, List[str]]:
        """
        Retorna grupos de características para análisis.
        """
        return {
            'win_pct': [
                'home_win_pct', 'away_win_pct', 'win_pct_diff',
                'win_pct_ratio', 'win_pct_product', 'win_pct_diff_sq'
            ],
            'pythag': [
                'home_pythag', 'away_pythag', 'pythag_diff',
                'pythag_ratio', 'pythag_product'
            ],
            'momentum': [
                'home_momentum', 'away_momentum', 'momentum_diff',
                'home_momentum_weighted', 'away_momentum_weighted',
                'home_hot_streak', 'away_hot_streak',
                'home_cold_streak', 'away_cold_streak'
            ],
            'splits': [
                'home_home_pct', 'away_away_pct', 'home_away_advantage',
                'home_home_boost', 'away_away_boost', 'splits_interaction'
            ],
            'composite': [
                'home_composite_score', 'away_composite_score',
                'composite_score_diff', 'composite_score_diff_adj'
            ],
            'categorical': [
                'home_is_elite', 'away_is_elite',
                'home_is_good', 'away_is_good',
                'home_is_bad', 'away_is_bad',
                'elite_matchup', 'mismatch_home_fav', 'mismatch_away_fav',
                'close_game', 'dominant_home', 'dominant_away'
            ],
            'volatility': [
                'home_runs_std', 'away_runs_std',
                'total_volatility', 'volatility_diff',
                'high_volatility_game',
                'home_consistent', 'away_consistent'
            ],
            'park': [
                'park_runs_factor', 'park_hr_factor', 'park_hits_factor',
                'is_dome', 'home_runs_park_adj', 'away_runs_park_adj'
            ],
            'travel': [
                'travel_distance', 'travel_fatigue'
            ]
        }


def enhance_features_for_training(df: pd.DataFrame) -> pd.DataFrame:
    """
    Función de conveniencia para mejorar dataset de entrenamiento.
    """
    engineer = AdvancedFeatureEngineer()
    return engineer.engineer_all_features(df)
