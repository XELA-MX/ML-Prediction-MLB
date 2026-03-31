"""
Advanced MLB Prediction Model
Modelo avanzado con stacking, calibración y más features.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold,
    GridSearchCV, TimeSeriesSplit
)
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    StackingClassifier, ExtraTreesClassifier, AdaBoostClassifier
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, brier_score_loss, log_loss, classification_report
)
from sklearn.feature_selection import SelectFromModel, RFE
import warnings
warnings.filterwarnings('ignore')

try:
    from src.feature_engineering import AdvancedFeatureEngineer
    HAS_FEATURE_ENG = True
except ImportError:
    HAS_FEATURE_ENG = False

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False


class AdvancedMLBModel:
    """
    Modelo avanzado de predicción MLB con:
    - Stacking ensemble
    - Calibración de probabilidades
    - Feature selection automático
    - Backtesting temporal
    """
    
    # Features principales ordenadas por importancia típica
    CORE_FEATURES = [
        # Win percentages
        'home_win_pct', 'away_win_pct', 'win_pct_diff',
        'home_home_pct', 'away_away_pct', 'home_away_advantage',
        
        # Run differential
        'home_run_diff', 'away_run_diff', 'run_diff_diff',
        'home_runs_per_game', 'away_runs_per_game',
        'home_runs_allowed_per_game', 'away_runs_allowed_per_game',
        
        # Recent form
        'home_last_10_pct', 'away_last_10_pct', 'recent_form_diff',
        'home_last_10_wins', 'away_last_10_wins',
        
        # Streaks
        'home_streak_value', 'away_streak_value', 'streak_diff',
        
        # Season stats
        'home_season_win_pct', 'away_season_win_pct', 'season_win_pct_diff',
        
        # Record
        'home_wins', 'home_losses', 'away_wins', 'away_losses',
        'home_home_wins', 'home_home_losses',
        'away_away_wins', 'away_away_losses',
        
        # Pythagorean expectation
        'home_pythag', 'away_pythag', 'pythag_diff',
        
        # Momentum
        'home_momentum', 'away_momentum', 'momentum_diff',
        
        # Home/Away boost
        'home_home_boost', 'away_away_boost',
        
        # Clutch performance
        'home_clutch', 'away_clutch', 'clutch_diff',
        
        # Consistency
        'home_runs_std', 'away_runs_std',
    ]
    
    # Features de pitchers (si están disponibles)
    PITCHER_FEATURES = [
        'home_pitcher_era', 'away_pitcher_era', 'era_diff',
        'home_pitcher_whip', 'away_pitcher_whip', 'whip_diff',
        'home_pitcher_k_per_9', 'away_pitcher_k_per_9',
        'home_pitcher_bb_per_9', 'away_pitcher_bb_per_9',
        'home_pitcher_fip', 'away_pitcher_fip',
        'home_pitcher_wins', 'away_pitcher_wins',
        'fip_diff', 'xfip_diff',
        'k_pct_pitcher_diff', 'bb_pct_pitcher_diff',
    ]
    
    # Features avanzadas
    ADVANCED_FEATURES = [
        # Park factors
        'park_runs_factor', 'park_hr_factor', 'park_hits_factor',
        'is_dome',
        
        # Travel
        'travel_distance', 'travel_fatigue',
        
        # Bullpen
        'home_bullpen_era', 'away_bullpen_era', 'bullpen_era_diff',
        
        # Batting avanzado
        'woba_diff', 'ops_diff', 'iso_diff',
        'home_batting_woba', 'away_batting_woba',
        'home_batting_ops', 'away_batting_ops',
    ]
    
    # Features de calendario
    CALENDAR_FEATURES = [
        'day_of_week', 'is_weekend', 'is_weekday',
        'expected_home_adv', 'month', 'month_factor',
        'season_phase', 'is_early_season', 'is_mid_season', 'is_late_season',
        'near_allstar_break', 'september_callups',
    ]
    
    # Features de lesiones (Injury Report)
    INJURY_FEATURES = [
        'home_injury_score', 'away_injury_score', 'injury_score_diff',
        'home_il_count', 'away_il_count', 'il_count_diff',
        'home_pitchers_il', 'away_pitchers_il', 'pitchers_il_diff',
        'home_injury_disadvantage', 'away_injury_disadvantage',
        'both_healthy', 'both_injured',
    ]
    
    # Features de días de descanso y bullpen
    REST_BULLPEN_FEATURES = [
        'home_pitcher_rest_days', 'away_pitcher_rest_days', 'rest_days_diff',
        'home_rest_impact', 'away_rest_impact', 'rest_impact_diff',
        'home_well_rested', 'away_well_rested',
        'home_short_rest', 'away_short_rest',
        'rest_advantage_home', 'rest_advantage_away',
        'home_bullpen_innings_3d', 'away_bullpen_innings_3d', 'bullpen_innings_diff',
        'home_bullpen_fatigue', 'away_bullpen_fatigue', 'bullpen_fatigue_diff',
        'home_bullpen_rested', 'away_bullpen_rested',
        'home_bullpen_tired', 'away_bullpen_tired',
    ]
    
    # Features de clima
    WEATHER_FEATURES = [
        'is_dome', 'temperature', 'wind_speed',
        'temp_impact', 'wind_impact', 'weather_runs_factor',
        'extreme_weather',
    ]
    
    # Features de contexto del juego
    CONTEXT_FEATURES = [
        # Pitcher handedness
        'home_pitcher_lefty', 'away_pitcher_lefty',
        'both_righties', 'both_lefties', 'lefty_vs_righty',
        # Bullpen quality
        'home_bullpen_era', 'away_bullpen_era', 'bullpen_era_diff',
        'home_bullpen_quality', 'away_bullpen_quality', 'bullpen_quality_diff',
        'home_elite_bullpen', 'away_elite_bullpen',
        # Day/Night
        'is_day_game', 'is_night_game',
        # Umpire
        'umpire_pitcher_friendly', 'umpire_hitter_friendly', 'umpire_runs_factor',
    ]
    
    def __init__(self, model_dir: str = None):
        self.model_dir = model_dir or os.path.join(os.path.dirname(__file__), '..', 'models')
        os.makedirs(self.model_dir, exist_ok=True)
        
        self.scaler = RobustScaler()  # Más robusto a outliers
        self.model = None
        self.calibrated_model = None
        self.feature_selector = None
        self.selected_features = []
        self.feature_importance = {}
        self.model_metrics = {}
        self.is_trained = False
        self.backtesting_results = {}
        
        self._load_model()
    
    def _create_base_estimators(self) -> List[Tuple]:
        """Crea los estimadores base para el stacking."""
        estimators = []
        
        # Random Forest - Robusto y estable
        estimators.append(('rf', RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=4,
            max_features='sqrt',
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )))
        
        # Extra Trees - Más varianza, menos bias
        estimators.append(('et', ExtraTreesClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=-1
        )))
        
        # Gradient Boosting - Bueno en patrones complejos
        estimators.append(('gb', GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_split=10,
            random_state=42
        )))
        
        # XGBoost
        if HAS_XGBOOST:
            estimators.append(('xgb', XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss',
                n_jobs=-1
            )))
        
        # LightGBM
        if HAS_LIGHTGBM:
            estimators.append(('lgbm', LGBMClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                verbose=-1,
                n_jobs=-1
            )))
        
        # Logistic Regression - Lineal, interpretable
        estimators.append(('lr', LogisticRegression(
            C=0.5,
            max_iter=2000,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )))
        
        return estimators
    
    def _create_stacking_model(self) -> StackingClassifier:
        """Crea el modelo de stacking."""
        base_estimators = self._create_base_estimators()
        
        # Meta-learner
        meta_learner = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42
        )
        
        return StackingClassifier(
            estimators=base_estimators,
            final_estimator=meta_learner,
            cv=5,
            stack_method='predict_proba',
            passthrough=False,
            n_jobs=-1
        )
    
    def _select_features(self, X: pd.DataFrame, y: np.ndarray) -> List[str]:
        """Selecciona las mejores características con control de multicolinealidad."""
        print("Seleccionando características...")
        
        all_features = list(X.columns)
        
        # Usar un modelo simple para feature importance
        selector_model = RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_split=20,
            random_state=42,
            n_jobs=-1
        )
        
        selector_model.fit(X, y)
        
        # Obtener importancias
        importances = pd.DataFrame({
            'feature': all_features,
            'importance': selector_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Seleccionar top features pero evitar redundancia
        # Tomar top 25-30 features para balance entre señal y ruido
        max_features = min(30, len(all_features))
        selected = importances.head(max_features)['feature'].tolist()
        
        # Eliminar features altamente correlacionadas
        selected = self._remove_correlated_features(X[selected], selected, threshold=0.90)
        
        # Asegurar mínimo de features
        if len(selected) < 15:
            selected = importances.head(20)['feature'].tolist()
        
        print(f"Seleccionadas {len(selected)} de {len(all_features)} características")
        
        return selected
    
    def _remove_correlated_features(self, X: pd.DataFrame, features: List[str], 
                                    threshold: float = 0.90) -> List[str]:
        """Elimina features altamente correlacionadas."""
        try:
            corr_matrix = X.corr().abs()
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            
            to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
            
            # Mantener features no correlacionadas
            selected = [f for f in features if f not in to_drop]
            
            if to_drop:
                print(f"   Eliminadas {len(to_drop)} features correlacionadas (>{threshold*100:.0f}%)")
            
            return selected
        except:
            return features
    
    def _engineer_advanced_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Crea características avanzadas adicionales."""
        result = df.copy()
        
        # Usar módulo avanzado de feature engineering si está disponible
        if HAS_FEATURE_ENG:
            result = AdvancedFeatureEngineer.engineer_all_features(result)
            return result
        
        # Fallback: ingeniería básica
        # Diferencias de ERA (si existen)
        if 'home_pitcher_era' in result.columns and 'away_pitcher_era' in result.columns:
            result['era_diff'] = result['away_pitcher_era'] - result['home_pitcher_era']
            result['era_advantage'] = (result['era_diff'] > 0).astype(int)
        
        # Diferencias de WHIP
        if 'home_pitcher_whip' in result.columns and 'away_pitcher_whip' in result.columns:
            result['whip_diff'] = result['away_pitcher_whip'] - result['home_pitcher_whip']
        
        # Momentum (combinación de racha y forma reciente)
        if 'home_streak_value' in result.columns and 'home_last_10_pct' in result.columns:
            result['home_momentum'] = (
                result['home_streak_value'] * 0.3 + 
                result['home_last_10_pct'] * 10 * 0.7
            )
        
        if 'away_streak_value' in result.columns and 'away_last_10_pct' in result.columns:
            result['away_momentum'] = (
                result['away_streak_value'] * 0.3 + 
                result['away_last_10_pct'] * 10 * 0.7
            )
        
        if 'home_momentum' in result.columns and 'away_momentum' in result.columns:
            result['momentum_diff'] = result['home_momentum'] - result['away_momentum']
        
        # Pythagorean expectation (si hay runs)
        if 'home_runs_per_game' in result.columns and 'home_runs_allowed_per_game' in result.columns:
            rs = result['home_runs_per_game']
            ra = result['home_runs_allowed_per_game']
            result['home_pythag'] = (rs ** 1.83) / ((rs ** 1.83) + (ra ** 1.83) + 0.001)
        
        if 'away_runs_per_game' in result.columns and 'away_runs_allowed_per_game' in result.columns:
            rs = result['away_runs_per_game']
            ra = result['away_runs_allowed_per_game']
            result['away_pythag'] = (rs ** 1.83) / ((rs ** 1.83) + (ra ** 1.83) + 0.001)
        
        if 'home_pythag' in result.columns and 'away_pythag' in result.columns:
            result['pythag_diff'] = result['home_pythag'] - result['away_pythag']
        
        # Home/Away splits advantage
        if 'home_home_pct' in result.columns and 'home_win_pct' in result.columns:
            result['home_home_boost'] = result['home_home_pct'] - result['home_win_pct']
        
        if 'away_away_pct' in result.columns and 'away_win_pct' in result.columns:
            result['away_away_boost'] = result['away_away_pct'] - result['away_win_pct']
        
        return result
    
    def _prepare_features(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Prepara las características para el modelo."""
        # Determinar features disponibles
        all_features = (self.CORE_FEATURES + self.PITCHER_FEATURES + 
                       self.ADVANCED_FEATURES + self.CALENDAR_FEATURES +
                       self.INJURY_FEATURES + self.REST_BULLPEN_FEATURES +
                       self.WEATHER_FEATURES + self.CONTEXT_FEATURES)
        available = [f for f in all_features if f in data.columns]
        
        # Agregar features engineered
        engineered = [c for c in data.columns if c.endswith(('_diff', '_advantage', '_boost', '_momentum', '_pythag'))]
        available = list(set(available + engineered))
        
        X = data[available].copy()
        
        # Imputar valores faltantes
        for col in X.columns:
            if X[col].isna().any():
                if 'pct' in col or 'pythag' in col:
                    X[col] = X[col].fillna(0.5)
                elif 'diff' in col:
                    X[col] = X[col].fillna(0)
                else:
                    X[col] = X[col].fillna(X[col].median())
        
        # Reemplazar infinitos
        X = X.replace([np.inf, -np.inf], 0)
        
        return X, available
    
    def train(self, data: pd.DataFrame, target_col: str = 'home_win',
              use_calibration: bool = True, run_backtesting: bool = True) -> Dict:
        """
        Entrena el modelo con datos históricos.
        
        Args:
            data: DataFrame con características y target
            target_col: Nombre de la columna objetivo
            use_calibration: Usar calibración de probabilidades
            run_backtesting: Ejecutar backtesting temporal
        """
        print("=" * 60)
        print("ENTRENANDO MODELO AVANZADO MLB")
        print("=" * 60)
        
        # Feature engineering
        print("\n1. Ingeniería de características...")
        data = self._engineer_advanced_features(data)
        
        # Preparar features
        X, available_features = self._prepare_features(data)
        y = data[target_col].values
        
        print(f"   Características disponibles: {len(available_features)}")
        print(f"   Muestras totales: {len(y)}")
        print(f"   Balance de clases: {np.bincount(y.astype(int))}")
        
        # Feature selection
        print("\n2. Selección de características...")
        self.selected_features = self._select_features(X, y)
        X = X[self.selected_features]
        
        # Split temporal (los últimos 20% para test)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        print(f"\n3. División de datos:")
        print(f"   Train: {len(X_train)} | Test: {len(X_test)}")
        
        # Escalar
        print("\n4. Escalando características...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Entrenar modelo stacking
        print("\n5. Entrenando modelo Stacking Ensemble...")
        self.model = self._create_stacking_model()
        self.model.fit(X_train_scaled, y_train)
        
        # Calibrar probabilidades
        if use_calibration:
            print("\n6. Calibrando probabilidades...")
            self.calibrated_model = CalibratedClassifierCV(
                self.model, method='isotonic', cv=3
            )
            self.calibrated_model.fit(X_train_scaled, y_train)
        
        # Evaluar
        print("\n7. Evaluando modelo...")
        model_to_eval = self.calibrated_model if use_calibration else self.model
        
        y_pred = model_to_eval.predict(X_test_scaled)
        y_prob = model_to_eval.predict_proba(X_test_scaled)[:, 1]
        
        self.model_metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_prob),
            'brier_score': brier_score_loss(y_test, y_prob),
            'log_loss': log_loss(y_test, y_prob),
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'features_used': self.selected_features,
            'trained_date': datetime.now().isoformat(),
            'calibrated': use_calibration
        }
        
        # Cross-validation (paralelo)
        print("\n8. Cross-validation...")
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
        self.model_metrics['cv_roc_auc_mean'] = cv_scores.mean()
        self.model_metrics['cv_roc_auc_std'] = cv_scores.std()
        
        # Feature importance
        self._calculate_feature_importance()
        
        # Backtesting
        if run_backtesting:
            print("\n9. Ejecutando backtesting temporal...")
            self.backtesting_results = self._run_backtesting(X, y)
            self.model_metrics['backtesting'] = self.backtesting_results
        
        self.is_trained = True
        self._save_model()
        
        # Imprimir resultados
        print("\n" + "=" * 60)
        print("RESULTADOS DEL ENTRENAMIENTO")
        print("=" * 60)
        print(f"Accuracy:     {self.model_metrics['accuracy']:.4f}")
        print(f"ROC-AUC:      {self.model_metrics['roc_auc']:.4f}")
        print(f"Brier Score:  {self.model_metrics['brier_score']:.4f}")
        print(f"CV ROC-AUC:   {self.model_metrics['cv_roc_auc_mean']:.4f} ± {self.model_metrics['cv_roc_auc_std']:.4f}")
        
        if run_backtesting:
            print(f"\nBacktesting ROI: {self.backtesting_results.get('total_roi', 0):.2f}%")
        
        print("=" * 60)
        
        return self.model_metrics
    
    def _run_backtesting(self, X: pd.DataFrame, y: np.ndarray, 
                        initial_bankroll: float = 1000,
                        bet_threshold: float = 0.55) -> Dict:
        """Ejecuta backtesting temporal del modelo."""
        results = {
            'periods': [],
            'total_bets': 0,
            'winning_bets': 0,
            'total_profit': 0,
            'total_roi': 0
        }
        
        # Usar TimeSeriesSplit para backtesting
        tscv = TimeSeriesSplit(n_splits=5)
        
        bankroll = initial_bankroll
        all_bets = []
        
        for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Escalar
            scaler = RobustScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Entrenar modelo simple para backtesting
            model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
            model.fit(X_train_scaled, y_train)
            
            # Predecir
            probs = model.predict_proba(X_test_scaled)[:, 1]
            
            # Simular apuestas
            period_bets = 0
            period_wins = 0
            period_profit = 0
            
            for prob, actual in zip(probs, y_test):
                # Solo apostar si la probabilidad supera el threshold
                if prob >= bet_threshold:
                    bet_amount = bankroll * 0.02  # 2% del bankroll
                    
                    if actual == 1:  # Ganó el home (predijimos correctamente)
                        profit = bet_amount * 0.9  # Odds -110 típicas
                        period_wins += 1
                    else:
                        profit = -bet_amount
                    
                    period_profit += profit
                    period_bets += 1
                    bankroll += profit
                    
                    all_bets.append({
                        'probability': prob,
                        'actual': actual,
                        'profit': profit
                    })
                
                elif prob <= (1 - bet_threshold):  # Apostar al away
                    bet_amount = bankroll * 0.02
                    
                    if actual == 0:  # Ganó el away
                        profit = bet_amount * 0.9
                        period_wins += 1
                    else:
                        profit = -bet_amount
                    
                    period_profit += profit
                    period_bets += 1
                    bankroll += profit
                    
                    all_bets.append({
                        'probability': 1 - prob,
                        'actual': 1 - actual,
                        'profit': profit
                    })
            
            results['periods'].append({
                'fold': fold + 1,
                'bets': period_bets,
                'wins': period_wins,
                'win_rate': period_wins / max(period_bets, 1),
                'profit': round(period_profit, 2),
                'ending_bankroll': round(bankroll, 2)
            })
            
            results['total_bets'] += period_bets
            results['winning_bets'] += period_wins
        
        results['total_profit'] = round(bankroll - initial_bankroll, 2)
        results['total_roi'] = round((bankroll - initial_bankroll) / initial_bankroll * 100, 2)
        results['final_bankroll'] = round(bankroll, 2)
        results['win_rate'] = results['winning_bets'] / max(results['total_bets'], 1)
        
        return results
    
    def _calculate_feature_importance(self):
        """Calcula importancia de características."""
        try:
            # Obtener importancias del Random Forest del stacking
            rf = self.model.named_estimators_['rf']
            importances = rf.feature_importances_
            
            self.feature_importance = dict(zip(self.selected_features, importances))
            self.feature_importance = dict(sorted(
                self.feature_importance.items(),
                key=lambda x: x[1],
                reverse=True
            ))
        except Exception as e:
            print(f"Error calculando importancia: {e}")
    
    def predict(self, features: Dict) -> Dict:
        """Predice el resultado de un juego."""
        if not self.is_trained:
            return self._heuristic_prediction(features)
        
        # Preparar datos
        df = pd.DataFrame([features])
        df = self._engineer_advanced_features(df)
        
        # Usar solo las features seleccionadas
        missing_features = [f for f in self.selected_features if f not in df.columns]
        for f in missing_features:
            df[f] = 0.5 if 'pct' in f else 0
        
        X = df[self.selected_features]
        X = X.fillna(0).replace([np.inf, -np.inf], 0)
        
        # Escalar
        X_scaled = self.scaler.transform(X)
        
        # Predecir
        model = self.calibrated_model if self.calibrated_model else self.model
        probabilities = model.predict_proba(X_scaled)[0]
        
        home_prob = probabilities[1]
        away_prob = probabilities[0]
        
        # Determinar ganador
        if home_prob >= 0.5:
            predicted_winner = features.get('home_team', 'Home Team')
            winner_prob = home_prob
        else:
            predicted_winner = features.get('away_team', 'Away Team')
            winner_prob = away_prob
        
        # Calcular métricas
        confidence = abs(home_prob - 0.5) * 2
        edge = abs(winner_prob - 0.5)
        risk_level, risk_message = self._calculate_risk(winner_prob)
        
        return {
            'predicted_winner': predicted_winner,
            'home_team': features.get('home_team', 'Home'),
            'away_team': features.get('away_team', 'Away'),
            'home_win_probability': round(home_prob * 100, 1),
            'away_win_probability': round(away_prob * 100, 1),
            'winner_probability': round(winner_prob * 100, 1),
            'confidence': round(confidence * 100, 1),
            'edge': round(edge * 100, 1),
            'risk_level': risk_level,
            'risk_message': risk_message,
            'should_bet': risk_level in ['LOW', 'MEDIUM', 'VERY_LOW'],
            'bet_recommendation': self._get_bet_recommendation(winner_prob, risk_level),
            'model_calibrated': self.calibrated_model is not None
        }
    
    def _heuristic_prediction(self, features: Dict) -> Dict:
        """Predicción basada en heurísticas cuando no hay modelo."""
        home_pct = features.get('home_win_pct', 0.5)
        away_pct = features.get('away_win_pct', 0.5)
        
        # Ajustes
        home_advantage = 0.04
        recent_weight = 0.3
        
        home_recent = features.get('home_last_10_pct', 0.5)
        away_recent = features.get('away_last_10_pct', 0.5)
        
        home_score = (home_pct * (1 - recent_weight) + home_recent * recent_weight) + home_advantage
        away_score = away_pct * (1 - recent_weight) + away_recent * recent_weight
        
        total = home_score + away_score
        home_prob = home_score / total if total > 0 else 0.54
        home_prob = min(max(home_prob, 0.35), 0.65)
        
        away_prob = 1 - home_prob
        
        if home_prob >= 0.5:
            predicted_winner = features.get('home_team', 'Home')
            winner_prob = home_prob
        else:
            predicted_winner = features.get('away_team', 'Away')
            winner_prob = away_prob
        
        confidence = abs(home_prob - 0.5) * 2
        risk_level, risk_message = self._calculate_risk(winner_prob)
        
        return {
            'predicted_winner': predicted_winner,
            'home_team': features.get('home_team', 'Home'),
            'away_team': features.get('away_team', 'Away'),
            'home_win_probability': round(home_prob * 100, 1),
            'away_win_probability': round(away_prob * 100, 1),
            'winner_probability': round(winner_prob * 100, 1),
            'confidence': round(confidence * 100, 1),
            'edge': round(abs(winner_prob - 0.5) * 100, 1),
            'risk_level': risk_level,
            'risk_message': risk_message,
            'should_bet': risk_level in ['LOW', 'MEDIUM'],
            'bet_recommendation': self._get_bet_recommendation(winner_prob, risk_level),
            'using_heuristics': True
        }
    
    def _calculate_risk(self, probability: float) -> Tuple[str, str]:
        """Calcula nivel de riesgo basado en probabilidad."""
        if 0.48 <= probability <= 0.52:
            return ('COIN_FLIP', '50-50: NO APOSTAR - Es lanzar una moneda')
        elif 0.46 <= probability <= 0.54:
            return ('EXTREME', 'RIESGO EXTREMO: Evitar completamente')
        elif 0.44 <= probability <= 0.56:
            return ('VERY_HIGH', 'RIESGO MUY ALTO: No recomendado')
        elif 0.42 <= probability <= 0.58:
            return ('HIGH', 'RIESGO ALTO: Precaucion extrema')
        elif 0.38 <= probability <= 0.62:
            return ('MEDIUM', 'RIESGO MEDIO: Apuesta conservadora')
        elif 0.32 <= probability <= 0.68:
            return ('LOW', 'RIESGO BAJO: Buena oportunidad')
        else:
            return ('VERY_LOW', 'EXCELENTE: Apuesta fuerte recomendada')
    
    def _get_bet_recommendation(self, probability: float, risk_level: str) -> str:
        """Genera recomendación de apuesta."""
        recommendations = {
            'COIN_FLIP': "NO APOSTAR - Probabilidades iguales, cualquier resultado es posible",
            'EXTREME': "EVITAR - El edge es prácticamente inexistente",
            'VERY_HIGH': "SKIP - Solo apostar con información adicional",
            'HIGH': "PRECAUCION - Máximo 1% del bankroll si decides apostar",
            'MEDIUM': "CONSERVADOR - Apostar 1-2% del bankroll",
            'LOW': "RECOMENDADO - Apostar 2-3% del bankroll",
            'VERY_LOW': "FUERTE - Apostar 3-5% del bankroll"
        }
        return recommendations.get(risk_level, "Evaluar cuidadosamente")
    
    def _save_model(self):
        """Guarda el modelo."""
        try:
            joblib.dump(self.model, os.path.join(self.model_dir, 'advanced_model.joblib'))
            joblib.dump(self.scaler, os.path.join(self.model_dir, 'advanced_scaler.joblib'))
            
            if self.calibrated_model:
                joblib.dump(self.calibrated_model, os.path.join(self.model_dir, 'calibrated_model.joblib'))
            
            with open(os.path.join(self.model_dir, 'advanced_metrics.json'), 'w') as f:
                # Convertir a serializable
                metrics = {k: v for k, v in self.model_metrics.items() 
                          if not isinstance(v, (np.ndarray, np.generic))}
                json.dump(metrics, f, indent=2, default=str)
            
            with open(os.path.join(self.model_dir, 'selected_features.json'), 'w') as f:
                json.dump(self.selected_features, f)
            
            with open(os.path.join(self.model_dir, 'feature_importance.json'), 'w') as f:
                json.dump(self.feature_importance, f, indent=2)
            
            print(f"Modelo guardado en {self.model_dir}")
        except Exception as e:
            print(f"Error guardando modelo: {e}")
    
    def _load_model(self):
        """Carga modelo existente."""
        try:
            model_path = os.path.join(self.model_dir, 'advanced_model.joblib')
            scaler_path = os.path.join(self.model_dir, 'advanced_scaler.joblib')
            calibrated_path = os.path.join(self.model_dir, 'calibrated_model.joblib')
            features_path = os.path.join(self.model_dir, 'selected_features.json')
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                self.model = joblib.load(model_path)
                self.scaler = joblib.load(scaler_path)
                
                if os.path.exists(calibrated_path):
                    self.calibrated_model = joblib.load(calibrated_path)
                
                if os.path.exists(features_path):
                    with open(features_path, 'r') as f:
                        self.selected_features = json.load(f)
                
                metrics_path = os.path.join(self.model_dir, 'advanced_metrics.json')
                if os.path.exists(metrics_path):
                    with open(metrics_path, 'r') as f:
                        self.model_metrics = json.load(f)
                
                importance_path = os.path.join(self.model_dir, 'feature_importance.json')
                if os.path.exists(importance_path):
                    with open(importance_path, 'r') as f:
                        self.feature_importance = json.load(f)
                
                self.is_trained = True
                print("Modelo avanzado cargado exitosamente")
        except Exception as e:
            print(f"No se pudo cargar modelo avanzado: {e}")
    
    def get_model_info(self) -> Dict:
        """Retorna información del modelo."""
        return {
            'is_trained': self.is_trained,
            'model_type': 'Stacking Ensemble (RF + ET + GB + XGB + LGBM + LR)',
            'calibrated': self.calibrated_model is not None,
            'features_count': len(self.selected_features),
            'top_features': dict(list(self.feature_importance.items())[:10]),
            'metrics': self.model_metrics,
            'backtesting': self.backtesting_results
        }
