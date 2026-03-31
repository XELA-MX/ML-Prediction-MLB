"""
MLB Prediction Model
Modelo de Machine Learning para predicción de ganadores en la MLB.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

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


class MLBPredictionModel:
    """Modelo de predicción de ganadores MLB usando ensemble de múltiples algoritmos."""
    
    FEATURE_COLUMNS = [
        # Standings del equipo local
        'home_wins', 'home_losses', 'home_win_pct', 'home_run_differential',
        'home_home_wins', 'home_home_losses', 'home_streak',
        # Standings del equipo visitante
        'away_wins', 'away_losses', 'away_win_pct', 'away_run_differential',
        'away_away_wins', 'away_away_losses', 'away_streak',
        # Récord reciente
        'home_recent_win_pct', 'home_recent_run_diff',
        'away_recent_win_pct', 'away_recent_run_diff',
        # Pitcher local
        'home_pitcher_era', 'home_pitcher_whip', 'home_pitcher_k_per_9',
        'home_pitcher_bb_per_9', 'home_pitcher_hr_per_9',
        # Pitcher visitante
        'away_pitcher_era', 'away_pitcher_whip', 'away_pitcher_k_per_9',
        'away_pitcher_bb_per_9', 'away_pitcher_hr_per_9',
        # Head to Head
        'h2h_home_pct',
    ]
    
    def __init__(self, model_dir: str = None):
        self.model_dir = model_dir or os.path.join(os.path.dirname(__file__), '..', 'models')
        os.makedirs(self.model_dir, exist_ok=True)
        
        self.scaler = StandardScaler()
        self.model = None
        self.feature_importance = {}
        self.model_metrics = {}
        self.is_trained = False
        
        # Intentar cargar modelo existente
        self._load_model()
    
    def _create_ensemble(self) -> VotingClassifier:
        """Crea el ensemble de modelos."""
        estimators = [
            ('rf', RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )),
            ('gb', GradientBoostingClassifier(
                n_estimators=150,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )),
            ('lr', LogisticRegression(
                max_iter=1000,
                random_state=42
            ))
        ]
        
        if HAS_XGBOOST:
            estimators.append(('xgb', XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss'
            )))
        
        if HAS_LIGHTGBM:
            estimators.append(('lgbm', LGBMClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                verbose=-1
            )))
        
        return VotingClassifier(estimators=estimators, voting='soft')
    
    def _prepare_features(self, data: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """Prepara las características para el modelo."""
        available_features = [f for f in self.FEATURE_COLUMNS if f in data.columns]
        
        # Rellenar valores faltantes con valores por defecto
        X = data[available_features].copy()
        
        for col in X.columns:
            if X[col].dtype in ['float64', 'int64']:
                X[col] = X[col].fillna(X[col].median() if len(X[col].dropna()) > 0 else 0)
            else:
                X[col] = X[col].fillna(0)
        
        return X.values, available_features
    
    def _engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Crea características adicionales derivadas."""
        df = data.copy()
        
        # Diferencias entre equipos
        if 'home_win_pct' in df.columns and 'away_win_pct' in df.columns:
            df['win_pct_diff'] = df['home_win_pct'] - df['away_win_pct']
        
        if 'home_run_differential' in df.columns and 'away_run_differential' in df.columns:
            df['run_diff_diff'] = df['home_run_differential'] - df['away_run_differential']
        
        if 'home_pitcher_era' in df.columns and 'away_pitcher_era' in df.columns:
            df['era_diff'] = df['away_pitcher_era'] - df['home_pitcher_era']  # Invertido: menor ERA es mejor
        
        if 'home_recent_win_pct' in df.columns and 'away_recent_win_pct' in df.columns:
            df['recent_form_diff'] = df['home_recent_win_pct'] - df['away_recent_win_pct']
        
        return df
    
    def train(self, data: pd.DataFrame, target_column: str = 'home_win') -> Dict:
        """Entrena el modelo con datos históricos."""
        print("Preparando datos de entrenamiento...")
        
        # Ingeniar características
        data = self._engineer_features(data)
        
        # Preparar features
        X, used_features = self._prepare_features(data)
        y = data[target_column].values if target_column in data.columns else np.random.randint(0, 2, len(data))
        
        # Split de datos
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Escalar características
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Crear y entrenar modelo
        print("Entrenando ensemble de modelos...")
        self.model = self._create_ensemble()
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluar modelo
        y_pred = self.model.predict(X_test_scaled)
        y_prob = self.model.predict_proba(X_test_scaled)[:, 1]
        
        self.model_metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_prob),
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'features_used': used_features,
            'trained_date': datetime.now().isoformat()
        }
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5, scoring='accuracy')
        self.model_metrics['cv_mean'] = cv_scores.mean()
        self.model_metrics['cv_std'] = cv_scores.std()
        
        # Feature importance (del Random Forest)
        self._calculate_feature_importance(used_features)
        
        self.is_trained = True
        self._save_model()
        
        print(f"Modelo entrenado - Accuracy: {self.model_metrics['accuracy']:.3f}, ROC-AUC: {self.model_metrics['roc_auc']:.3f}")
        return self.model_metrics
    
    def _calculate_feature_importance(self, features: List[str]):
        """Calcula la importancia de las características."""
        try:
            rf_model = self.model.named_estimators_['rf']
            importance = rf_model.feature_importances_
            self.feature_importance = dict(zip(features, importance))
            self.feature_importance = dict(sorted(
                self.feature_importance.items(), 
                key=lambda x: x[1], 
                reverse=True
            ))
        except Exception as e:
            print(f"Error calculating feature importance: {e}")
            self.feature_importance = {}
    
    def predict(self, game_features: Dict) -> Dict:
        """
        Predice el resultado de un juego.
        
        Returns:
            Dict con predicción, probabilidad, confianza y nivel de riesgo.
        """
        if not self.is_trained and self.model is None:
            return self._default_prediction(game_features)
        
        # Crear DataFrame con las características del juego
        df = pd.DataFrame([game_features])
        df = self._engineer_features(df)
        
        # Preparar features
        X, _ = self._prepare_features(df)
        X_scaled = self.scaler.transform(X)
        
        # Predecir
        prediction = self.model.predict(X_scaled)[0]
        probabilities = self.model.predict_proba(X_scaled)[0]
        
        home_win_prob = probabilities[1]
        away_win_prob = probabilities[0]
        
        # Calcular confianza y nivel de riesgo
        confidence = abs(home_win_prob - 0.5) * 2  # 0 a 1
        
        # Determinar predicción y probabilidad del ganador predicho
        if home_win_prob >= 0.5:
            predicted_winner = game_features.get('home_team', 'Home Team')
            winner_prob = home_win_prob
        else:
            predicted_winner = game_features.get('away_team', 'Away Team')
            winner_prob = away_win_prob
        
        # Calcular nivel de riesgo
        risk_level, risk_message = self._calculate_risk(winner_prob, confidence)
        
        # Calcular edge (ventaja sobre la línea 50-50)
        edge = abs(winner_prob - 0.5)
        
        return {
            'predicted_winner': predicted_winner,
            'home_team': game_features.get('home_team', 'Home'),
            'away_team': game_features.get('away_team', 'Away'),
            'home_win_probability': round(home_win_prob * 100, 1),
            'away_win_probability': round(away_win_prob * 100, 1),
            'winner_probability': round(winner_prob * 100, 1),
            'confidence': round(confidence * 100, 1),
            'edge': round(edge * 100, 1),
            'risk_level': risk_level,
            'risk_message': risk_message,
            'should_bet': risk_level in ['LOW', 'MEDIUM'],
            'bet_recommendation': self._get_bet_recommendation(winner_prob, confidence, risk_level)
        }
    
    def _default_prediction(self, game_features: Dict) -> Dict:
        """Predicción por defecto cuando no hay modelo entrenado."""
        # Usar heurísticas simples basadas en win_pct
        home_win_pct = game_features.get('home_win_pct', 0.5)
        away_win_pct = game_features.get('away_win_pct', 0.5)
        
        # Ajuste por ventaja de local (+3-4%)
        home_advantage = 0.04
        
        # Calcular probabilidad simple
        total_pct = home_win_pct + away_win_pct
        if total_pct > 0:
            home_prob = (home_win_pct / total_pct) + home_advantage
            home_prob = min(max(home_prob, 0.35), 0.65)  # Limitar rango
        else:
            home_prob = 0.54  # Ligera ventaja de local por defecto
        
        away_prob = 1 - home_prob
        
        if home_prob >= 0.5:
            predicted_winner = game_features.get('home_team', 'Home Team')
            winner_prob = home_prob
        else:
            predicted_winner = game_features.get('away_team', 'Away Team')
            winner_prob = away_prob
        
        confidence = abs(home_prob - 0.5) * 2
        risk_level, risk_message = self._calculate_risk(winner_prob, confidence)
        
        return {
            'predicted_winner': predicted_winner,
            'home_team': game_features.get('home_team', 'Home'),
            'away_team': game_features.get('away_team', 'Away'),
            'home_win_probability': round(home_prob * 100, 1),
            'away_win_probability': round(away_prob * 100, 1),
            'winner_probability': round(winner_prob * 100, 1),
            'confidence': round(confidence * 100, 1),
            'edge': round(abs(winner_prob - 0.5) * 100, 1),
            'risk_level': risk_level,
            'risk_message': risk_message,
            'should_bet': risk_level in ['LOW', 'MEDIUM'],
            'bet_recommendation': self._get_bet_recommendation(winner_prob, confidence, risk_level),
            'using_heuristics': True
        }
    
    def _calculate_risk(self, probability: float, confidence: float) -> Tuple[str, str]:
        """
        Calcula el nivel de riesgo de una apuesta.
        
        Returns:
            Tuple de (nivel_riesgo, mensaje)
        """
        # Zona muerta (50-50): NO APOSTAR
        if probability < 0.52 and probability > 0.48:
            return ('COIN_FLIP', 'JUEGO 50-50: NO APOSTAR - Es como lanzar una moneda')

        if probability < 0.54 and probability > 0.46:
            return ('EXTREME', 'RIESGO EXTREMO: Probabilidades muy cercanas, evitar apuesta')

        if probability < 0.56 and probability > 0.44:
            return ('VERY_HIGH', 'RIESGO MUY ALTO: Edge mínimo, no recomendado')

        if probability < 0.58 and probability > 0.42:
            return ('HIGH', 'RIESGO ALTO: Edge pequeño, apostar con precaución')

        if probability < 0.62 and probability > 0.38:
            return ('MEDIUM', 'RIESGO MEDIO: Edge moderado, apuesta conservadora')

        if probability < 0.68 and probability > 0.32:
            return ('LOW', 'RIESGO BAJO: Buen edge, apuesta recomendada')

        return ('VERY_LOW', 'RIESGO MUY BAJO: Excelente edge, apuesta fuerte recomendada')
    
    def _get_bet_recommendation(self, probability: float, confidence: float, risk_level: str) -> str:
        """Genera recomendación de apuesta."""
        if risk_level == 'COIN_FLIP':
            return "NO APOSTAR - Este juego es prácticamente 50-50. Cualquier apuesta es como lanzar una moneda."

        if risk_level == 'EXTREME':
            return "EVITAR - Las probabilidades son demasiado cercanas para justificar el riesgo."

        if risk_level == 'VERY_HIGH':
            return "SKIP - El edge es mínimo. Solo considerar si tienes información adicional."

        if risk_level == 'HIGH':
            return "PRECAUCION - Si decides apostar, usa una unidad mínima (1% del bankroll)."

        if risk_level == 'MEDIUM':
            return "CONSERVADOR - Apuesta 1-2% del bankroll. El edge existe pero es moderado."

        if risk_level == 'LOW':
            return "RECOMENDADO - Apuesta 2-3% del bankroll. Buen valor identificado."

        return "FUERTE - Apuesta 3-5% del bankroll. Excelente oportunidad."
    
    def _save_model(self):
        """Guarda el modelo y sus componentes."""
        try:
            model_path = os.path.join(self.model_dir, 'mlb_model.joblib')
            scaler_path = os.path.join(self.model_dir, 'scaler.joblib')
            metrics_path = os.path.join(self.model_dir, 'metrics.json')
            importance_path = os.path.join(self.model_dir, 'feature_importance.json')
            
            joblib.dump(self.model, model_path)
            joblib.dump(self.scaler, scaler_path)
            
            with open(metrics_path, 'w') as f:
                json.dump(self.model_metrics, f, indent=2)
            
            with open(importance_path, 'w') as f:
                json.dump(self.feature_importance, f, indent=2)
            
            print(f"Modelo guardado en {self.model_dir}")
        except Exception as e:
            print(f"Error saving model: {e}")
    
    def _load_model(self):
        """Carga un modelo existente."""
        try:
            model_path = os.path.join(self.model_dir, 'mlb_model.joblib')
            scaler_path = os.path.join(self.model_dir, 'scaler.joblib')
            metrics_path = os.path.join(self.model_dir, 'metrics.json')
            importance_path = os.path.join(self.model_dir, 'feature_importance.json')
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                self.model = joblib.load(model_path)
                self.scaler = joblib.load(scaler_path)
                
                if os.path.exists(metrics_path):
                    with open(metrics_path, 'r') as f:
                        self.model_metrics = json.load(f)
                
                if os.path.exists(importance_path):
                    with open(importance_path, 'r') as f:
                        self.feature_importance = json.load(f)
                
                self.is_trained = True
                print("Modelo cargado exitosamente")
        except Exception as e:
            print(f"No se pudo cargar modelo existente: {e}")
            self.is_trained = False
    
    def get_model_info(self) -> Dict:
        """Retorna información del modelo."""
        return {
            'is_trained': self.is_trained,
            'metrics': self.model_metrics,
            'feature_importance': dict(list(self.feature_importance.items())[:10]),
            'model_type': 'Ensemble (RF + GB + LR + XGB + LGBM)' if HAS_XGBOOST else 'Ensemble (RF + GB + LR)'
        }
