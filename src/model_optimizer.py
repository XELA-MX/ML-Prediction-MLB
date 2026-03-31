"""
Model Optimizer Module
Optimización de hiperparámetros y validación del modelo.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import (
    RandomizedSearchCV, cross_val_score, StratifiedKFold, TimeSeriesSplit
)
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesClassifier, VotingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, make_scorer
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


class HyperparameterOptimizer:
    """
    Optimizador de hiperparámetros para modelos MLB.
    Usa RandomizedSearchCV para eficiencia.
    """
    
    # Espacios de búsqueda optimizados para MLB prediction
    PARAM_SPACES = {
        'rf': {
            'n_estimators': [200, 300, 400, 500],
            'max_depth': [8, 10, 12, 15, None],
            'min_samples_split': [5, 10, 15, 20],
            'min_samples_leaf': [2, 4, 6, 8],
            'max_features': ['sqrt', 'log2', 0.3, 0.5],
            'class_weight': ['balanced', 'balanced_subsample', None],
        },
        'gb': {
            'n_estimators': [150, 200, 250, 300],
            'max_depth': [4, 5, 6, 7, 8],
            'learning_rate': [0.03, 0.05, 0.08, 0.1],
            'subsample': [0.7, 0.8, 0.9],
            'min_samples_split': [10, 15, 20],
            'min_samples_leaf': [4, 6, 8],
        },
        'xgb': {
            'n_estimators': [200, 300, 400],
            'max_depth': [4, 5, 6, 7],
            'learning_rate': [0.03, 0.05, 0.08],
            'subsample': [0.7, 0.8, 0.9],
            'colsample_bytree': [0.6, 0.7, 0.8],
            'reg_alpha': [0, 0.1, 0.5],
            'reg_lambda': [0.5, 1.0, 2.0],
            'min_child_weight': [1, 3, 5],
        },
        'lgbm': {
            'n_estimators': [200, 300, 400],
            'max_depth': [4, 5, 6, 7, -1],
            'learning_rate': [0.03, 0.05, 0.08],
            'subsample': [0.7, 0.8, 0.9],
            'colsample_bytree': [0.6, 0.7, 0.8],
            'reg_alpha': [0, 0.1, 0.5],
            'reg_lambda': [0.5, 1.0, 2.0],
            'min_child_samples': [10, 20, 30],
        },
    }
    
    def __init__(self, n_iter: int = 30, cv: int = 5, n_jobs: int = -1):
        self.n_iter = n_iter
        self.cv = cv
        self.n_jobs = n_jobs
        self.best_params = {}
        self.best_scores = {}
    
    def optimize_random_forest(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Optimiza Random Forest."""
        print("Optimizando Random Forest...")
        
        model = RandomForestClassifier(random_state=42, n_jobs=self.n_jobs)
        
        search = RandomizedSearchCV(
            model,
            self.PARAM_SPACES['rf'],
            n_iter=self.n_iter,
            cv=self.cv,
            scoring='roc_auc',
            random_state=42,
            n_jobs=self.n_jobs
        )
        
        search.fit(X, y)
        
        self.best_params['rf'] = search.best_params_
        self.best_scores['rf'] = search.best_score_
        
        print(f"  Best ROC-AUC: {search.best_score_:.4f}")
        
        return search.best_params_
    
    def optimize_gradient_boosting(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Optimiza Gradient Boosting."""
        print("Optimizando Gradient Boosting...")
        
        model = GradientBoostingClassifier(random_state=42)
        
        search = RandomizedSearchCV(
            model,
            self.PARAM_SPACES['gb'],
            n_iter=self.n_iter,
            cv=self.cv,
            scoring='roc_auc',
            random_state=42,
            n_jobs=self.n_jobs
        )
        
        search.fit(X, y)
        
        self.best_params['gb'] = search.best_params_
        self.best_scores['gb'] = search.best_score_
        
        print(f"  Best ROC-AUC: {search.best_score_:.4f}")
        
        return search.best_params_
    
    def optimize_xgboost(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Optimiza XGBoost."""
        if not HAS_XGBOOST:
            return {}
        
        print("Optimizando XGBoost...")
        
        model = XGBClassifier(
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss',
            n_jobs=self.n_jobs
        )
        
        search = RandomizedSearchCV(
            model,
            self.PARAM_SPACES['xgb'],
            n_iter=self.n_iter,
            cv=self.cv,
            scoring='roc_auc',
            random_state=42,
            n_jobs=1  # XGBoost maneja su propio paralelismo
        )
        
        search.fit(X, y)
        
        self.best_params['xgb'] = search.best_params_
        self.best_scores['xgb'] = search.best_score_
        
        print(f"  Best ROC-AUC: {search.best_score_:.4f}")
        
        return search.best_params_
    
    def optimize_lightgbm(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Optimiza LightGBM."""
        if not HAS_LIGHTGBM:
            return {}
        
        print("Optimizando LightGBM...")
        
        model = LGBMClassifier(random_state=42, verbose=-1, n_jobs=self.n_jobs)
        
        search = RandomizedSearchCV(
            model,
            self.PARAM_SPACES['lgbm'],
            n_iter=self.n_iter,
            cv=self.cv,
            scoring='roc_auc',
            random_state=42,
            n_jobs=1
        )
        
        search.fit(X, y)
        
        self.best_params['lgbm'] = search.best_params_
        self.best_scores['lgbm'] = search.best_score_
        
        print(f"  Best ROC-AUC: {search.best_score_:.4f}")
        
        return search.best_params_
    
    def optimize_all(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Optimiza todos los modelos."""
        print("=" * 60)
        print("OPTIMIZACIÓN DE HIPERPARÁMETROS")
        print("=" * 60)
        
        self.optimize_random_forest(X, y)
        self.optimize_gradient_boosting(X, y)
        
        if HAS_XGBOOST:
            self.optimize_xgboost(X, y)
        
        if HAS_LIGHTGBM:
            self.optimize_lightgbm(X, y)
        
        print("\n" + "=" * 60)
        print("RESULTADOS DE OPTIMIZACIÓN")
        print("=" * 60)
        
        for model_name, score in self.best_scores.items():
            print(f"{model_name.upper()}: {score:.4f}")
        
        return self.best_params
    
    def create_optimized_ensemble(self) -> VotingClassifier:
        """Crea un ensemble con los mejores hiperparámetros."""
        estimators = []
        
        if 'rf' in self.best_params:
            rf = RandomForestClassifier(
                **self.best_params['rf'],
                random_state=42,
                n_jobs=-1
            )
            estimators.append(('rf', rf))
        
        if 'gb' in self.best_params:
            gb = GradientBoostingClassifier(
                **self.best_params['gb'],
                random_state=42
            )
            estimators.append(('gb', gb))
        
        if HAS_XGBOOST and 'xgb' in self.best_params:
            xgb = XGBClassifier(
                **self.best_params['xgb'],
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss',
                n_jobs=-1
            )
            estimators.append(('xgb', xgb))
        
        if HAS_LIGHTGBM and 'lgbm' in self.best_params:
            lgbm = LGBMClassifier(
                **self.best_params['lgbm'],
                random_state=42,
                verbose=-1,
                n_jobs=-1
            )
            estimators.append(('lgbm', lgbm))
        
        # Agregar Logistic Regression
        lr = LogisticRegression(
            C=0.5,
            max_iter=2000,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        estimators.append(('lr', lr))
        
        return VotingClassifier(estimators=estimators, voting='soft', n_jobs=-1)


class ModelValidator:
    """
    Validador de modelos con múltiples métricas.
    """
    
    @staticmethod
    def temporal_validation(model, X: np.ndarray, y: np.ndarray,
                           n_splits: int = 5) -> Dict:
        """
        Validación temporal (TimeSeriesSplit).
        Más realista para predicción de deportes.
        """
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        scores = {
            'roc_auc': [],
            'accuracy': [],
        }
        
        for train_idx, test_idx in tscv.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            model.fit(X_train, y_train)
            
            y_prob = model.predict_proba(X_test)[:, 1]
            y_pred = model.predict(X_test)
            
            scores['roc_auc'].append(roc_auc_score(y_test, y_prob))
            scores['accuracy'].append((y_pred == y_test).mean())
        
        return {
            'roc_auc_mean': np.mean(scores['roc_auc']),
            'roc_auc_std': np.std(scores['roc_auc']),
            'accuracy_mean': np.mean(scores['accuracy']),
            'accuracy_std': np.std(scores['accuracy']),
            'scores': scores
        }
    
    @staticmethod
    def stratified_validation(model, X: np.ndarray, y: np.ndarray,
                             n_splits: int = 5) -> Dict:
        """
        Validación estratificada (StratifiedKFold).
        Mantiene la proporción de clases.
        """
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        
        scores = {
            'roc_auc': [],
            'accuracy': [],
        }
        
        for train_idx, test_idx in skf.split(X, y):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            model.fit(X_train, y_train)
            
            y_prob = model.predict_proba(X_test)[:, 1]
            y_pred = model.predict(X_test)
            
            scores['roc_auc'].append(roc_auc_score(y_test, y_prob))
            scores['accuracy'].append((y_pred == y_test).mean())
        
        return {
            'roc_auc_mean': np.mean(scores['roc_auc']),
            'roc_auc_std': np.std(scores['roc_auc']),
            'accuracy_mean': np.mean(scores['accuracy']),
            'accuracy_std': np.std(scores['accuracy']),
            'scores': scores
        }
    
    @staticmethod
    def profit_simulation(model, X: np.ndarray, y: np.ndarray,
                         initial_bankroll: float = 1000,
                         bet_threshold: float = 0.55,
                         kelly_fraction: float = 0.25) -> Dict:
        """
        Simulación de ganancias con Kelly Criterion.
        """
        model.fit(X[:int(len(X)*0.7)], y[:int(len(y)*0.7)])
        
        X_test = X[int(len(X)*0.7):]
        y_test = y[int(len(y)*0.7):]
        
        probs = model.predict_proba(X_test)[:, 1]
        
        bankroll = initial_bankroll
        bets = 0
        wins = 0
        
        for prob, actual in zip(probs, y_test):
            if prob >= bet_threshold:
                # Kelly fraction bet
                edge = prob - 0.5
                kelly_bet = (edge * 2) * kelly_fraction
                bet_size = max(0.01, min(kelly_bet, 0.05)) * bankroll
                
                if actual == 1:
                    bankroll += bet_size * 0.9  # -110 odds
                    wins += 1
                else:
                    bankroll -= bet_size
                
                bets += 1
            
            elif prob <= (1 - bet_threshold):
                edge = (1 - prob) - 0.5
                kelly_bet = (edge * 2) * kelly_fraction
                bet_size = max(0.01, min(kelly_bet, 0.05)) * bankroll
                
                if actual == 0:
                    bankroll += bet_size * 0.9
                    wins += 1
                else:
                    bankroll -= bet_size
                
                bets += 1
        
        return {
            'final_bankroll': bankroll,
            'profit': bankroll - initial_bankroll,
            'roi': (bankroll - initial_bankroll) / initial_bankroll * 100,
            'total_bets': bets,
            'wins': wins,
            'win_rate': wins / max(bets, 1) * 100
        }
