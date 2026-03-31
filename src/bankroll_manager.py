"""
Bankroll Manager Module
Sistema de gestión de bankroll y estrategias de apuestas para MLB.
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
from enum import Enum


class BetType(Enum):
    MONEYLINE = "moneyline"
    SPREAD = "spread"
    OVER_UNDER = "over_under"


class RiskLevel(Enum):
    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"
    EXTREME = "extreme"
    COIN_FLIP = "coin_flip"


@dataclass
class Bet:
    """Representa una apuesta individual."""
    bet_id: str
    game_id: str
    timestamp: str
    team: str
    opponent: str
    bet_type: str
    amount: float
    odds: float
    probability: float
    risk_level: str
    status: str  # pending, won, lost, push
    potential_profit: float
    actual_result: Optional[float] = None
    notes: str = ""


class BankrollManager:
    """Gestiona el bankroll y las apuestas del usuario."""
    
    def __init__(self, initial_bankroll: float = 1000.0, data_dir: str = None):
        self.data_dir = data_dir or os.path.join(os.path.dirname(__file__), '..', 'data')
        os.makedirs(self.data_dir, exist_ok=True)
        
        self.bankroll_file = os.path.join(self.data_dir, 'bankroll.json')
        self.bets_file = os.path.join(self.data_dir, 'bets_history.json')
        
        # Cargar datos existentes o inicializar
        self._load_data()
        
        if self.bankroll == 0:
            self.bankroll = initial_bankroll
            self.initial_bankroll = initial_bankroll
            self._save_data()
    
    def _load_data(self):
        """Carga datos del bankroll y historial de apuestas."""
        self.bankroll = 0
        self.initial_bankroll = 0
        self.bets_history: List[Dict] = []
        self.daily_stats: Dict = {}
        
        try:
            if os.path.exists(self.bankroll_file):
                with open(self.bankroll_file, 'r') as f:
                    data = json.load(f)
                    self.bankroll = data.get('current_bankroll', 0)
                    self.initial_bankroll = data.get('initial_bankroll', self.bankroll)
                    self.daily_stats = data.get('daily_stats', {})
            
            if os.path.exists(self.bets_file):
                with open(self.bets_file, 'r') as f:
                    self.bets_history = json.load(f)
        except Exception as e:
            print(f"Error loading bankroll data: {e}")
    
    def _save_data(self):
        """Guarda datos del bankroll."""
        try:
            bankroll_data = {
                'current_bankroll': self.bankroll,
                'initial_bankroll': self.initial_bankroll,
                'daily_stats': self.daily_stats,
                'last_updated': datetime.now().isoformat()
            }
            
            with open(self.bankroll_file, 'w') as f:
                json.dump(bankroll_data, f, indent=2)
            
            with open(self.bets_file, 'w') as f:
                json.dump(self.bets_history, f, indent=2)
        except Exception as e:
            print(f"Error saving bankroll data: {e}")
    
    def set_bankroll(self, amount: float):
        """Establece un nuevo bankroll."""
        self.bankroll = amount
        self.initial_bankroll = amount
        self._save_data()
    
    def update_bankroll(self, amount: float):
        """Actualiza el bankroll (suma o resta)."""
        self.bankroll += amount
        self._save_data()
    
    def get_bankroll(self) -> float:
        """Retorna el bankroll actual."""
        return self.bankroll
    
    def calculate_bet_size(self, probability: float, risk_level: str, 
                          odds: float = -110) -> Dict:
        """
        Calcula el tamaño óptimo de apuesta usando Kelly Criterion modificado.
        
        Args:
            probability: Probabilidad estimada de ganar (0-1)
            risk_level: Nivel de riesgo de la apuesta
            odds: Odds americanas de la apuesta
            
        Returns:
            Dict con tamaño de apuesta recomendado y análisis
        """
        # Convertir odds americanas a decimales
        if odds < 0:
            decimal_odds = 1 + (100 / abs(odds))
        else:
            decimal_odds = 1 + (odds / 100)
        
        # Kelly Criterion: f* = (bp - q) / b
        # donde b = decimal_odds - 1, p = probability, q = 1 - p
        b = decimal_odds - 1
        p = probability
        q = 1 - probability
        
        kelly_fraction = (b * p - q) / b if b > 0 else 0
        
        # Aplicar Kelly fraccionario (1/4 Kelly para ser conservadores)
        fractional_kelly = kelly_fraction * 0.25
        
        # Ajustar según nivel de riesgo
        risk_multipliers = {
            'VERY_LOW': 1.0,
            'LOW': 0.8,
            'MEDIUM': 0.5,
            'HIGH': 0.25,
            'VERY_HIGH': 0.1,
            'EXTREME': 0,
            'COIN_FLIP': 0
        }
        
        multiplier = risk_multipliers.get(risk_level, 0)
        adjusted_fraction = fractional_kelly * multiplier
        
        # Límites de apuesta
        min_bet_pct = 0.01  # 1% mínimo si se apuesta
        max_bet_pct = 0.05  # 5% máximo
        
        if adjusted_fraction <= 0 or risk_level in ['COIN_FLIP', 'EXTREME']:
            recommended_bet = 0
            bet_percentage = 0
            recommendation = "NO APOSTAR"
        else:
            bet_percentage = max(min(adjusted_fraction, max_bet_pct), min_bet_pct)
            recommended_bet = round(self.bankroll * bet_percentage, 2)
            
            if bet_percentage >= 0.03:
                recommendation = "APUESTA FUERTE"
            elif bet_percentage >= 0.02:
                recommendation = "APUESTA NORMAL"
            else:
                recommendation = "APUESTA CONSERVADORA"
        
        # Calcular potencial de ganancia
        potential_profit = recommended_bet * (decimal_odds - 1) if recommended_bet > 0 else 0
        
        return {
            'recommended_bet': recommended_bet,
            'bet_percentage': round(bet_percentage * 100, 2),
            'kelly_fraction': round(kelly_fraction * 100, 2),
            'potential_profit': round(potential_profit, 2),
            'decimal_odds': round(decimal_odds, 3),
            'recommendation': recommendation,
            'risk_level': risk_level,
            'can_bet': recommended_bet > 0
        }
    
    def generate_betting_plan(self, predictions: List[Dict], 
                             max_daily_risk: float = 0.15) -> Dict:
        """
        Genera un plan de apuestas optimizado para el día.
        
        Args:
            predictions: Lista de predicciones de juegos
            max_daily_risk: Máximo % del bankroll a arriesgar en el día
            
        Returns:
            Plan de apuestas con distribución óptima
        """
        # Filtrar juegos donde vale la pena apostar
        viable_bets = []
        for pred in predictions:
            if pred.get('should_bet', False):
                bet_calc = self.calculate_bet_size(
                    pred['winner_probability'] / 100,
                    pred['risk_level']
                )
                if bet_calc['can_bet']:
                    viable_bets.append({
                        **pred,
                        **bet_calc,
                        'expected_value': self._calculate_ev(
                            pred['winner_probability'] / 100,
                            bet_calc['decimal_odds']
                        )
                    })
        
        # Ordenar por expected value
        viable_bets.sort(key=lambda x: x['expected_value'], reverse=True)
        
        # Calcular distribución del bankroll
        max_daily_amount = self.bankroll * max_daily_risk
        total_allocated = 0
        betting_plan = []
        
        for bet in viable_bets:
            if total_allocated + bet['recommended_bet'] <= max_daily_amount:
                betting_plan.append(bet)
                total_allocated += bet['recommended_bet']
            elif total_allocated < max_daily_amount:
                # Ajustar última apuesta para no exceder límite
                remaining = max_daily_amount - total_allocated
                if remaining >= self.bankroll * 0.01:  # Mínimo 1%
                    bet['recommended_bet'] = round(remaining, 2)
                    bet['potential_profit'] = round(
                        remaining * (bet['decimal_odds'] - 1), 2
                    )
                    betting_plan.append(bet)
                    total_allocated += remaining
                break
        
        # Calcular estadísticas del plan
        total_potential_profit = sum(b['potential_profit'] for b in betting_plan)
        avg_probability = sum(b['winner_probability'] for b in betting_plan) / len(betting_plan) if betting_plan else 0
        
        # Juegos a evitar
        avoided_games = [p for p in predictions if not p.get('should_bet', False)]
        
        return {
            'betting_plan': betting_plan,
            'avoided_games': avoided_games,
            'total_bets': len(betting_plan),
            'total_risk': round(total_allocated, 2),
            'risk_percentage': round(total_allocated / self.bankroll * 100, 2) if self.bankroll > 0 else 0,
            'total_potential_profit': round(total_potential_profit, 2),
            'average_win_probability': round(avg_probability, 1),
            'bankroll': self.bankroll,
            'games_avoided': len(avoided_games)
        }
    
    def _calculate_ev(self, probability: float, decimal_odds: float) -> float:
        """Calcula el Expected Value de una apuesta."""
        win_ev = probability * (decimal_odds - 1)
        lose_ev = (1 - probability) * (-1)
        return win_ev + lose_ev
    
    def record_bet(self, game_id: str, team: str, opponent: str,
                   amount: float, odds: float, probability: float,
                   risk_level: str, bet_type: str = "moneyline") -> str:
        """Registra una nueva apuesta."""
        bet_id = f"BET_{datetime.now().strftime('%Y%m%d%H%M%S')}_{game_id}"
        
        # Calcular potencial de ganancia
        if odds < 0:
            decimal_odds = 1 + (100 / abs(odds))
        else:
            decimal_odds = 1 + (odds / 100)
        
        potential_profit = amount * (decimal_odds - 1)
        
        bet = {
            'bet_id': bet_id,
            'game_id': str(game_id),
            'timestamp': datetime.now().isoformat(),
            'team': team,
            'opponent': opponent,
            'bet_type': bet_type,
            'amount': amount,
            'odds': odds,
            'probability': probability,
            'risk_level': risk_level,
            'status': 'pending',
            'potential_profit': round(potential_profit, 2),
            'actual_result': None,
            'notes': ''
        }
        
        self.bets_history.append(bet)
        self._save_data()
        
        return bet_id
    
    def update_bet_result(self, bet_id: str, won: bool, notes: str = ""):
        """Actualiza el resultado de una apuesta."""
        for bet in self.bets_history:
            if bet['bet_id'] == bet_id:
                bet['status'] = 'won' if won else 'lost'
                
                if won:
                    bet['actual_result'] = bet['potential_profit']
                    self.bankroll += bet['amount'] + bet['potential_profit']
                else:
                    bet['actual_result'] = -bet['amount']
                    self.bankroll -= bet['amount']
                
                bet['notes'] = notes
                self._save_data()
                
                # Actualizar estadísticas diarias
                self._update_daily_stats(bet)
                return True
        return False
    
    def _update_daily_stats(self, bet: Dict):
        """Actualiza estadísticas diarias."""
        date = datetime.now().strftime('%Y-%m-%d')
        
        if date not in self.daily_stats:
            self.daily_stats[date] = {
                'bets': 0,
                'wins': 0,
                'losses': 0,
                'profit': 0,
                'risked': 0
            }
        
        self.daily_stats[date]['bets'] += 1
        self.daily_stats[date]['risked'] += bet['amount']
        
        if bet['status'] == 'won':
            self.daily_stats[date]['wins'] += 1
            self.daily_stats[date]['profit'] += bet['potential_profit']
        else:
            self.daily_stats[date]['losses'] += 1
            self.daily_stats[date]['profit'] -= bet['amount']
        
        self._save_data()
    
    def get_statistics(self) -> Dict:
        """Retorna estadísticas completas del historial."""
        if not self.bets_history:
            return {
                'total_bets': 0,
                'wins': 0,
                'losses': 0,
                'pending': 0,
                'win_rate': 0,
                'total_profit': 0,
                'roi': 0,
                'bankroll_change': 0,
                'best_bet': None,
                'worst_bet': None
            }
        
        completed = [b for b in self.bets_history if b['status'] in ['won', 'lost']]
        pending = [b for b in self.bets_history if b['status'] == 'pending']
        wins = [b for b in completed if b['status'] == 'won']
        losses = [b for b in completed if b['status'] == 'lost']
        
        total_profit = sum(b.get('actual_result', 0) for b in completed)
        total_risked = sum(b['amount'] for b in completed)
        
        # Mejor y peor apuesta
        best_bet = max(completed, key=lambda x: x.get('actual_result', 0)) if completed else None
        worst_bet = min(completed, key=lambda x: x.get('actual_result', 0)) if completed else None
        
        return {
            'total_bets': len(self.bets_history),
            'wins': len(wins),
            'losses': len(losses),
            'pending': len(pending),
            'win_rate': round(len(wins) / len(completed) * 100, 1) if completed else 0,
            'total_profit': round(total_profit, 2),
            'total_risked': round(total_risked, 2),
            'roi': round(total_profit / total_risked * 100, 1) if total_risked > 0 else 0,
            'bankroll_change': round(self.bankroll - self.initial_bankroll, 2),
            'bankroll_change_pct': round((self.bankroll - self.initial_bankroll) / self.initial_bankroll * 100, 1) if self.initial_bankroll > 0 else 0,
            'best_bet': best_bet,
            'worst_bet': worst_bet,
            'current_bankroll': self.bankroll,
            'initial_bankroll': self.initial_bankroll
        }
    
    def get_pending_bets(self) -> List[Dict]:
        """Retorna apuestas pendientes."""
        return [b for b in self.bets_history if b['status'] == 'pending']
    
    def get_recent_bets(self, limit: int = 10) -> List[Dict]:
        """Retorna las apuestas más recientes."""
        return sorted(
            self.bets_history,
            key=lambda x: x['timestamp'],
            reverse=True
        )[:limit]
    
    def reset_bankroll(self, new_amount: float):
        """Reinicia el bankroll (mantiene historial)."""
        self.bankroll = new_amount
        self.initial_bankroll = new_amount
        self._save_data()
    
    def export_history(self, filepath: str = None) -> str:
        """Exporta el historial de apuestas a un archivo."""
        if filepath is None:
            filepath = os.path.join(
                self.data_dir, 
                f"betting_history_{datetime.now().strftime('%Y%m%d')}.json"
            )
        
        export_data = {
            'export_date': datetime.now().isoformat(),
            'bankroll': self.bankroll,
            'initial_bankroll': self.initial_bankroll,
            'statistics': self.get_statistics(),
            'bets': self.bets_history
        }
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        return filepath
