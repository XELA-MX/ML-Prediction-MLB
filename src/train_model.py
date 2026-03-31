#!/usr/bin/env python3
"""
Script de entrenamiento del modelo MLB.
Descarga datos históricos y entrena el modelo avanzado.
"""

import os
import sys
import argparse
import time
from datetime import datetime

# Agregar path del proyecto
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.historical_data import HistoricalDataManager
from src.advanced_model import AdvancedMLBModel


def train_model(seasons: list = None, force_download: bool = False):
    """
    Entrena el modelo con datos históricos.
    
    Args:
        seasons: Lista de temporadas a usar
        force_download: Forzar re-descarga de datos
    """
    print("=" * 70)
    print("   MLB BETTING PREDICTOR - ENTRENAMIENTO DE MODELO")
    print("=" * 70)
    print(f"   Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # Inicializar componentes
    data_manager = HistoricalDataManager()
    model = AdvancedMLBModel()
    
    # Determinar temporadas
    if seasons is None:
        current_year = datetime.now().year
        # Usar últimas 3 temporadas completas
        if datetime.now().month < 4:  # Antes de abril
            seasons = [current_year - 3, current_year - 2, current_year - 1]
        else:
            seasons = [current_year - 2, current_year - 1, current_year]
    
    print(f"\nTemporadas a procesar: {seasons}")
    
    # Verificar datos existentes
    summary = data_manager.get_data_summary()
    print(f"\nDirectorio de datos: {summary['data_dir']}")
    print(f"   Archivos existentes: {len(summary['files'])}")
    
    # Construir dataset de entrenamiento
    print("\n" + "=" * 70)
    print("FASE 1: RECOLECCIÓN DE DATOS")
    print("=" * 70)
    
    start_time = time.time()
    training_data = data_manager.build_training_dataset(seasons, parallel=True)
    data_time = time.time() - start_time
    print(f"Tiempo de recolección: {data_time:.1f}s")
    
    if training_data.empty:
        print("Error: No se pudieron obtener datos de entrenamiento")
        return None
    
    print(f"\nDataset construido:")
    print(f"   - Juegos totales: {len(training_data)}")
    print(f"   - Características: {len(training_data.columns)}")
    print(f"   - Temporadas: {training_data['season'].unique().tolist() if 'season' in training_data.columns else 'N/A'}")
    
    # Verificar columna target
    if 'home_win' not in training_data.columns:
        print("Error: Columna 'home_win' no encontrada en los datos")
        return None
    
    # IMPORTANTE: Eliminar columnas que causan data leakage
    # Estas columnas contienen información del resultado del juego
    leakage_columns = [
        'run_diff', 'total_runs', 'home_score', 'away_score',
        'game_id', 'game_date', 'venue_id', 'venue_name',
        'away_team_name', 'home_team_name', 'away_team_id', 'home_team_id',
        'away_pitcher_id', 'home_pitcher_id', 'away_pitcher_name', 'home_pitcher_name',
        'day_night', 'double_header', 'season',
        # Redundantes (correlación > 0.95 con otras features)
        'home_last_10_wins', 'away_last_10_wins',  # = last_10_pct
        'is_weekday',  # = 1 - is_weekend
        'park_hits_factor', 'park_hr_factor',  # = park_runs_factor
        'travel_fatigue',  # = travel_distance
        'temp_impact',  # = weather_runs_factor
        # Features con varianza cero en datos históricos
        'wind_impact', 'extreme_weather',
    ]
    
    cols_to_drop = [col for col in leakage_columns if col in training_data.columns]
    if cols_to_drop:
        print(f"\nEliminando {len(cols_to_drop)} columnas con data leakage:")
        for col in cols_to_drop[:5]:
            print(f"   - {col}")
        if len(cols_to_drop) > 5:
            print(f"   ... y {len(cols_to_drop) - 5} más")
        training_data = training_data.drop(columns=cols_to_drop)
    
    # Mostrar distribución de clases
    home_wins = training_data['home_win'].sum()
    total_games = len(training_data)
    print(f"\nDistribución de resultados:")
    print(f"   - Victorias locales: {home_wins} ({home_wins/total_games*100:.1f}%)")
    print(f"   - Victorias visitantes: {total_games - home_wins} ({(total_games-home_wins)/total_games*100:.1f}%)")
    
    # Entrenar modelo
    print("\n" + "=" * 70)
    print("FASE 2: ENTRENAMIENTO DEL MODELO")
    print("=" * 70)
    
    train_start = time.time()
    metrics = model.train(
        training_data, 
        target_col='home_win',
        use_calibration=True,
        run_backtesting=True
    )
    train_time = time.time() - train_start
    
    # Tiempo total
    total_time = time.time() - start_time
    
    # Mostrar resultados finales
    print("\n" + "=" * 70)
    print("ENTRENAMIENTO COMPLETADO")
    print("=" * 70)
    
    print(f"\nTiempos de ejecución:")
    print(f"   Recolección datos: {data_time:.1f}s")
    print(f"   Entrenamiento:     {train_time:.1f}s")
    print(f"   TOTAL:             {total_time:.1f}s")
    
    print("\nMétricas del modelo:")
    print(f"   Accuracy:     {metrics['accuracy']:.4f}")
    print(f"   ROC-AUC:      {metrics['roc_auc']:.4f}")
    print(f"   Precision:    {metrics['precision']:.4f}")
    print(f"   Recall:       {metrics['recall']:.4f}")
    print(f"   F1-Score:     {metrics['f1']:.4f}")
    print(f"   Brier Score:  {metrics['brier_score']:.4f}")
    
    print(f"\nCross-validation:")
    print(f"   ROC-AUC: {metrics['cv_roc_auc_mean']:.4f} ± {metrics['cv_roc_auc_std']:.4f}")
    
    if 'backtesting' in metrics:
        bt = metrics['backtesting']
        print(f"\nBacktesting:")
        print(f"   Total apuestas: {bt['total_bets']}")
        print(f"   Win rate: {bt['win_rate']*100:.1f}%")
        print(f"   ROI: {bt['total_roi']:.2f}%")
        print(f"   Profit: ${bt['total_profit']:.2f}")
    
    # Mostrar top features
    model_info = model.get_model_info()
    print(f"\nTop 10 características más importantes:")
    for i, (feat, imp) in enumerate(list(model_info['top_features'].items())[:10], 1):
        print(f"   {i:2d}. {feat}: {imp:.4f}")
    
    print("\n" + "=" * 70)
    print("Modelo guardado exitosamente")
    print("=" * 70)
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Entrenar modelo MLB')
    parser.add_argument('--seasons', nargs='+', type=int, 
                       help='Temporadas a usar (ej: 2022 2023 2024)')
    parser.add_argument('--force', action='store_true',
                       help='Forzar re-descarga de datos')
    
    args = parser.parse_args()
    
    train_model(seasons=args.seasons, force_download=args.force)


if __name__ == "__main__":
    main()
