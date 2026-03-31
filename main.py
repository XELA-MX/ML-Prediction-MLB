#!/usr/bin/env python3
"""
MLB Betting Predictor Pro
Sistema profesional de predicción de apuestas MLB con Machine Learning.

Uso:
    python main.py          # Ejecutar GUI
    python main.py --train  # Entrenar modelo
    python main.py --help   # Ver ayuda
"""

import sys
import os
import argparse

# Agregar el directorio del proyecto al path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_gui():
    """Ejecuta la interfaz gráfica."""
    from src.gui_app import main
    print("=" * 60)
    print("MLB Betting Predictor Pro")
    print("=" * 60)
    print("\nIniciando aplicación...")
    print("Tip: La primera carga puede tardar mientras se obtienen datos de la MLB API\n")
    main()


def run_training(seasons=None):
    """Entrena el modelo con datos históricos."""
    from src.train_model import train_model
    train_model(seasons=seasons)


def show_model_info():
    """Muestra información del modelo actual."""
    try:
        from src.advanced_model import AdvancedMLBModel
        model = AdvancedMLBModel()
        info = model.get_model_info()
        
        print("=" * 60)
        print("INFORMACIÓN DEL MODELO")
        print("=" * 60)
        print(f"Entrenado: {'Sí' if info['is_trained'] else 'No'}")
        print(f"Tipo: {info['model_type']}")
        print(f"Calibrado: {'Sí' if info['calibrated'] else 'No'}")
        print(f"Features: {info['features_count']}")
        
        if info['metrics']:
            print(f"\nMétricas:")
            print(f"  Accuracy: {info['metrics'].get('accuracy', 'N/A')}")
            print(f"  ROC-AUC: {info['metrics'].get('roc_auc', 'N/A')}")
        
        if info['backtesting']:
            bt = info['backtesting']
            print(f"\nBacktesting:")
            print(f"  ROI: {bt.get('total_roi', 'N/A')}%")
            print(f"  Win Rate: {bt.get('win_rate', 0)*100:.1f}%")
    except Exception as e:
        print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='MLB Betting Predictor Pro - Sistema de predicción con ML',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python main.py                    # Ejecutar interfaz gráfica
  python main.py --train            # Entrenar modelo con temporadas recientes
  python main.py --train 2023 2024  # Entrenar con temporadas específicas
  python main.py --info             # Ver información del modelo
        """
    )
    
    parser.add_argument('--train', nargs='*', type=int, metavar='AÑO',
                       help='Entrenar modelo (opcionalmente especificar temporadas)')
    parser.add_argument('--info', action='store_true',
                       help='Mostrar información del modelo actual')
    parser.add_argument('--gui', action='store_true',
                       help='Ejecutar interfaz gráfica (default)')
    
    args = parser.parse_args()
    
    if args.info:
        show_model_info()
    elif args.train is not None:
        seasons = args.train if args.train else None
        run_training(seasons)
    else:
        run_gui()


if __name__ == "__main__":
    main()
