# MLB Betting Predictor

MLB game outcome prediction system using Machine Learning. Predicts the winner of each game and suggests a betting plan based on the Kelly Criterion.

## Model

Stacking Ensemble with isotonic probability calibration:

- Base estimators: Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM, Logistic Regression
- Meta-learner: Logistic Regression
- Automatic feature selection via Random Forest feature importance
- Backtesting with TimeSeriesSplit

## Model Features

**Team**
- Win percentage (full season and recent)
- Home/away record
- Run differential, current streak, last 10 games

**Pitcher**
- ERA, WHIP, K/9, BB/9, HR/9, FIP, xFIP
- Win/loss record

**Derived**
- Pythagorean expectation
- Momentum (streak + recent form)
- Home/away splits advantage
- Historical head-to-head

## Installation

```bash
cd ML-Prediction-MLB
python -m venv .venv
source .venv/bin/activate   # Linux/Mac
# .venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

## Usage

```bash
# Launch GUI
python main.py

# Train model (recent seasons)
python main.py --train

# Train with specific seasons
python main.py --train 2022 2023 2024

# Show current model info
python main.py --info
```

## Structure

```
ML-Prediction-MLB/
├── main.py
├── requirements.txt
├── src/
│   ├── data_fetcher.py        # MLB API
│   ├── historical_data.py     # Historical data
│   ├── feature_engineering.py # Feature engineering
│   ├── advanced_features.py   # Advanced features (FIP, wOBA, bullpen)
│   ├── ml_model.py            # Base model
│   ├── advanced_model.py      # Stacking model + calibration
│   ├── train_model.py         # Training script
│   ├── bankroll_manager.py    # Kelly Criterion and tracking
│   ├── game_context.py        # Context (weather, umpire, home/away)
│   ├── calendar_features.py   # Calendar features
│   ├── pitcher_rest.py        # Pitcher rest days
│   ├── injury_report.py       # Injury reports
│   ├── model_optimizer.py     # Hyperparameter optimization
│   └── gui_app.py             # Tkinter GUI
├── data/                      # Historical data (generated on train)
├── models/                    # Trained models (generated on train)
└── cache/                     # API cache (generated at runtime)
```

## Risk System

| Level     | Probability  | Recommendation     | % Bankroll |
|-----------|--------------|--------------------|------------|
| COIN_FLIP | 48-52%       | Do not bet         | 0%         |
| EXTREME   | 46-54%       | Avoid              | 0%         |
| VERY_HIGH | 44-56%       | Skip               | 0%         |
| HIGH      | 42-58%       | Caution (1% max)   | 1%         |
| MEDIUM    | 38-62%       | Conservative       | 1-2%       |
| LOW       | 32-68%       | Recommended        | 2-3%       |
| VERY_LOW  | <32% or >68% | Strong             | 3-5%       |

## Bankroll

Fractional Kelly Criterion (1/4):
- Maximum 5% per bet
- Daily limit of 15% of bankroll
- Automatic adjustment based on risk level

## Reported Metrics

- Accuracy, ROC-AUC, Brier Score
- Cross-validation (5 folds)
- Simulated backtesting ROI

## Disclaimer

For educational purposes only. Sports betting carries financial risk. Past performance does not guarantee future results.

## License

MIT
