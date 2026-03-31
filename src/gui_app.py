"""
MLB Betting Prediction GUI
Interfaz gráfica profesional para predicción de apuestas MLB.
"""

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from datetime import datetime, timedelta
import threading
import json
import os
import sys

# Agregar path del proyecto
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_fetcher import MLBDataFetcher
from src.ml_model import MLBPredictionModel
from src.bankroll_manager import BankrollManager

# Intentar usar el modelo avanzado si está disponible
try:
    from src.advanced_model import AdvancedMLBModel
    HAS_ADVANCED_MODEL = True
except ImportError:
    HAS_ADVANCED_MODEL = False


class MLBBettingApp:
    """Aplicación principal de predicción de apuestas MLB."""
    
    # Colores del tema
    COLORS = {
        'bg_dark': '#1a1a2e',
        'bg_medium': '#16213e',
        'bg_light': '#0f3460',
        'accent': '#e94560',
        'success': '#00bf63',
        'warning': '#ffc107',
        'danger': '#dc3545',
        'text': '#ffffff',
        'text_secondary': '#a0a0a0',
        'card_bg': '#1f2937',
    }
    
    def __init__(self, root):
        self.root = root
        self.root.title("MLB Betting Predictor Pro")
        self.root.geometry("1400x900")
        self.root.minsize(1200, 800)
        self.root.configure(bg=self.COLORS['bg_dark'])
        
        # Inicializar componentes
        self.data_fetcher = MLBDataFetcher()
        
        # Usar modelo avanzado si está disponible y entrenado
        if HAS_ADVANCED_MODEL:
            self.model = AdvancedMLBModel()
            self.using_advanced = self.model.is_trained
        else:
            self.model = MLBPredictionModel()
            self.using_advanced = False
        
        self.bankroll_manager = BankrollManager(initial_bankroll=1000.0)
        
        # Variables
        self.games_data = []
        self.predictions = []
        self.selected_date = datetime.now()
        self.loading = False
        
        # Configurar estilos
        self._setup_styles()
        
        # Crear interfaz
        self._create_ui()
        
        # Cargar datos iniciales
        self.root.after(500, self._load_initial_data)
    
    def _setup_styles(self):
        """Configura estilos de ttk."""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Frame
        style.configure('Dark.TFrame', background=self.COLORS['bg_dark'])
        style.configure('Card.TFrame', background=self.COLORS['card_bg'])
        
        # Labels
        style.configure('Title.TLabel',
                       background=self.COLORS['bg_dark'],
                       foreground=self.COLORS['text'],
                       font=('Segoe UI', 24, 'bold'))
        
        style.configure('Subtitle.TLabel',
                       background=self.COLORS['bg_dark'],
                       foreground=self.COLORS['text_secondary'],
                       font=('Segoe UI', 12))
        
        style.configure('Card.TLabel',
                       background=self.COLORS['card_bg'],
                       foreground=self.COLORS['text'],
                       font=('Segoe UI', 11))
        
        style.configure('CardTitle.TLabel',
                       background=self.COLORS['card_bg'],
                       foreground=self.COLORS['text'],
                       font=('Segoe UI', 14, 'bold'))
        
        # Buttons
        style.configure('Accent.TButton',
                       background=self.COLORS['accent'],
                       foreground=self.COLORS['text'],
                       font=('Segoe UI', 11, 'bold'),
                       padding=(20, 10))
        
        style.map('Accent.TButton',
                 background=[('active', '#c73e54')])
        
        # Progressbar
        style.configure('Custom.Horizontal.TProgressbar',
                       background=self.COLORS['accent'],
                       troughcolor=self.COLORS['bg_medium'])
    
    def _create_ui(self):
        """Crea la interfaz de usuario."""
        # Frame principal
        self.main_frame = ttk.Frame(self.root, style='Dark.TFrame')
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Header
        self._create_header()
        
        # Contenido principal (dividido en columnas)
        self.content_frame = ttk.Frame(self.main_frame, style='Dark.TFrame')
        self.content_frame.pack(fill=tk.BOTH, expand=True, pady=(20, 0))
        
        # Columna izquierda - Juegos y predicciones
        self._create_games_panel()
        
        # Columna derecha - Bankroll y estadísticas
        self._create_sidebar()
    
    def _create_header(self):
        """Crea el header de la aplicación."""
        header_frame = ttk.Frame(self.main_frame, style='Dark.TFrame')
        header_frame.pack(fill=tk.X)
        
        # Título
        title_frame = ttk.Frame(header_frame, style='Dark.TFrame')
        title_frame.pack(side=tk.LEFT)
        
        title_label = tk.Label(
            title_frame,
            text="MLB Betting Predictor Pro",
            font=('Segoe UI', 24, 'bold'),
            bg=self.COLORS['bg_dark'],
            fg=self.COLORS['text']
        )
        title_label.pack(anchor='w')
        
        subtitle_label = tk.Label(
            title_frame,
            text="Sistema profesional de predicción con Machine Learning",
            font=('Segoe UI', 11),
            bg=self.COLORS['bg_dark'],
            fg=self.COLORS['text_secondary']
        )
        subtitle_label.pack(anchor='w')
        
        # Controles de fecha
        date_frame = ttk.Frame(header_frame, style='Dark.TFrame')
        date_frame.pack(side=tk.RIGHT)
        
        # Botón día anterior
        prev_btn = tk.Button(
            date_frame,
            text="◀",
            font=('Segoe UI', 12),
            bg=self.COLORS['bg_light'],
            fg=self.COLORS['text'],
            bd=0,
            padx=15,
            pady=5,
            cursor='hand2',
            command=self._prev_day
        )
        prev_btn.pack(side=tk.LEFT, padx=5)
        
        # Label de fecha
        self.date_label = tk.Label(
            date_frame,
            text=self.selected_date.strftime('%A, %B %d, %Y'),
            font=('Segoe UI', 14, 'bold'),
            bg=self.COLORS['bg_dark'],
            fg=self.COLORS['text']
        )
        self.date_label.pack(side=tk.LEFT, padx=15)
        
        # Botón día siguiente
        next_btn = tk.Button(
            date_frame,
            text="▶",
            font=('Segoe UI', 12),
            bg=self.COLORS['bg_light'],
            fg=self.COLORS['text'],
            bd=0,
            padx=15,
            pady=5,
            cursor='hand2',
            command=self._next_day
        )
        next_btn.pack(side=tk.LEFT, padx=5)
        
        # Botón refrescar
        refresh_btn = tk.Button(
            date_frame,
            text="Actualizar",
            font=('Segoe UI', 11),
            bg=self.COLORS['accent'],
            fg=self.COLORS['text'],
            bd=0,
            padx=20,
            pady=8,
            cursor='hand2',
            command=self._refresh_games
        )
        refresh_btn.pack(side=tk.LEFT, padx=(20, 0))
    
    def _create_games_panel(self):
        """Crea el panel de juegos y predicciones."""
        # Frame izquierdo
        self.games_frame = ttk.Frame(self.content_frame, style='Dark.TFrame')
        self.games_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Título de sección
        section_header = ttk.Frame(self.games_frame, style='Dark.TFrame')
        section_header.pack(fill=tk.X, pady=(0, 15))
        
        section_title = tk.Label(
            section_header,
            text="Juegos del Dia",
            font=('Segoe UI', 16, 'bold'),
            bg=self.COLORS['bg_dark'],
            fg=self.COLORS['text']
        )
        section_title.pack(side=tk.LEFT)
        
        self.games_count_label = tk.Label(
            section_header,
            text="",
            font=('Segoe UI', 11),
            bg=self.COLORS['bg_dark'],
            fg=self.COLORS['text_secondary']
        )
        self.games_count_label.pack(side=tk.RIGHT)
        
        # Container con scroll para los juegos
        self.games_canvas = tk.Canvas(
            self.games_frame,
            bg=self.COLORS['bg_dark'],
            highlightthickness=0
        )
        self.games_scrollbar = ttk.Scrollbar(
            self.games_frame,
            orient=tk.VERTICAL,
            command=self.games_canvas.yview
        )
        
        self.games_inner_frame = ttk.Frame(self.games_canvas, style='Dark.TFrame')
        
        self.games_canvas.configure(yscrollcommand=self.games_scrollbar.set)
        
        self.games_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.games_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.canvas_window = self.games_canvas.create_window(
            (0, 0),
            window=self.games_inner_frame,
            anchor='nw'
        )
        
        self.games_inner_frame.bind('<Configure>', self._on_frame_configure)
        self.games_canvas.bind('<Configure>', self._on_canvas_configure)
        
        # Bind mousewheel
        self.games_canvas.bind_all('<MouseWheel>', self._on_mousewheel)
        
        # Loading indicator
        self.loading_label = tk.Label(
            self.games_inner_frame,
            text="⏳ Cargando juegos...",
            font=('Segoe UI', 14),
            bg=self.COLORS['bg_dark'],
            fg=self.COLORS['text_secondary']
        )
    
    def _create_sidebar(self):
        """Crea la barra lateral con bankroll y estadísticas."""
        sidebar = ttk.Frame(self.content_frame, style='Dark.TFrame')
        sidebar.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        
        # Card de Bankroll
        self._create_bankroll_card(sidebar)
        
        # Card de Estadísticas
        self._create_stats_card(sidebar)
        
        # Card de Plan de Apuestas
        self._create_betting_plan_card(sidebar)
    
    def _create_bankroll_card(self, parent):
        """Crea la card del bankroll."""
        card = tk.Frame(parent, bg=self.COLORS['card_bg'], padx=20, pady=20)
        card.pack(fill=tk.X, pady=(0, 15))
        
        # Título
        title = tk.Label(
            card,
            text="Bankroll",
            font=('Segoe UI', 14, 'bold'),
            bg=self.COLORS['card_bg'],
            fg=self.COLORS['text']
        )
        title.pack(anchor='w')
        
        # Monto actual
        self.bankroll_label = tk.Label(
            card,
            text=f"${self.bankroll_manager.get_bankroll():,.2f}",
            font=('Segoe UI', 28, 'bold'),
            bg=self.COLORS['card_bg'],
            fg=self.COLORS['success']
        )
        self.bankroll_label.pack(anchor='w', pady=(10, 5))
        
        # Cambio
        stats = self.bankroll_manager.get_statistics()
        change = stats.get('bankroll_change', 0)
        change_pct = stats.get('bankroll_change_pct', 0)
        change_color = self.COLORS['success'] if change >= 0 else self.COLORS['danger']
        change_sign = '+' if change >= 0 else ''
        
        self.change_label = tk.Label(
            card,
            text=f"{change_sign}${change:,.2f} ({change_sign}{change_pct:.1f}%)",
            font=('Segoe UI', 11),
            bg=self.COLORS['card_bg'],
            fg=change_color
        )
        self.change_label.pack(anchor='w')
        
        # Botón editar bankroll
        edit_btn = tk.Button(
            card,
            text="Editar Bankroll",
            font=('Segoe UI', 10),
            bg=self.COLORS['bg_light'],
            fg=self.COLORS['text'],
            bd=0,
            padx=15,
            pady=8,
            cursor='hand2',
            command=self._edit_bankroll
        )
        edit_btn.pack(fill=tk.X, pady=(15, 0))
    
    def _create_stats_card(self, parent):
        """Crea la card de estadísticas."""
        card = tk.Frame(parent, bg=self.COLORS['card_bg'], padx=20, pady=20)
        card.pack(fill=tk.X, pady=(0, 15))
        
        # Título
        title = tk.Label(
            card,
            text="Estadísticas",
            font=('Segoe UI', 14, 'bold'),
            bg=self.COLORS['card_bg'],
            fg=self.COLORS['text']
        )
        title.pack(anchor='w', pady=(0, 15))
        
        stats = self.bankroll_manager.get_statistics()
        
        # Grid de estadísticas
        stats_data = [
            ("Apuestas", str(stats.get('total_bets', 0))),
            ("Ganadas", str(stats.get('wins', 0))),
            ("Perdidas", str(stats.get('losses', 0))),
            ("Win Rate", f"{stats.get('win_rate', 0):.1f}%"),
            ("ROI", f"{stats.get('roi', 0):.1f}%"),
            ("Profit", f"${stats.get('total_profit', 0):,.2f}"),
        ]
        
        self.stats_labels = {}
        for i, (label, value) in enumerate(stats_data):
            row = tk.Frame(card, bg=self.COLORS['card_bg'])
            row.pack(fill=tk.X, pady=3)
            
            lbl = tk.Label(
                row,
                text=label,
                font=('Segoe UI', 10),
                bg=self.COLORS['card_bg'],
                fg=self.COLORS['text_secondary']
            )
            lbl.pack(side=tk.LEFT)
            
            val_color = self.COLORS['text']
            if label == "ROI" or label == "Profit":
                try:
                    num_val = float(value.replace('$', '').replace(',', '').replace('%', ''))
                    val_color = self.COLORS['success'] if num_val >= 0 else self.COLORS['danger']
                except:
                    pass
            
            val = tk.Label(
                row,
                text=value,
                font=('Segoe UI', 10, 'bold'),
                bg=self.COLORS['card_bg'],
                fg=val_color
            )
            val.pack(side=tk.RIGHT)
            self.stats_labels[label] = val
    
    def _create_betting_plan_card(self, parent):
        """Crea la card del plan de apuestas."""
        card = tk.Frame(parent, bg=self.COLORS['card_bg'], padx=20, pady=20)
        card.pack(fill=tk.BOTH, expand=True)
        
        # Título
        title = tk.Label(
            card,
            text="Plan de Apuestas",
            font=('Segoe UI', 14, 'bold'),
            bg=self.COLORS['card_bg'],
            fg=self.COLORS['text']
        )
        title.pack(anchor='w', pady=(0, 10))
        
        # Container del plan
        self.plan_frame = tk.Frame(card, bg=self.COLORS['card_bg'])
        self.plan_frame.pack(fill=tk.BOTH, expand=True)
        
        self.plan_summary_label = tk.Label(
            self.plan_frame,
            text="Cargando plan...",
            font=('Segoe UI', 10),
            bg=self.COLORS['card_bg'],
            fg=self.COLORS['text_secondary'],
            wraplength=250,
            justify=tk.LEFT
        )
        self.plan_summary_label.pack(anchor='w')
    
    def _create_game_card(self, prediction: dict) -> tk.Frame:
        """Crea una card para un juego con su predicción."""
        card = tk.Frame(
            self.games_inner_frame,
            bg=self.COLORS['card_bg'],
            padx=20,
            pady=15
        )
        card.pack(fill=tk.X, pady=(0, 10), padx=5)
        
        # Header del juego
        header = tk.Frame(card, bg=self.COLORS['card_bg'])
        header.pack(fill=tk.X)
        
        # Equipos
        teams_frame = tk.Frame(header, bg=self.COLORS['card_bg'])
        teams_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        away_team = prediction.get('away_team', 'Away')
        home_team = prediction.get('home_team', 'Home')
        predicted_winner = prediction.get('predicted_winner', '')
        
        # Away team
        away_color = self.COLORS['success'] if predicted_winner == away_team else self.COLORS['text']
        away_label = tk.Label(
            teams_frame,
            text=f"[V] {away_team}",
            font=('Segoe UI', 13, 'bold' if predicted_winner == away_team else 'normal'),
            bg=self.COLORS['card_bg'],
            fg=away_color
        )
        away_label.pack(anchor='w')
        
        vs_label = tk.Label(
            teams_frame,
            text="@",
            font=('Segoe UI', 10),
            bg=self.COLORS['card_bg'],
            fg=self.COLORS['text_secondary']
        )
        vs_label.pack(anchor='w')
        
        # Home team
        home_color = self.COLORS['success'] if predicted_winner == home_team else self.COLORS['text']
        home_label = tk.Label(
            teams_frame,
            text=f"[L] {home_team}",
            font=('Segoe UI', 13, 'bold' if predicted_winner == home_team else 'normal'),
            bg=self.COLORS['card_bg'],
            fg=home_color
        )
        home_label.pack(anchor='w')
        
        # Probabilidades
        probs_frame = tk.Frame(header, bg=self.COLORS['card_bg'])
        probs_frame.pack(side=tk.RIGHT)
        
        away_prob = prediction.get('away_win_probability', 50)
        home_prob = prediction.get('home_win_probability', 50)
        
        away_prob_label = tk.Label(
            probs_frame,
            text=f"{away_prob}%",
            font=('Segoe UI', 14, 'bold'),
            bg=self.COLORS['card_bg'],
            fg=self.COLORS['success'] if away_prob > 50 else self.COLORS['text_secondary']
        )
        away_prob_label.pack()
        
        vs_prob = tk.Label(
            probs_frame,
            text="vs",
            font=('Segoe UI', 9),
            bg=self.COLORS['card_bg'],
            fg=self.COLORS['text_secondary']
        )
        vs_prob.pack()
        
        home_prob_label = tk.Label(
            probs_frame,
            text=f"{home_prob}%",
            font=('Segoe UI', 14, 'bold'),
            bg=self.COLORS['card_bg'],
            fg=self.COLORS['success'] if home_prob > 50 else self.COLORS['text_secondary']
        )
        home_prob_label.pack()
        
        # Separador
        sep = tk.Frame(card, bg=self.COLORS['bg_light'], height=1)
        sep.pack(fill=tk.X, pady=15)
        
        # Info de predicción
        info_frame = tk.Frame(card, bg=self.COLORS['card_bg'])
        info_frame.pack(fill=tk.X)
        
        # Risk level con color
        risk_level = prediction.get('risk_level', 'MEDIUM')
        risk_colors = {
            'VERY_LOW': self.COLORS['success'],
            'LOW': self.COLORS['success'],
            'MEDIUM': self.COLORS['warning'],
            'HIGH': self.COLORS['danger'],
            'VERY_HIGH': self.COLORS['danger'],
            'EXTREME': self.COLORS['danger'],
            'COIN_FLIP': '#ff6b6b'
        }
        risk_color = risk_colors.get(risk_level, self.COLORS['warning'])
        
        risk_frame = tk.Frame(info_frame, bg=self.COLORS['card_bg'])
        risk_frame.pack(side=tk.LEFT)
        
        risk_label = tk.Label(
            risk_frame,
            text=f"Riesgo: {risk_level}",
            font=('Segoe UI', 10, 'bold'),
            bg=self.COLORS['card_bg'],
            fg=risk_color
        )
        risk_label.pack(anchor='w')
        
        confidence = prediction.get('confidence', 0)
        conf_label = tk.Label(
            risk_frame,
            text=f"Confianza: {confidence}%",
            font=('Segoe UI', 9),
            bg=self.COLORS['card_bg'],
            fg=self.COLORS['text_secondary']
        )
        conf_label.pack(anchor='w')
        
        # Edge
        edge = prediction.get('edge', 0)
        edge_label = tk.Label(
            info_frame,
            text=f"Edge: {edge}%",
            font=('Segoe UI', 10),
            bg=self.COLORS['card_bg'],
            fg=self.COLORS['text_secondary']
        )
        edge_label.pack(side=tk.RIGHT)
        
        # Recomendación
        rec_frame = tk.Frame(card, bg=self.COLORS['card_bg'])
        rec_frame.pack(fill=tk.X, pady=(10, 0))
        
        recommendation = prediction.get('bet_recommendation', '')
        should_bet = prediction.get('should_bet', False)
        
        rec_bg = self.COLORS['bg_light']
        rec_label = tk.Label(
            rec_frame,
            text=recommendation,
            font=('Segoe UI', 9),
            bg=rec_bg,
            fg=self.COLORS['text'],
            padx=10,
            pady=8,
            wraplength=500,
            justify=tk.LEFT
        )
        rec_label.pack(fill=tk.X)
        
        # Warning para juegos 50-50
        if risk_level == 'COIN_FLIP':
            warning_frame = tk.Frame(card, bg='#4a1a1a')
            warning_frame.pack(fill=tk.X, pady=(10, 0))
            
            warning_label = tk.Label(
                warning_frame,
                text="ADVERTENCIA: Este juego es prácticamente 50-50. Apostar aquí es como lanzar una moneda. NO APOSTAR.",
                font=('Segoe UI', 9, 'bold'),
                bg='#4a1a1a',
                fg='#ff6b6b',
                padx=10,
                pady=8,
                wraplength=500,
                justify=tk.LEFT
            )
            warning_label.pack(fill=tk.X)
        
        return card
    
    def _on_frame_configure(self, event):
        """Actualiza el scrollregion del canvas."""
        self.games_canvas.configure(scrollregion=self.games_canvas.bbox('all'))
    
    def _on_canvas_configure(self, event):
        """Ajusta el ancho del frame interno."""
        self.games_canvas.itemconfig(self.canvas_window, width=event.width)
    
    def _on_mousewheel(self, event):
        """Maneja el scroll con la rueda del mouse."""
        self.games_canvas.yview_scroll(int(-1 * (event.delta / 120)), 'units')
    
    def _prev_day(self):
        """Va al día anterior."""
        self.selected_date -= timedelta(days=1)
        self._update_date_label()
        self._refresh_games()
    
    def _next_day(self):
        """Va al día siguiente."""
        self.selected_date += timedelta(days=1)
        self._update_date_label()
        self._refresh_games()
    
    def _update_date_label(self):
        """Actualiza el label de la fecha."""
        self.date_label.config(text=self.selected_date.strftime('%A, %B %d, %Y'))
    
    def _edit_bankroll(self):
        """Abre diálogo para editar el bankroll."""
        current = self.bankroll_manager.get_bankroll()
        
        dialog = tk.Toplevel(self.root)
        dialog.title("Editar Bankroll")
        dialog.geometry("300x150")
        dialog.configure(bg=self.COLORS['bg_dark'])
        dialog.transient(self.root)
        dialog.grab_set()
        
        # Centrar
        dialog.geometry(f"+{self.root.winfo_x() + 550}+{self.root.winfo_y() + 350}")
        
        tk.Label(
            dialog,
            text="Nuevo Bankroll:",
            font=('Segoe UI', 12),
            bg=self.COLORS['bg_dark'],
            fg=self.COLORS['text']
        ).pack(pady=(20, 10))
        
        entry = tk.Entry(
            dialog,
            font=('Segoe UI', 14),
            bg=self.COLORS['bg_light'],
            fg=self.COLORS['text'],
            insertbackground=self.COLORS['text'],
            width=15,
            justify='center'
        )
        entry.insert(0, f"{current:.2f}")
        entry.pack(pady=5)
        entry.select_range(0, tk.END)
        entry.focus()
        
        def save():
            try:
                new_amount = float(entry.get())
                if new_amount > 0:
                    self.bankroll_manager.set_bankroll(new_amount)
                    self._update_bankroll_display()
                    dialog.destroy()
                else:
                    messagebox.showerror("Error", "El bankroll debe ser mayor a 0")
            except ValueError:
                messagebox.showerror("Error", "Ingrese un número válido")
        
        tk.Button(
            dialog,
            text="Guardar",
            font=('Segoe UI', 11),
            bg=self.COLORS['accent'],
            fg=self.COLORS['text'],
            bd=0,
            padx=30,
            pady=8,
            command=save
        ).pack(pady=15)
    
    def _update_bankroll_display(self):
        """Actualiza la visualización del bankroll."""
        bankroll = self.bankroll_manager.get_bankroll()
        stats = self.bankroll_manager.get_statistics()
        
        self.bankroll_label.config(text=f"${bankroll:,.2f}")
        
        change = stats.get('bankroll_change', 0)
        change_pct = stats.get('bankroll_change_pct', 0)
        change_color = self.COLORS['success'] if change >= 0 else self.COLORS['danger']
        change_sign = '+' if change >= 0 else ''
        
        self.change_label.config(
            text=f"{change_sign}${change:,.2f} ({change_sign}{change_pct:.1f}%)",
            fg=change_color
        )
        
        # Actualizar estadísticas
        stats_data = {
            "Apuestas": str(stats.get('total_bets', 0)),
            "Ganadas": str(stats.get('wins', 0)),
            "Perdidas": str(stats.get('losses', 0)),
            "Win Rate": f"{stats.get('win_rate', 0):.1f}%",
            "ROI": f"{stats.get('roi', 0):.1f}%",
            "Profit": f"${stats.get('total_profit', 0):,.2f}",
        }
        
        for label, value in stats_data.items():
            if label in self.stats_labels:
                val_color = self.COLORS['text']
                if label in ["ROI", "Profit"]:
                    try:
                        num_val = float(value.replace('$', '').replace(',', '').replace('%', ''))
                        val_color = self.COLORS['success'] if num_val >= 0 else self.COLORS['danger']
                    except:
                        pass
                self.stats_labels[label].config(text=value, fg=val_color)
    
    def _load_initial_data(self):
        """Carga datos iniciales."""
        self._refresh_games()
    
    def _refresh_games(self):
        """Refresca la lista de juegos."""
        if self.loading:
            return
        
        self.loading = True
        
        # Limpiar juegos anteriores
        for widget in self.games_inner_frame.winfo_children():
            widget.destroy()
        
        # Mostrar loading
        self.loading_label = tk.Label(
            self.games_inner_frame,
            text="⏳ Cargando juegos y analizando datos...",
            font=('Segoe UI', 14),
            bg=self.COLORS['bg_dark'],
            fg=self.COLORS['text_secondary']
        )
        self.loading_label.pack(pady=50)
        
        # Cargar en thread separado
        thread = threading.Thread(target=self._fetch_and_analyze)
        thread.daemon = True
        thread.start()
    
    def _fetch_and_analyze(self):
        """Obtiene juegos y genera predicciones."""
        try:
            date_str = self.selected_date.strftime('%Y-%m-%d')
            games = self.data_fetcher.get_games_by_date(date_str)
            
            predictions = []
            for game in games:
                try:
                    features = self.data_fetcher.compile_game_features(game)
                    prediction = self.model.predict(features)
                    prediction['game_id'] = game['game_id']
                    predictions.append(prediction)
                except Exception as e:
                    print(f"Error predicting game: {e}")
            
            self.predictions = predictions
            
            # Actualizar UI en el thread principal
            self.root.after(0, self._update_games_display)
            
        except Exception as e:
            print(f"Error fetching games: {e}")
            self.root.after(0, lambda: self._show_error(str(e)))
        finally:
            self.loading = False
    
    def _update_games_display(self):
        """Actualiza la visualización de juegos."""
        # Limpiar
        for widget in self.games_inner_frame.winfo_children():
            widget.destroy()
        
        if not self.predictions:
            no_games = tk.Label(
                self.games_inner_frame,
                text="No hay juegos programados para esta fecha",
                font=('Segoe UI', 14),
                bg=self.COLORS['bg_dark'],
                fg=self.COLORS['text_secondary']
            )
            no_games.pack(pady=50)
            self.games_count_label.config(text="0 juegos")
            return
        
        # Crear cards para cada juego
        for pred in self.predictions:
            self._create_game_card(pred)
        
        self.games_count_label.config(text=f"{len(self.predictions)} juegos")
        
        # Actualizar plan de apuestas
        self._update_betting_plan()
    
    def _update_betting_plan(self):
        """Actualiza el plan de apuestas."""
        # Limpiar plan anterior
        for widget in self.plan_frame.winfo_children():
            widget.destroy()
        
        plan = self.bankroll_manager.generate_betting_plan(self.predictions)
        
        # Resumen
        summary_text = f"""
Análisis del día:
  Juegos totales: {len(self.predictions)}
  Apuestas recomendadas: {plan['total_bets']}
  Juegos a evitar: {plan['games_avoided']}

Plan financiero:
  Riesgo total: ${plan['total_risk']:.2f} ({plan['risk_percentage']:.1f}%)
  Ganancia potencial: ${plan['total_potential_profit']:.2f}
  Probabilidad promedio: {plan['average_win_probability']:.1f}%
"""
        
        summary_label = tk.Label(
            self.plan_frame,
            text=summary_text,
            font=('Segoe UI', 9),
            bg=self.COLORS['card_bg'],
            fg=self.COLORS['text'],
            justify=tk.LEFT,
            anchor='w'
        )
        summary_label.pack(anchor='w', fill=tk.X)
        
        # Lista de apuestas recomendadas
        if plan['betting_plan']:
            tk.Label(
                self.plan_frame,
                text="\nApuestas sugeridas:",
                font=('Segoe UI', 10, 'bold'),
                bg=self.COLORS['card_bg'],
                fg=self.COLORS['text']
            ).pack(anchor='w', pady=(10, 5))
            
            for bet in plan['betting_plan'][:5]:  # Máximo 5
                bet_text = f"• {bet['predicted_winner']}: ${bet['recommended_bet']:.2f}"
                bet_label = tk.Label(
                    self.plan_frame,
                    text=bet_text,
                    font=('Segoe UI', 9),
                    bg=self.COLORS['card_bg'],
                    fg=self.COLORS['success']
                )
                bet_label.pack(anchor='w')
    
    def _show_error(self, message: str):
        """Muestra un error."""
        for widget in self.games_inner_frame.winfo_children():
            widget.destroy()
        
        error_label = tk.Label(
            self.games_inner_frame,
            text=f"Error: {message}",
            font=('Segoe UI', 12),
            bg=self.COLORS['bg_dark'],
            fg=self.COLORS['danger']
        )
        error_label.pack(pady=50)


def main():
    """Función principal."""
    root = tk.Tk()
    app = MLBBettingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
