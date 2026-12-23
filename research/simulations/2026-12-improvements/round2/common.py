"""Shared: real pre-2000 inputs, project transforms/labels, closed-form p (bench.py)."""
import sys, pickle, warnings; from pathlib import Path
import numpy as np, pandas as pd
R=Path('/home/rodea/SecondDerivative-research'); H=Path(__file__).parent
sys.path.insert(0,str(R/'research/simulations/2026-12-improvements'))
warnings.filterwarnings('ignore')
from bench import contrast, cos_amps, cos_sf
from second_derivative.backtest import labels as L, features as F, baselines as bl
from second_derivative.backtest.window import TRAINING
from second_derivative.indicators.compute import *
from second_derivative.indicators import compute as C
from second_derivative.validation import scorecard as sc
from second_derivative.validation.metrics import auc, ranks
TESTS=[('coppock_curve','rebound'),('retrace_half','rebound'),('follow_through_day','rebound'),
       ('mood_momentum','bottoming'),('mood_safe_haven','bottoming'),('spx_drawdown','bottoming'),('coppock_curve','bottoming')]
def disc(grid): return np.array([1970<=d.year<=1989 for d in grid])
