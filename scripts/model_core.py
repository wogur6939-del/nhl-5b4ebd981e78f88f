"""패턴(지표 조합 + 모델 종류)으로 시장별 확률을 내는 핵심 코드.
PC 의 search_ga.prepare / ensemble_eval.fit_predict / rules_lgbm / tune_optuna 와 같은 방식을 그대로 따른다.
 - 2way: 홈 승리 확률 (연장·슛아웃 포함 공식 최종)
 - 3way: [홈승, 무, 원정승] 정규시간
 - team25 / team35: 한 경기를 홈줄·원정줄 두 줄로 쌓아 각 팀의 득점이 2.5 / 3.5 초과일 확률
 - dog15: 경기 전 Elo 가 낮은 팀(같거나 없으면 원정팀)에게 +1.5 를 줬을 때 지지 않을(2골 차 이상으로 지지 않을) 확률
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

C_REG = 0.05
LGB_DEFAULT = dict(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=60, subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0)
LINES = {"team25": 2.5, "team35": 3.5}


def _flip(f, g):
    """원정 줄에서 지표 f 의 값 (h_ 와 a_ 를 맞바꾸고 차이는 부호 반전)."""
    if f == "h_is_home":
        return np.zeros(len(g), dtype=np.float32)
    p, b = f[:2], f[2:]
    if p == "h_":
        return g["a_" + b].to_numpy(np.float32)
    if p == "a_":
        return g["h_" + b].to_numpy(np.float32)
    if p == "d_":
        return -g[f].to_numpy(np.float32)
    raise KeyError(f)


def _home(f, g):
    if f == "h_is_home":
        return np.ones(len(g), dtype=np.float32)
    return g[f].to_numpy(np.float32)


def weak_is_home(g):
    """약팀 = 경기 전 Elo 가 낮은 팀. 같거나 값이 없으면 원정팀."""
    eh, ea = g["h_st__elo"].to_numpy(float), g["a_st__elo"].to_numpy(float)
    return eh < ea


def build_rows(g, market, feats):
    """경기 표 g 에서 시장별 학습/예측용 행렬을 만든다. 반환: X, meta(DataFrame: game_id, side)
    side: 2way/3way = 'game', 팀 시장 = 'home'/'away' (줄을 쌓은 순서: 홈줄 전부, 원정줄 전부), dog15 = 'weak_home'/'weak_away'."""
    ids = g["game_id"].to_numpy()
    if market in ("2way", "3way"):
        X = g[feats].to_numpy(np.float32)
        return X, pd.DataFrame({"game_id": ids, "side": "game"})
    Xh = np.column_stack([_home(f, g) for f in feats])
    Xa = np.column_stack([_flip(f, g) for f in feats])
    if market in LINES:
        return np.vstack([Xh, Xa]), pd.DataFrame({"game_id": np.r_[ids, ids], "side": ["home"] * len(g) + ["away"] * len(g)})
    if market == "dog15":
        wh = weak_is_home(g)
        X = np.where(wh[:, None], Xh, Xa)
        return X, pd.DataFrame({"game_id": ids, "side": np.where(wh, "weak_home", "weak_away")})
    raise ValueError(market)


def make_y(g, market):
    """정답. 득점이 없는 경기는 NaN."""
    if market == "2way":
        return g["y_2way"].to_numpy(float)
    if market == "3way":
        return g["y_3way"].to_numpy(float)
    hg, ag = g["home_goals"].to_numpy(float), g["away_goals"].to_numpy(float)
    if market in LINES:
        L = LINES[market]
        return np.r_[(hg > L).astype(float), (ag > L).astype(float)] * np.where(np.isnan(np.r_[hg, ag]), np.nan, 1.0)
    if market == "dog15":
        yh = ((ag - hg) < 2).astype(float); ya = ((hg - ag) < 2).astype(float)
        bad = np.isnan(hg) | np.isnan(ag)
        y = np.where(weak_is_home(g), yh, ya); y[bad] = np.nan
        return y
    raise ValueError(market)


def season_of(g, market):
    s = g["season"].to_numpy(int)
    return np.r_[s, s] if market in LINES else s


def fit(kind, params, X, y):
    """학습된 모델(딕셔너리). logit: 중앙값 채움 + 표준화 + 로지스틱 / lgbm: LightGBM(결측 그대로)."""
    if kind == "logit":
        med = np.nanmedian(X, axis=0)
        Xf = np.where(np.isnan(X), med, X)
        mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
        m = LogisticRegression(C=params.get("C", C_REG), max_iter=500).fit((Xf - mu) / sd, y.astype(int))
        return {"kind": "logit", "med": med, "mu": mu, "sd": sd, "m": m}
    m = lgb.LGBMClassifier(**params, verbose=-1, n_jobs=2).fit(X, y.astype(int))
    return {"kind": "lgbm", "m": m}


def predict(model, X):
    if model["kind"] == "logit":
        Xf = np.where(np.isnan(X), model["med"], X)
        p = model["m"].predict_proba((Xf - model["mu"]) / model["sd"])
    else:
        p = model["m"].predict_proba(X)
    return p[:, 1] if p.shape[1] == 2 else p


def hit(y, p):
    return float((p.argmax(1) == y).mean()) if np.ndim(p) == 2 else float(((p > 0.5) == y).mean())


def logloss(y, p):
    if np.ndim(p) == 2:
        p = np.clip(p, 1e-6, 1); p = p / p.sum(1, keepdims=True)
        return float(-np.log(p[np.arange(len(y)), y.astype(int)]).mean())
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
