"""MoneyPuck(선수/슈팅 zip) -> 다음 경기용 경기 전 지표.
build_all_features.py 의 함수를 글자 그대로 가져와 같은 계산을 한다(검증: 과거 경기에서 학습 표 값과 대조).
'다음 경기' 계산법: 팀마다 값이 0 인 자리 줄(placeholder) 하나를 실제 경기 끝에 붙이고 같은 롤링 계산을 돌린다.
자리 줄은 shift(1) 때문에 자기 값은 쓰이지 않으므로, 그 줄의 롤링 값 = 그 팀의 직전 경기까지의 값이다."""
import re, zipfile
import numpy as np
import pandas as pd

SEASONS = [2019, 2020, 2021, 2022, 2023, 2024]
SITS = ["all", "5on5", "5on4", "4on5"]
WINDOWS = [5, 10, 20]

def read_zip_csv(path, usecols=None):
    z = zipfile.ZipFile(path)
    name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
    return pd.read_csv(z.open(name), usecols=usecols, low_memory=False)


def skater_team_game(df):
    """상황별 모든 I_F_* 수치 + 팀 반칙/페이스오프/블록 등을 팀-경기로 합친다."""
    df = df[df["position"] != "G"]
    num = [c for c in df.columns if c.startswith("I_F_")] + \
          ["penalties", "penalityMinutes", "penaltiesDrawn", "penalityMinutesDrawn",
           "faceoffsWon", "faceoffsLost", "shotsBlockedByPlayer", "icetime"]
    num = [c for c in num if c in df.columns]
    keys = ["gameId", "season", "playerTeam", "opposingTeam", "home_or_away", "gameDate"]
    parts = []
    for s in SITS:
        d = df[df["situation"] == s].groupby(keys)[num].sum()
        d.columns = [f"{s}__{c}" for c in d.columns]
        parts.append(d)
    out = pd.concat(parts, axis=1).reset_index().fillna(0)
    # 팀 시간: 5on5/5on4 은 5명 합산 -> /5, 4on5 는 /4, all 은 /5
    for s, k in (("all", 5), ("5on5", 5), ("5on4", 5), ("4on5", 4)):
        out[f"{s}__sec"] = out[f"{s}__icetime"] / k
    return out.rename(columns={"gameId": "game_id", "playerTeam": "team", "opposingTeam": "opp",
                               "gameDate": "date"})


SHOT_TYPES = ["WRIST", "SLAP", "SNAP", "BACK", "DEFL", "TIP", "WRAP"]


def shots_team_game(df, year):
    df = df.copy()
    df["game_id"] = year * 1_000_000 + df["game_id"].astype(int)
    df["shooter_team"] = np.where(df["isHomeTeam"] == 1, df["homeTeamCode"], df["awayTeamCode"])
    g = df.groupby(["game_id", "shooter_team"])
    out = pd.DataFrame({
        "att": g.size(),
        "xg": g["xGoal"].sum(),
        "goals": g["goal"].sum(),
        "sog": g["shotWasOnGoal"].sum(),
        "dist_mean": g["shotDistance"].mean(),
        "angle_mean": g["shotAngleAdjusted"].mean(),
        "rush": g["shotRush"].sum(),
        "rebound": g["shotRebound"].sum(),
        "gen_rebound": g["shotGeneratedRebound"].sum(),
        "empty_net": g["shotOnEmptyNet"].sum(),
        "xrebound": g["xRebound"].sum(),
        "xfroze": g["xFroze"].sum(),
        "since_last_event": g["timeSinceLastEvent"].mean(),
        "speed_last": g["speedFromLastEvent"].mean(),
        "since_faceoff": g["timeSinceFaceoff"].mean(),
        "close_shots": g["shotDistance"].apply(lambda s: (s < 20).sum()),
        "far_shots": g["shotDistance"].apply(lambda s: (s > 45).sum()),
        "mean_xg_per_att": g["xGoal"].mean(),
        "period3_att": g["period"].apply(lambda s: (s == 3).sum()),
    })
    p1 = df[df["period"] == 1].groupby(["game_id", "shooter_team"])
    out["p1_att"] = p1.size(); out["p1_xg"] = p1["xGoal"].sum(); out["p1_goals"] = p1["goal"].sum()
    out["p1_sog"] = p1["shotWasOnGoal"].sum(); out["p1_rush"] = p1["shotRush"].sum()
    out["p1_rebound"] = p1["shotRebound"].sum(); out["p1_xrebound"] = p1["xRebound"].sum()
    out["p1_close_shots"] = p1["shotDistance"].apply(lambda s: (s < 20).sum())
    out["p1_hd_shots"] = p1["xGoal"].apply(lambda s: (s >= 0.2).sum())
    out["p1_xg_per_att"] = p1["xGoal"].mean()
    for t in SHOT_TYPES:
        out[f"type_{t}"] = g["shotType"].apply(lambda s, t=t: (s == t).sum())
    out = out.reset_index().rename(columns={"shooter_team": "team"})
    out.columns = ["game_id", "team"] + [f"sh__{c}" for c in out.columns[2:]]
    return out


def rolling_features(tg, base_cols, rate_den):
    """팀별 날짜순 정렬을 가정. 직전 경기들만으로 창별 평균을 만든다 (현재 경기 제외)."""
    out = {}
    grp = tg.groupby("team", sort=False)
    sgrp = tg.groupby(["team", "season"], sort=False)
    cols_u = list(dict.fromkeys(base_cols + ["one"] + list(rate_den.values())))
    cum = grp[cols_u].cumsum()
    scum = sgrp[cols_u].cumsum()
    cum_prev = cum.groupby(tg["team"]).shift(1)
    scum_prev = scum.groupby([tg["team"], tg["season"]]).shift(1)
    for w in WINDOWS:
        far = cum.groupby(tg["team"]).shift(w + 1).fillna(0)
        win = cum_prev - far
        n = win["one"]
        ok = n >= 3
        for c in base_cols:
            den = win[rate_den[c]] if c in rate_den else n
            out[f"{c}__l{w}"] = (win[c] / den.replace(0, np.nan)).where(ok)
    n = scum_prev["one"]
    for c in base_cols:
        den = scum_prev[rate_den[c]] if c in rate_den else n
        out[f"{c}__szn"] = (scum_prev[c] / den.replace(0, np.nan)).where(n >= 3)
    return pd.DataFrame(out, index=tg.index)



# ======================================================================== 여기부터 새 코드
FIX = {"T.B": "TBL", "N.J": "NJD", "S.J": "SJS", "L.A": "LAK"}


def load_tg(zips):
    """zips: [(시즌 시작연도, skaters zip 경로, shots zip 경로), ...] -> 팀-경기 표 (build_all_features.main 과 같은 순서)"""
    sk_all, sh_all = [], []
    for y, skp, shp in zips:
        sk_all.append(skater_team_game(read_zip_csv(skp)))
        sh_all.append(shots_team_game(read_zip_csv(shp), y))
    tg = pd.concat(sk_all, ignore_index=True)
    sh = pd.concat(sh_all, ignore_index=True)
    tg = tg.merge(sh, on=["game_id", "team"], how="left")
    tg["team"] = tg["team"].replace(FIX)
    tg["opp"] = tg["opp"].replace(FIX)
    tg["game_id"] = tg["game_id"].astype("int64")
    tg["date"] = pd.to_datetime(tg["date"].astype(str), format="%Y%m%d")
    return tg


def prep_tg(tg):
    """원본 main() 의 '상대 값(A_)', 분모 열, 정렬 부분. 반환 (tg, base, rate_den)"""
    value_cols = [c for c in tg.columns if "__" in c and not c.endswith("__icetime") and not c.endswith("__sec")]
    opp = tg[["game_id", "team"] + value_cols].copy()
    opp.columns = ["game_id", "opp"] + [f"A_{c}" for c in value_cols]
    tg = tg.merge(opp, on=["game_id", "opp"], how="left")
    tg["one"] = 1.0
    tg = tg.sort_values(["team", "date", "game_id"]).reset_index(drop=True)
    rate_den, den_cols = {}, {}
    for s in ("5on5", "5on4", "4on5"):
        tg[f"{s}__hrs"] = tg[f"{s}__sec"] / 3600.0
        den_cols[s] = f"{s}__hrs"
    for_cols = [c for c in value_cols] + [f"A_{c}" for c in value_cols]
    base = []
    for c in for_cols:
        if c.endswith("__icetime"):
            continue
        base.append(c)
        s = c.replace("A_", "").split("__")[0]
        if s in den_cols:
            rate_den[c] = den_cols[s]
    tg[base] = tg[base].astype(float)
    return tg, base, rate_den


def next_state(tg, base, rate_den, teams, season, date):
    """teams 각 팀의 '다음 경기 직전' 롤링 지표(+비율 지표). tg 는 진짜 경기만 들어 있어야 한다. 반환: DataFrame(index=팀)"""
    teams = list(teams)
    ph = pd.DataFrame({"team": teams})
    ph["season"] = season
    ph["date"] = pd.Timestamp(date)
    ph["game_id"] = 9_000_000_000 + np.arange(len(ph), dtype="int64")
    ph["one"] = 1.0
    for c in list(dict.fromkeys(base + list(rate_den.values()))):
        ph[c] = 0.0
    t2 = pd.concat([tg, ph], ignore_index=True).sort_values(["team", "date", "game_id"]).reset_index(drop=True)
    feat = rolling_features(t2, base, rate_den)
    # 비율 지표 (원본과 같은 식)
    for s in SITS:
        for name, f, ag in (("xg_share", f"{s}__I_F_xGoals", f"A_{s}__I_F_xGoals"),
                            ("corsi_share", f"{s}__I_F_shotAttempts", f"A_{s}__I_F_shotAttempts"),
                            ("hd_xg_share", f"{s}__I_F_highDangerxGoals", f"A_{s}__I_F_highDangerxGoals")):
            for suf in [f"l{w}" for w in WINDOWS] + ["szn"]:
                a_, b_ = feat.get(f"{f}__{suf}"), feat.get(f"{ag}__{suf}")
                if a_ is not None and b_ is not None:
                    feat[f"{s}__{name}__{suf}"] = a_ / (a_ + b_).replace(0, np.nan)
    is_ph = t2["game_id"].to_numpy() >= 9_000_000_000
    out = feat[is_ph].copy()
    out.index = t2.loc[is_ph, "team"].to_numpy()
    return out


def sched_feats(tg, team, venue, date, season, earlier_dates=()):
    """일정 지표: back_to_back, rest_days, venue_ga_l10 / venue_ga_szn (원본과 같은 정의)."""
    sub = tg[tg["team"] == team]
    dates = list(sub["date"]) + [pd.Timestamp(d) for d in earlier_dates]
    last = max(dates) if dates else None
    rest = float((pd.Timestamp(date) - last).days) if last is not None else np.nan
    out = {"rest_days": rest, "back_to_back": float(rest == 1) if rest == rest else 0.0}
    v = sub[sub["home_or_away"] == venue]["A_all__I_F_goals"].dropna()
    out["venue_ga_l10"] = float(v.iloc[-10:].mean()) if len(v.iloc[-10:]) >= 3 else np.nan
    s = sub[(sub["season"] == season) & (sub["home_or_away"] == venue)]["A_all__I_F_goals"].dropna()
    out["venue_ga_szn"] = float(s.mean()) if len(s) >= 3 else np.nan
    return out


PAIR = re.compile(r"^pair_att_(all|5on5)_(\w+)__(l10|l20|szn)$")


def game_features(games, tg, base, rate_den, st=None, season=None):
    """games: DataFrame(game_id, date, home, away). st: DataFrame(game_id, team, st__...) 또는 None.
    반환: 경기별 한 줄, 열 이름 'h_X','a_X','d_X' (X = 팀 지표 이름). 요청된 지표만이 아니라 가능한 전부."""
    games = games.sort_values(["date", "game_id"]).reset_index(drop=True)
    teams = sorted(set(games["home"]) | set(games["away"]))
    first = pd.Timestamp(games["date"].min())
    state = next_state(tg, base, rate_den, teams, season, first)
    rows, earlier = [], {}
    for g in games.itertuples():
        d = pd.Timestamp(g.date)
        rec = {"game_id": g.game_id}
        tv = {}
        for side, team, venue in (("h", g.home, "HOME"), ("a", g.away, "AWAY")):
            v = state.loc[team].to_dict()
            v.update(sched_feats(tg, team, venue, d, season, earlier.get(team, ())))
            if st is not None:
                srow = st[(st["game_id"] == g.game_id) & (st["team"] == team)]
                if len(srow):
                    v.update({k: srow.iloc[0][k] for k in st.columns if k.startswith("st__")})
            tv[side] = v
        for side in ("h", "a"):
            earlier.setdefault(g.home if side == "h" else g.away, []).append(d)
        keys = set(tv["h"]) & set(tv["a"])
        for k in keys:
            hv, av = tv["h"][k], tv["a"][k]
            rec["h_" + k], rec["a_" + k] = hv, av
            rec["d_" + k] = hv - av
        for sit in ("all", "5on5"):
            for m in ["xGoals", "shotsOnGoal", "highDangerxGoals", "goals", "scoreAdjustedUnblockedShotAttempts"]:
                for w in ("l10", "l20", "szn"):
                    hf, af = f"{sit}__I_F_{m}__{w}", f"{sit}__I_F_{m}__{w}"
                    hA, aA = f"A_{sit}__I_F_{m}__{w}", f"A_{sit}__I_F_{m}__{w}"
                    if hf in tv["h"] and hA in tv["a"]:
                        hv = tv["h"][hf] * tv["a"][aA]
                        av = tv["a"][af] * tv["h"][hA]
                        nm = f"pair_att_{sit}_{m}__{w}"
                        rec["h_" + nm], rec["a_" + nm], rec["d_" + nm] = hv, av, hv - av
        rows.append(rec)
    return pd.DataFrame(rows)
