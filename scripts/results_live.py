"""경기 결과(NHL 공개 API) -> 경기 전 확정 지표(st__: Elo, 최근 득실점 등).
static_new.py 의 계산(features_for_day)을 그대로 따른다. 정의는 그 파일 머리말과 같다.
 - 이력 = 경기 날짜 기준 직전 3년, 정규시간 득실점, 승자는 연장/슛아웃 포함 최종 승자
 - Elo: 3년 창 시작 1500, K=20, 홈 가산 0, 하루 단위 갱신
 - 결과가 쓰이는 시점: 정규시즌은 다음 날부터(lag 1), 플레이오프는 이틀 뒤(lag 2)
 - 휴식일: 직전 경기(뉴욕 날짜) 간격 - 1
정규시간 득점은 API 의 최종 점수와 마지막 피리어드 종류로 구한다: 연장/슛아웃 경기는 정규시간 동점이므로 승자 점수에서 1을 뺀다."""
import datetime as dt
from collections import defaultdict
from itertools import groupby
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
TEAM_FIX = {"T.B": "TBL", "N.J": "NJD", "S.J": "SJS", "L.A": "LAK"}
norm = lambda t: TEAM_FIX.get(t, t)
WINDOWS = ("last5", "last10", "last20", "season", "weighted3y", "home3y", "away3y")
VERIFIED_YEARS = {2020, 2021, 2022, 2023, 2024}
SCHED = "https://api-web.nhle.com/v1/schedule/%s"


# ---------------------------------------------------------------- API -> 결과 목록
def game_from_api(g, day):
    """schedule 의 경기 하나 -> 결과 딕셔너리 (끝난 정규시즌/플레이오프만, 아니면 None)"""
    if g.get("gameState") not in ("OFF", "FINAL") or g.get("gameType") not in (2, 3):
        return None
    h, a = g["homeTeam"], g["awayTeam"]
    hs, as_ = h.get("score"), a.get("score")
    if hs is None or as_ is None or hs == as_:
        return None
    end = (g.get("gameOutcome") or {}).get("lastPeriodType") or (g.get("periodDescriptor") or {}).get("periodType") or "REG"
    ext = end in ("OT", "SO")
    gf = hs - 1 if (ext and hs > as_) else hs
    ga = as_ - 1 if (ext and as_ > hs) else as_
    start = dt.datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00"))
    season = int(str(g["id"])[:4])
    return {"id": int(g["id"]), "season": season, "type": int(g["gameType"]), "day": day, "ny_day": start.astimezone(NY).date().isoformat(),
            "home": norm(h["abbrev"]), "away": norm(a["abbrev"]), "gf": int(gf), "ga": int(ga),
            "winner": norm(h["abbrev"]) if hs > as_ else norm(a["abbrev"]), "end": end}


def fetch_results(get_json, start, end, sleep=None):
    """start..end(날짜) 사이 끝난 경기. 일정 API 는 한 번에 일주일치를 돌려준다."""
    out, d = {}, start
    while d <= end:
        j, _ = get_json(SCHED % d.isoformat())
        for wk in j.get("gameWeek", []):
            day = wk.get("date")
            if not day or not (start.isoformat() <= day <= end.isoformat()):
                continue
            for g in wk.get("games", []):
                r = game_from_api(g, day)
                if r:
                    out[r["id"]] = r
        d += dt.timedelta(days=7)
        if sleep:
            sleep()
    return out


def to_games(rows):
    """저장 형식(문자열 날짜) -> 계산용(date 객체, lag 포함), 날짜순"""
    games = []
    for r in rows:
        x = dict(r)
        x["day"] = dt.date.fromisoformat(r["day"]); x["ny_day"] = dt.date.fromisoformat(r["ny_day"])
        x["kind"] = "REG" if r["type"] == 2 else "PLAYOFF"
        x["lag"] = 1 if (r["type"] == 2 and (r["season"] in VERIFIED_YEARS or r["season"] >= 2025)) else 2
        games.append(x)
    games.sort(key=lambda g: (g["day"], g["id"]))
    return games


# ---------------------------------------------------------------- 지표 (static_new.py 와 같은 계산)
def window_start(d):
    try:
        return d.replace(year=d.year - 3)
    except ValueError:
        return d.replace(year=d.year - 3, day=28)


def recent(hist, n):
    """hist: 최신 -> 과거. 경계 날짜는 통째로 포함."""
    if len(hist) <= n:
        return hist
    cut = hist[n - 1]["day"]
    return [h for h in hist if h["day"] >= cut]


def features_for_day(D, todays, all_games_sorted, sched_future=()):
    """todays: [{'id','day','season','home','away'}, ...] (아직 안 한 경기). sched_future: 결과가 아직 없는 이전 예정 경기들의 뉴욕 날짜
    (prior 계산에 같이 쓴다: 어제 경기가 아직 기록에 없어도 휴식일이 맞게)."""
    ws = window_start(D)
    elig = [g for g in all_games_sorted if ws <= g["day"] < D and g["day"] + dt.timedelta(days=g["lag"]) <= D]
    ratings, hist = {}, defaultdict(list)
    for _, batch in groupby(elig, key=lambda g: g["day"]):
        ch = defaultdict(float)
        for g in batch:
            for t in (g["home"], g["away"]):
                hist[t].append(g)
            hr, ar = ratings.get(g["home"], 1500), ratings.get(g["away"], 1500)
            delta = 20 * ((g["winner"] == g["home"]) - 1 / (1 + 10 ** ((ar - hr) / 400)))
            ch[g["home"]] += delta; ch[g["away"]] -= delta
        for t, d in ch.items():
            ratings[t] = ratings.get(t, 1500) + d
    prior = defaultdict(list)
    for g in all_games_sorted:
        if ws <= g["ny_day"] < D:
            prior[g["home"]].append(g["ny_day"]); prior[g["away"]].append(g["ny_day"])
    for f in sched_future:
        if ws <= f["ny_day"] < D:
            prior[f["home"]].append(f["ny_day"]); prior[f["away"]].append(f["ny_day"])
    rows = []
    for G in todays:
        for team in (G["home"], G["away"]):
            h = list(reversed(hist[team]))
            row = {"game_id": G["id"], "team": team, "st__previous_games": len(h), "st__elo": ratings.get(team, np.nan)}
            if prior[team]:
                rest = (G["day"] - max(prior[team])).days - 1
                row["st__rest_days"] = rest; row["st__back_to_back"] = float(rest == 0)
            for w in WINDOWS:
                pool = h
                if w.startswith("last"):
                    pool = recent(h, int(w[4:]))
                elif w == "season":
                    pool = [x for x in h if x["season"] == G["season"]]
                elif w in ("home3y", "away3y"):
                    pool = [x for x in h if (team == x["home"]) == (w == "home3y")]
                if pool:
                    wt = [2 ** (-(G["day"] - x["day"]).days / 365) if w == "weighted3y" else 1.0 for x in pool]
                    for stat in ("gf", "ga"):
                        vals = [x["gf"] if (team == x["home"]) == (stat == "gf") else x["ga"] for x in pool]
                        row[f"st__{stat}_{w}"] = sum(v * q for v, q in zip(vals, wt)) / sum(wt)
            rec = recent(h, 10)
            if rec:
                row["st__final_win_last10"] = float(np.mean([x["winner"] == team for x in rec]))
                row["st__reg_draw_last10"] = float(np.mean([x["gf"] == x["ga"] for x in rec]))
                row["st__ot_entry_last10"] = float(np.mean([x["end"] in ("OT", "SO") for x in rec]))
            rows.append(row)
    return pd.DataFrame(rows)
