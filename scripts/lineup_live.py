"""선수 이력과 라인업 지표 (표준 라이브러리만 쓴다: 설치 없이 바로 돈다).
 - player_hist.json : 선수별 누적 [경기수, 포인트, 골, 슈팅, 포지션], 팀별 직전 경기 출전 명단, 경기별 슈팅 수
 - 라인업 지표(st__lu_*)는 build_extra.lineup_static 과 같은 식:
     ppg = (포인트+4)/(경기수+10), 골 = (골+1)/(경기수+10), 슈팅 = (슈팅+20)/(경기수+10), 이력은 그 날짜 '이전'만
 - 명단의 출처 3가지: NHL 공식 확정 명단(play-by-play rosterSpots) > Daily Faceoff 기자 라인업 > 직전 경기 명단
"""
import csv, gzip, json, math, os, re, time, unicodedata, datetime as dt
import concurrent.futures as cf
import common as C

NHL = "https://api-web.nhle.com/v1"
SCHED = NHL + "/schedule/%s"
BOX = NHL + "/gamecenter/%d/boxscore"
PBP = NHL + "/gamecenter/%d/play-by-play"
ROSTER = NHL + "/roster/%s/current"
DFO_URL = "https://www.dailyfaceoff.com/teams/%s/line-combinations"
DFO_UA = {"User-Agent": "Mozilla/5.0 (compatible; nhl-board personal research; low rate)", "Accept": "text/html"}
FIRST_DAY = "2021-01-13"          # 표의 선수 이력이 시작되는 날 (2020-21 시즌 개막)
CHECK_FROM = "2025-10-01"         # 표와 맞는지 대조할 구간
TEAM_FIX = {"T.B": "TBL", "N.J": "NJD", "S.J": "SJS", "L.A": "LAK"}
BLOCK = {"FUT", "PRE", "LIVE", "CRIT"}
DONE = {"OFF", "FINAL"}
FEATS = ("st__lu_ppg_sum", "st__lu_top6f_ppg", "st__lu_top4d_ppg", "st__lu_goals_sum", "st__lu_sog_sum")
EXTRA = ("st__g_prev_started_yesterday", "A_x__bs_sog__szn")
DFO_SLUG = {"ANA": "anaheim-ducks", "BOS": "boston-bruins", "BUF": "buffalo-sabres", "CGY": "calgary-flames",
            "CAR": "carolina-hurricanes", "CHI": "chicago-blackhawks", "COL": "colorado-avalanche",
            "CBJ": "columbus-blue-jackets", "DAL": "dallas-stars", "DET": "detroit-red-wings", "EDM": "edmonton-oilers",
            "FLA": "florida-panthers", "LAK": "los-angeles-kings", "MIN": "minnesota-wild", "MTL": "montreal-canadiens",
            "NSH": "nashville-predators", "NJD": "new-jersey-devils", "NYI": "new-york-islanders", "NYR": "new-york-rangers",
            "OTT": "ottawa-senators", "PHI": "philadelphia-flyers", "PIT": "pittsburgh-penguins", "SJS": "san-jose-sharks",
            "SEA": "seattle-kraken", "STL": "st-louis-blues", "TBL": "tampa-bay-lightning", "TOR": "toronto-maple-leafs",
            "UTA": "utah-mammoth", "VAN": "vancouver-canucks", "VGK": "vegas-golden-knights", "WSH": "washington-capitals",
            "WPG": "winnipeg-jets"}
NAN = float("nan")


def norm(t):
    return TEAM_FIX.get(t, t)


def isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def clean(v):
    """JSON 에 NaN 을 쓰지 않도록 None 으로."""
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


# ---------------------------------------------------------------- 선수 이력
def new_hist():
    return {"v": 1, "through": None, "p": {}, "last": {}, "sog": {}, "n_games": 0}


def load_hist():
    h = C.read_json("player_hist.json")
    return h if isinstance(h, dict) and h.get("v") == 1 else new_hist()


def save_hist(h):
    if h["sog"]:
        top = max(int(k) // 1_000_000 for k in h["sog"])
        h["sog"] = {k: v for k, v in h["sog"].items() if int(k) // 1_000_000 >= top - 1}
    text = json.dumps(h, ensure_ascii=False, separators=(",", ":"))
    p = os.path.join(C.DATA, "player_hist.json")
    os.makedirs(C.DATA, exist_ok=True)
    try:
        with open(p, encoding="utf-8") as f:
            if f.read() == text:
                return False
    except FileNotFoundError:
        pass
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(p + ".tmp", p)
    return True


def parse_box(b):
    """끝난 경기의 박스스코어 -> 출전 스케이터와 팀 슈팅. 끝나지 않았거나 선수 정보가 없으면 None."""
    if b.get("gameState") not in DONE or b.get("gameType") not in (2, 3):
        return None
    pg = b.get("playerByGameStats") or {}
    out = {"id": int(b["id"]), "date": b["gameDate"], "season": int(b["season"]) // 10000, "type": int(b["gameType"]),
           "teams": {}, "sog": {}, "players": {}}
    for side in ("home", "away"):
        t = b[side + "Team"]
        d = pg.get(side + "Team") or {}
        sk = (d.get("forwards") or []) + (d.get("defense") or [])
        out["teams"][side] = norm(t["abbrev"])
        out["sog"][side] = t.get("sog")
        out["players"][side] = [(int(p["playerId"]), p.get("position") or "", int(p.get("points") or 0),
                                 int(p.get("goals") or 0), int(p.get("sog") or 0)) for p in sk]
    if not out["players"]["home"] or not out["players"]["away"]:
        return None
    return out


def lu_feats(hp, roster):
    """roster: [(pid, pos)] -> 라인업 지표 5개. hp: hist['p']."""
    ppg, gl, sg = [], [], []
    fw, df = [], []
    for pid, pos in roster:
        e = hp.get(str(pid)) or [0, 0, 0, 0, ""]
        gp = e[0]
        pp = (e[1] + 4.0) / (gp + 10.0)
        ppg.append(pp); gl.append((e[2] + 1.0) / (gp + 10.0)); sg.append((e[3] + 20.0) / (gp + 10.0))
        pos = pos or e[4] or ""
        if pos in ("C", "L", "R"):
            fw.append(pp)
        elif pos == "D":
            df.append(pp)
    fw.sort(reverse=True); df.sort(reverse=True)
    return {"st__lu_ppg_sum": sum(ppg), "st__lu_top6f_ppg": sum(fw[:6]), "st__lu_top4d_ppg": sum(df[:4]),
            "st__lu_goals_sum": sum(gl), "st__lu_sog_sum": sum(sg)}


def process_day(hist, boxes):
    """같은 날짜의 끝난 경기들: 지표는 '그 날 이전 이력'으로 먼저 계산하고, 그 다음에 이력을 갱신한다."""
    out = {}
    for b in boxes:
        out[b["id"]] = {s: lu_feats(hist["p"], [(p[0], p[1]) for p in b["players"][s]]) for s in ("home", "away")}
    for b in boxes:
        for s in ("home", "away"):
            for pid, pos, pts, gl, sg in b["players"][s]:
                e = hist["p"].setdefault(str(pid), [0, 0, 0, 0, ""])
                e[0] += 1; e[1] += pts; e[2] += gl; e[3] += sg
                if pos:
                    e[4] = pos
            hist["last"][b["teams"][s]] = [p[0] for p in b["players"][s]]
        if b["sog"]["home"] is not None and b["sog"]["away"] is not None:
            hist["sog"][str(b["id"])] = [b["sog"]["home"], b["sog"]["away"]]
        hist["n_games"] += 1
    return out


# ---------------------------------------------------------------- 따라잡기 (끝난 날짜를 차례로)
def sched_days(get_json, start, end):
    """start..end(date) 의 날짜별 경기 [{id,state}] (정규시즌·플레이오프만)."""
    days, d = {}, start
    while d <= end:
        j, _ = get_json(SCHED % d.isoformat())
        for wk in j.get("gameWeek", []):
            day = wk.get("date")
            if not day or not (start.isoformat() <= day <= end.isoformat()):
                continue
            gs = days.setdefault(day, {})
            for g in wk.get("games", []):
                if g.get("gameType") in (2, 3):
                    gs[int(g["id"])] = {"id": int(g["id"]), "state": g.get("gameState")}
        d += dt.timedelta(days=7)
    return {k: list(v.values()) for k, v in days.items()}


def fetch_boxes(get_json, ids, workers=8):
    """id -> parse_box 결과 / 예외"""
    def one(i):
        try:
            b, _ = get_json(BOX % i)
            return i, parse_box(b)
        except Exception as e:  # noqa
            return i, e
    out = {}
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, r in ex.map(one, ids):
            out[i] = r
    return out


def catch_up(hist, now, get_json=C.get_json, budget=1500, workers=8, keep_from=None, log=print):
    """hist['through'] 다음 날부터 '어제까지' 끝난 경기를 이력에 넣는다. 반환 (처리 날짜 수, 라인업 지표 {id:{...}}, 끝난 박스 목록)
    아직 안 끝난 경기가 있는 날이나 받기 실패가 있는 날에서 멈추고, 그 앞까지만 반영한다(다음 실행에서 이어감)."""
    end = dt.date.fromisoformat(C.hockey_day(now)) - dt.timedelta(days=1)
    start = dt.date.fromisoformat(hist["through"]) + dt.timedelta(days=1) if hist["through"] else dt.date.fromisoformat(FIRST_DAY)
    stats = {"days": 0, "games": 0, "stopped": None}
    keep_from = keep_from or CHECK_FROM
    lu, boxes_kept = {}, []
    if start > end:
        return stats, lu, boxes_kept
    days = sched_days(get_json, start, end)
    order = sorted(days)
    t0, i = time.time(), 0
    while i < len(order):
        if time.time() - t0 > budget:
            stats["stopped"] = "시간 제한"; break
        chunk = order[i:i + 7]
        ids = [g["id"] for d in chunk for g in days[d] if g["state"] in DONE]
        boxes = fetch_boxes(get_json, ids, workers)
        for d in chunk:
            gs = days[d]
            if any(g["state"] in BLOCK for g in gs):
                stats["stopped"] = "%s 에 아직 안 끝난 경기" % d; return stats, lu, boxes_kept
            parsed = []
            for g in gs:
                if g["state"] not in DONE:
                    continue
                r = boxes.get(g["id"])
                if r is None or isinstance(r, Exception):
                    stats["stopped"] = "%s 박스스코어 실패 %s" % (d, g["id"]); return stats, lu, boxes_kept
                parsed.append(r)
            res = process_day(hist, parsed)
            if d >= keep_from:
                for b in parsed:
                    lu[b["id"]] = {"day": d, "home": res[b["id"]]["home"], "away": res[b["id"]]["away"]}
                    boxes_kept.append(b)
            hist["through"] = d
            stats["days"] += 1; stats["games"] += len(parsed)
        i += 7
        log("이력 %s 까지 (%d경기)" % (hist["through"], stats["games"]))
    return stats, lu, boxes_kept


# ---------------------------------------------------------------- 표와 맞는지 대조 (한 번)
def lu_check(lu, table_path=None):
    """cloud 계산 라인업 지표 vs 표(train_base)의 같은 경기 값"""
    table_path = table_path or os.path.join(C.DATA, "train_base.csv.gz")
    want = {}
    with gzip.open(table_path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gid = int(r["game_id"])
            if gid in lu:
                want[gid] = r
    rep = {"n_games": len(want), "features": {}, "worst": []}
    for ft in FEATS:
        diffs = []
        for gid, r in want.items():
            for s, pre in (("home", "h_"), ("away", "a_")):
                v = r.get(pre + ft)
                if v in (None, ""):
                    continue
                diffs.append((abs(float(v) - lu[gid][s][ft]), gid, s))
        if diffs:
            ds = [x[0] for x in diffs]
            rep["features"][ft] = {"n": len(ds), "max": round(max(ds), 6), "mean": round(sum(ds) / len(ds), 8),
                                   "exact_share": round(sum(1 for x in ds if x < 1e-5) / len(ds), 4)}
            rep["worst"] += [{"ft": ft, "gid": g, "side": s, "diff": round(d, 6)} for d, g, s in sorted(diffs, reverse=True)[:3]]
    return rep


# ---------------------------------------------------------------- 결과 기반 지표 (전날 경기, 상대 슈팅 허용 평균)
def extra_feats(home, away, day, season, results, sog, fut=()):
    """results: 결과 행(dict: id, day, season, home, away), sog: {id문자열:[홈슈팅,원정슈팅]},
    fut: (날짜, 홈, 원정) 결과가 아직 없는 예정 경기. 반환 {'home':{...}, 'away':{...}}"""
    out = {}
    d0 = dt.date.fromisoformat(day)
    for side, team in (("home", home), ("away", away)):
        days = [r["day"] for r in results if r["day"] < day and (r["home"] == team or r["away"] == team)]
        days += [f[0] for f in fut if f[0] < day and (f[1] == team or f[2] == team)]
        gpy = float((d0 - dt.date.fromisoformat(max(days))).days == 1) if days else NAN
        opp = []
        for r in results:
            if r["season"] == season and r["day"] < day and (r["home"] == team or r["away"] == team):
                s = sog.get(str(r["id"]))
                if s:
                    opp.append(s[1] if r["home"] == team else s[0])
        out[side] = {"st__g_prev_started_yesterday": gpy, "A_x__bs_sog__szn": (sum(opp) / len(opp)) if len(opp) >= 3 else NAN}
    return out


def flat(h, a, names=None):
    """홈/원정 값 -> {'h_이름','a_이름','d_이름'}"""
    out = {}
    for k in (names or sorted(set(h) & set(a))):
        hv, av = h.get(k, NAN), a.get(k, NAN)
        hv = NAN if hv is None else hv; av = NAN if av is None else av
        out["h_" + k], out["a_" + k] = hv, av
        out["d_" + k] = hv - av
    return out


# ---------------------------------------------------------------- 이번 주 경기
def window_games(now, get_json=C.get_json, days=3):
    """미국 경기일 기준 오늘부터 days 일 안의 경기 (끝난 것도 포함)."""
    day = C.hockey_day(now)
    last = (dt.date.fromisoformat(day) + dt.timedelta(days=days - 1)).isoformat()
    j, _ = get_json(SCHED % day)
    out = []
    for wk in j.get("gameWeek", []):
        if not (day <= wk.get("date", "") <= last):
            continue
        for g in wk.get("games", []):
            if g.get("gameType") in (2, 3):
                out.append({"id": int(g["id"]), "day": wk["date"], "home": norm(g["homeTeam"]["abbrev"]),
                            "away": norm(g["awayTeam"]["abbrev"]), "start": g["startTimeUTC"], "state": g.get("gameState")})
    seen, res = set(), []
    for g in out:
        if g["id"] not in seen:
            seen.add(g["id"]); res.append(g)
    return res


# ---------------------------------------------------------------- 출처 1: NHL 공식 확정 명단
def nhl_lineup(get_json, gid):
    """play-by-play rosterSpots. 경기 전에는 전체 로스터(22~23명)가 먼저 보이고, 출전 명단이 확정되면 팀당 약 20명(스케이터 17~19 + 골리 1~2)이 된다.
    반환 {'state','n','home':[(pid,pos)]|None,'away':...}"""
    p, _ = get_json(PBP % gid)
    spots = p.get("rosterSpots") or []
    out = {"state": p.get("gameState"), "n": len(spots), "home": None, "away": None}
    for side in ("home", "away"):
        tid = (p.get(side + "Team") or {}).get("id")
        mine = [r for r in spots if r.get("teamId") == tid]
        sk = [(int(r["playerId"]), r["positionCode"]) for r in mine if r.get("positionCode") in ("C", "L", "R", "D")]
        gl = [r for r in mine if r.get("positionCode") == "G"]
        if 17 <= len(sk) <= 19 and 1 <= len(gl) <= 2:
            out[side] = sk
    return out


# ---------------------------------------------------------------- 출처 2: Daily Faceoff 기자 라인업
NEXT_RE = re.compile(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', re.S)


def get_text(url, headers=None, tries=2):
    import urllib.request
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers or C.UA)
            with urllib.request.urlopen(req, timeout=25) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:  # noqa
            last = e; time.sleep(3 * (i + 1))
    raise RuntimeError("요청 실패: %s (%s)" % (url, last))


def parse_dfo(html):
    m = NEXT_RE.search(html)
    if not m:
        raise ValueError("__NEXT_DATA__ 없음")
    c = json.loads(m.group(1))["props"]["pageProps"]["combinations"]
    sk, gl = [], []
    for p in c["players"]:
        if p.get("categoryIdentifier") != "ev":
            continue
        if p.get("groupIdentifier") == "g":
            gl.append(p["name"])
        else:
            sk.append({"name": p["name"], "pos": {"lw": "L", "c": "C", "rw": "R", "ld": "D", "rd": "D"}.get(p.get("positionIdentifier"), ""),
                       "grp": p.get("groupIdentifier"), "inj": p.get("injuryStatus")})
    return {"src": c.get("sourceName") or "", "at": c.get("updatedAt"), "sk": sk, "g": gl}


def name_key(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s.replace("-", " "))
    return " ".join(s.split())


def team_names(get_json, tri):
    """NHL 로스터 -> ({이름키: (pid,pos)}, {(성,이니셜): [(pid,pos)]})"""
    j, _ = get_json(ROSTER % tri)
    full, ini = {}, {}
    for grp in ("forwards", "defensemen"):
        for p in j.get(grp, []):
            fn, ln = p["firstName"]["default"], p["lastName"]["default"]
            pos = p.get("positionCode") or ""
            full[name_key(fn + " " + ln)] = (int(p["id"]), pos)
            ini.setdefault((name_key(ln), name_key(fn)[:1]), []).append((int(p["id"]), pos))
    return full, ini


def match_dfo(dfo, names):
    """DFO 스케이터 이름 -> NHL 선수 id. 모두 맞추지 못하면 None (그 라인업은 쓰지 않는다)."""
    full, ini = names
    out, bad = [], []
    for p in dfo["sk"]:
        k = name_key(p["name"])
        hit = full.get(k)
        if hit is None:
            parts = k.split()
            cand = ini.get((parts[-1] if parts else "", parts[0][:1] if parts else ""), [])
            hit = cand[0] if len(cand) == 1 else None
        if hit is None:
            bad.append(p["name"])
        else:
            out.append(hit)
    if bad or len(out) < 17 or len({x[0] for x in out}) != len(out):
        return None, bad
    return out, bad


def dfo_fresh(dfo, start_utc, hours=14):
    """'직전 경기' 자동 표시가 아니고, 경기 시작 14시간 전 ~ 시작 사이에 올라온 기자 라인업만 인정."""
    if not dfo or not dfo.get("at") or dfo["src"].startswith("Last Game"):
        return False
    at = C.parse_utc(dfo["at"]); st = C.parse_utc(start_utc)
    return st - dt.timedelta(hours=hours) <= at <= st
