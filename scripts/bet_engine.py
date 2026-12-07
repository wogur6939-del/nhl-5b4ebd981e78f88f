"""AI 묶음 베팅 엔진: 다리(선택)별 적중 확률 q 와 배당 o 로 하루 베팅을 정한다. 표준 라이브러리만 사용(클라우드용)."""
import math, itertools

def lg(p):
    p = min(max(p, 1e-4), 1 - 1e-4); return math.log(p / (1 - p))

def feats(l):
    return [lg(l["p"]), lg(l["pm"]), lg(l["p"]) - lg(l["pm"]), math.log(l["o"]), l["dog"], l["home"], l["draw"]]

def mlp_prob(m, x):
    """m = {'mu','sd','nets':[{'W':[...], 'b':[...]}]} relu 은닉층 + 시그모이드 출력, 여러 시드 평균."""
    z0 = [(a - mu) / sd for a, mu, sd in zip(x, m["mu"], m["sd"])]
    if m["kind"] == "logit":
        s = m["b"] + sum(w * v for w, v in zip(m["w"], z0))
        return 1 / (1 + math.exp(-s))
    ps = []
    for net in m["nets"]:
        h = z0
        for li, (W, b) in enumerate(zip(net["W"], net["b"])):
            h = [sum(h[i] * W[i][j] for i in range(len(h))) + b[j] for j in range(len(b))]
            if li < len(net["W"]) - 1:
                h = [max(0.0, v) for v in h]
        ps.append(1 / (1 + math.exp(-h[0])))
    return sum(ps) / len(ps)

def plan_day(legs, bank, P):
    """legs: [{gid, q, o, ...}]  bank: 현재 잔액. 반환: [{legs:[...], q, o, stake}]
    P: kf(켈리 비율), edge(최소 기대수익), L(최대 묶음 수), cap(하루 최대 비율), top(조합 후보 수), unit(금액 단위)"""
    if P.get("mode") == "fixed_k":
        # 하루 1건: 기대값 상위 top 개 후보로 만든 k폴더 조합 중 AI 기대값이 가장 높은 것, 고정 금액(잔액이 모자라면 쉼)
        if bank <= P.get("stop", 0):
            return []
        stake = int(bank * P["frac"] / 1000) * 1000 if P.get("frac") else P["stake"]
        if stake < 1000 or bank < stake:
            return []
        L = sorted(legs, key=lambda l: l["q"] * l["o"], reverse=True)[:P["top"]]
        best = None
        for c in itertools.combinations(L, P["k"]):
            if len({l["gid"] for l in c}) < P["k"]:
                continue
            q = math.prod(l["q"] for l in c); o = math.prod(l["o"] for l in c)
            if best is None or q * o > best[1] * best[2]:
                best = (list(c), q, o)
        if not best or (P.get("edge") is not None and best[1] * best[2] - 1 <= P["edge"]):
            return []
        return [{"legs": best[0], "q": best[1], "o": best[2], "stake": stake}]
    if bank < P["unit"]:
        return []
    good = [l for l in legs if l["q"] * l["o"] - 1 >= P["edge"]]
    good.sort(key=lambda l: l["q"] * l["o"], reverse=True)
    good = good[:P["top"]]
    cands = []
    for k in range(1, P["L"] + 1):
        for c in itertools.combinations(good, k):
            if len({l["gid"] for l in c}) < k:
                continue
            q = math.prod(l["q"] for l in c); o = math.prod(l["o"] for l in c)
            ev = q * o - 1
            if ev < P["edge"] * (1 if k == 1 else P.get("pe", 1.5)):
                continue
            f = ev / (o - 1) * P["kf"]
            if f > 0:
                cands.append({"legs": list(c), "q": q, "o": o, "f": f})
    tot = sum(c["f"] for c in cands)
    sc = min(1.0, P["cap"] / tot) if tot > 0 else 0
    out = []
    for c in cands:
        st = int(bank * c["f"] * sc / P["unit"]) * P["unit"]
        if st >= P["unit"]:
            out.append({"legs": c["legs"], "q": c["q"], "o": c["o"], "stake": st})
    return out

MONTHLY = 600000


def roll_month(bank, P):
    """새 달: 잔액이 이월 기준(P['carry_min'], 기본 0)보다 크면 이월, 아니면 버림. 그리고 60만 원 추가. (새 잔액, 이월액, 버린 돈)"""
    carry = bank if bank > P.get("carry_min", 0) else 0
    return carry + MONTHLY, carry, bank - carry

def simulate(days, P, q_of, log=None):
    """days: [(date, [legs])] 날짜순. q_of(leg)->q. 매달 첫 경기일에 60만 원을 더한다(첫 달은 60만 원으로 시작)."""
    bank, injected, month = 0, 0, None
    months = {}
    for d, legs in days:
        m = d[:7]
        if m != month:
            month = m; bank, carry, drop = roll_month(bank, P); injected += MONTHLY
            months[m] = {"start": bank, "inject": MONTHLY, "carry": carry, "drop": drop, "staked": 0, "ret": 0, "bets": 0, "wins": 0}
        L = [dict(l, q=q_of(l)) for l in legs]
        bets = plan_day(L, bank, P)
        for b in bets:
            win = all(l["hit"] for l in b["legs"])
            r = round(b["stake"] * b["o"]) if win else 0
            bank += r - b["stake"]
            M = months[m]; M["staked"] += b["stake"]; M["ret"] += r; M["bets"] += 1; M["wins"] += win
            if log is not None:
                log.append({"date": d, "legs": [x["label"] for x in b["legs"]], "o": round(b["o"], 2), "q": round(b["q"], 3), "stake": b["stake"], "win": win, "ret": r})
        months[m]["end"] = bank
    return {"bank": bank, "injected": injected, "profit": bank - injected, "months": months}


# ---------------------------------------------------------------- 클라우드(run.py)에서 매 실행마다 부르는 부분
import datetime as _dt
SB = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates=%s"
ODD = "https://sports.core.api.espn.com/v2/sports/hockey/leagues/nhl/events/%s/competitions/%s/odds"
ESPN_MAP = {"NJ": "NJD", "TB": "TBL", "LA": "LAK", "SJ": "SJS"}
DECIDE_MIN = 60          # 그 날 첫 경기 60분 전에 하루 베팅을 정한다
PREVIEW_H = 12           # 미리보기 시작(첫 경기 몇 시간 전)
PREVIEW_EVERY = 30       # 미리보기 갱신 간격(분)


def _dec(x):
    try:
        return float(x["decimal"]) if x and x.get("decimal") else None
    except (TypeError, ValueError):
        return None


def espn_odds(date, get_json):
    """date(YYYY-MM-DD, 미국 날짜) 경기의 DraftKings 현재 배당. {(홈, 원정): {...}}"""
    sb, _ = get_json(SB % date.replace("-", ""))
    out = {}
    for e in sb.get("events", []):
        c = e["competitions"][0]
        H = [t for t in c["competitors"] if t["homeAway"] == "home"][0]["team"]["abbreviation"]
        A = [t for t in c["competitors"] if t["homeAway"] == "away"][0]["team"]["abbreviation"]
        try:
            j, _ = get_json(ODD % (e["id"], e["id"]))
        except Exception:  # noqa
            continue
        items = j.get("items") or []
        if not items:
            continue
        o = items[0]; ho = o.get("homeTeamOdds") or {}; ao = o.get("awayTeamOdds") or {}
        hc, ac = ho.get("current") or {}, ao.get("current") or {}
        ps = ((hc.get("pointSpread") or {}).get("american") or "")
        out[(ESPN_MAP.get(H, H), ESPN_MAP.get(A, A))] = {"oh": _dec(hc.get("moneyLine")), "oa": _dec(ac.get("moneyLine")),
                                                          "hps": ps, "hsc": _dec(hc.get("spread")), "asc": _dec(ac.get("spread")),
                                                          "book": (o.get("provider") or {}).get("name")}
    return out


def live_legs(g, od):
    """predictions.json 경기 1개 + ESPN 배당 -> 후보 다리(승패 홈/원정, 약팀 +1.5)."""
    m = g.get("m") or {}
    if not m.get("two") or not od or not od.get("oh") or not od.get("oa"):
        return []
    p2 = m["two"]["p_home"]; draw = m["three"][1] if m.get("three") else 0.23
    out = []
    for side, p, o, oo in (("home", p2, od["oh"], od["oa"]), ("away", 1 - p2, od["oa"], od["oh"])):
        out.append({"gid": str(g["id"]), "mk": "two", "key": side, "label": (g["home"] if side == "home" else g["away"]) + " 승",
                    "p": p, "pm": (1 / o) / (1 / o + 1 / oo), "o": o, "home": 1 if side == "home" else 0, "dog": 0, "draw": draw})
    d = m.get("dog")
    if d and od.get("hsc") and od.get("asc") and od.get("hps"):
        w = "home" if d["team"] == g["home"] else "away"
        if (w == "home") == od["hps"].startswith("+"):
            o = od["hsc"] if w == "home" else od["asc"]; oo = od["asc"] if w == "home" else od["hsc"]
            out.append({"gid": str(g["id"]), "mk": "dog", "key": "dog", "label": d["team"] + " +1.5", "p": d["p"],
                        "pm": (1 / o) / (1 / o + 1 / oo), "o": o, "home": 1 if w == "home" else 0, "dog": 1, "draw": draw})
    return out


def _settle(led, outc):
    ch = False
    for day, D in led["days"].items():
        for b in D.get("bets", []):
            if b["status"] != "open":
                continue
            rs = [outc.get(l["gid"], {}).get(l["mk"] + ":" + l["key"]) for l in b["legs"]]
            if any(r is False for r in rs):
                b["status"], b["ret"] = "lose", 0
            elif all(r is True for r in rs):
                b["status"], b["ret"] = "win", int(round(b["stake"] * b["o"]))
            else:
                continue
            M = led["months"][b["month"]]
            M["ret"] += b["ret"]; M["wins"] += b["status"] == "win"
            led["bank"] += b["ret"]
            ch = True
    if ch:
        last = max(led["months"])
        led["months"][last]["end"] = led["bank"]
    return ch


def step(pred, hist, now, model, led, get_json, log):
    """정산 + (첫 경기 60분 전이 되면) 그 날짜의 베팅 결정. 바뀌었으면 True."""
    if led is None:
        led = {}
    led.setdefault("v", 1); led.setdefault("bank", 0); led.setdefault("months", {}); led.setdefault("days", {})
    led.setdefault("since", now.astimezone(_dt.timezone(_dt.timedelta(hours=9))).isoformat(timespec="seconds"))
    outc = {str(g["id"]): g.get("outcome") or {} for g in (hist or {}).get("log", {}).get("games", [])}
    ch = _settle(led, outc)
    by = {}
    for g in pred.get("games", []):
        if g.get("date") and g.get("start_kst"):
            by.setdefault(g["date"], []).append(g)
    for date, gs in sorted(by.items()):
        if date in led["days"]:
            continue
        starts = sorted(_dt.datetime.fromisoformat(g["start_kst"]) for g in gs)
        if now < starts[0] - _dt.timedelta(minutes=DECIDE_MIN):
            # 미리보기: 첫 경기 12시간 전부터 30분마다, 지금 배당으로 계산한 예상 묶음(결정은 60분 전)
            pv = led.get("preview") or {}
            if now >= starts[0] - _dt.timedelta(hours=PREVIEW_H) and not (pv.get("date") == date and pv.get("at") and
                    now - _dt.datetime.fromisoformat(pv["at"]) < _dt.timedelta(minutes=PREVIEW_EVERY)):
                try:
                    odds = espn_odds(date, get_json)
                except Exception as e:  # noqa
                    log.append("AI 베팅 미리보기: ESPN 배당 실패: %s" % e); continue
                legs = []
                for g in gs:
                    for l in live_legs(g, odds.get((g["home"], g["away"]))):
                        l["q"] = mlp_prob(model["model"], feats(l)); legs.append(l)
                bank = led["bank"] if date[:7] in led["months"] else roll_month(led["bank"], model["policy"])[0]
                bets = plan_day(legs, bank, model["policy"])
                led["preview"] = {"date": date, "at": now.isoformat(timespec="seconds"), "decide_at": (starts[0] - _dt.timedelta(minutes=DECIDE_MIN)).isoformat(timespec="minutes"),
                                  "bank": bank, "n_legs": len(legs),
                                  "bets": [{"legs": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in l.items() if k in ("gid", "mk", "key", "label", "o", "q", "p", "pm")} for l in b["legs"]],
                                            "o": round(b["o"], 3), "q": round(b["q"], 4), "stake": b["stake"]} for b in bets]}
                ch = True
            continue
        todo = [g for g in gs if _dt.datetime.fromisoformat(g["start_kst"]) > now and g.get("m")]
        if not todo:
            led["days"][date] = {"at": now.isoformat(timespec="seconds"), "bets": [], "note": "결정 시각을 놓쳐 건너뜀"}
            ch = True; continue
        try:
            odds = espn_odds(date, get_json)
        except Exception as e:  # noqa
            log.append("AI 베팅: ESPN 배당 실패(다음 실행에 다시): %s" % e); continue
        legs = []
        for g in todo:
            for l in live_legs(g, odds.get((g["home"], g["away"]))):
                l["q"] = mlp_prob(model["model"], feats(l)); legs.append(l)
        mon = date[:7]
        if mon not in led["months"]:
            led["bank"], carry, drop = roll_month(led["bank"], model["policy"])
            led["months"][mon] = {"start": led["bank"], "inject": MONTHLY, "carry": carry, "drop": drop, "staked": 0, "ret": 0, "bets": 0, "wins": 0, "end": led["bank"]}
        M = led["months"][mon]
        bets = plan_day(legs, led["bank"], model["policy"])
        rec = []
        for b in bets:
            led["bank"] -= b["stake"]; M["staked"] += b["stake"]; M["bets"] += 1
            rec.append({"legs": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in l.items() if k in ("gid", "mk", "key", "label", "o", "q", "p", "pm")} for l in b["legs"]],
                        "o": round(b["o"], 3), "q": round(b["q"], 4), "stake": b["stake"], "status": "open", "ret": None, "month": mon})
        M["end"] = led["bank"]
        led["days"][date] = {"at": now.isoformat(timespec="seconds"), "bets": rec, "n_legs": len(legs),
                             "note": "" if rec else ("배당을 못 받음" if not legs else ("잔액 %s원 이하라 이번 달 종료" % format(model["policy"].get("stop", 0), ",")
                                                                                         if led["bank"] <= model["policy"].get("stop", 0) else "조건에 맞는 묶음이 없어 쉼"))}
        if (led.get("preview") or {}).get("date") == date:
            led.pop("preview", None)
        log.append("AI 베팅 %s: 후보 %d개, 베팅 %d건 (잔액 %s원)" % (date, len(legs), len(rec), led["bank"]))
        ch = True
    return ch, led
