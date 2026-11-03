"""
Benchmark experiments of the paper (Section "Benchmark experiments").

Input : data/benchmark_extract.txt, written by sql/task_a_extract.sql and sql/task_b_extract.sql (pipe-separated
        sqlcmd output). The extract is confidential: it holds client codes and bank-statement text.
Output: results/task_a.txt and results/task_b.txt (metrics only).

Task A  farm income of 2024 (tabular regression). One row per farm with a full-year main farm book in 2023 and in
        2024. Two settings: (1) next year, from the 2023 book (and the 2022 book where there is one); (2) nowcast,
        the same plus the income of the first 3, 6 or 9 months of the 2024 book. Target log(1 + 2024 farm income).
        Five-fold cross-validation; every farm is in exactly one row, so the folds are also grouped by farm.
Task B  item coding of bank-imported payments (text classification). Every live payment imported from a bank
        statement and coded to a standard item, for a 30% hash sample of clients and for every client with a stored
        suggestion of the bookkeeping software; the test uses the original 10% sample and the clients with a stored
        suggestion. Temporal split: train on payments before 1 July 2024, test on the payments from 1 July 2024 to
        4 December 2025. The farm's coding history is built online, from that farm's earlier payments only. The
        software's own suggestion is compared with the model on the same payments, and the re-ranker is retrained
        without each feature group (ablation).

Usage : python3 src/benchmarks.py [a] [b]      (default: both)
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, SGDClassifier
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results import parse  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
SEED = 42


def frame(result_set):
    return pd.DataFrame(result_set["rows"], columns=result_set["columns"])


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


# ---------------------------------------------------------------------------------------------
# Task A: farm income of 2024
# ---------------------------------------------------------------------------------------------
def task_a(df):
    target = "a_target_income_2024"
    num_cols = [c for c in df.columns if c not in ("a_enterprise", target)]
    df[num_cols] = df[num_cols].replace("NULL", np.nan).apply(pd.to_numeric)
    y = np.log1p(pd.to_numeric(df[target]).clip(lower=0).to_numpy())
    inc23 = df["a_income"].clip(lower=0).to_numpy()
    m23 = df[[f"a_m23_{k:02d}" for k in range(1, 13)]].to_numpy()
    m24 = df[[f"n_m24_{k:02d}" for k in range(1, 10)]].to_numpy()
    shares = ("a_enterprise_share", "a_start_month", "a_transactions", "a_named_customers", "a_hhi",
              "a_top_customer_share", "a_top_supplier_share", "a_months_with_income")
    X = df[num_cols].copy()
    money = [c for c in num_cols if c not in shares]
    X[money] = slog(X[money])
    X["a_transactions"] = np.log1p(X["a_transactions"])
    X = pd.concat([X, pd.get_dummies(df["a_enterprise"], prefix="ent", dtype=float)], axis=1)
    known24 = [c for c in X.columns if c.startswith(("n_", ))]
    X_base = X.drop(columns=known24)                       # nothing from 2024

    def nowcast(k):
        """Features and reference after k months of the 2024 book: the known months, their total, the same months
        of 2023 and their ratio; reference = known 2024 months + the remaining months of 2023."""
        Xk = X_base.copy()
        for j in range(k):
            Xk[f"m24_{j + 1:02d}"] = slog(m24[:, j])
        known, same23 = m24[:, :k].sum(1), m23[:, :k].sum(1)
        Xk["known24"], Xk["same23"] = slog(known), slog(same23)
        Xk["ratio"] = np.log1p(np.clip(known, 0, None)) - np.log1p(np.clip(same23, 0, None))
        if k >= 6:
            Xk["exp24"] = slog(df["n_exp24_m6" if k == 6 else "n_exp24_m9"].to_numpy())
        ref = np.log1p(np.clip(known + (m23.sum(1) - same23), 0, None))
        return Xk, ref

    persistence = np.log1p(inc23)
    X3, r3 = nowcast(3)
    X6, r6 = nowcast(6)
    X9, r9 = nowcast(9)
    gbt = lambda: HistGradientBoostingRegressor(loss="absolute_error", max_iter=1500, learning_rate=0.02,  # noqa: E731
                                                max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.0,
                                                random_state=SEED)
    models = [
        ("next year: 2023 book", "persistence (2024 = 2023)", None, persistence),
        ("next year: 2022 and 2023 books", "gradient-boosted trees, change from 2023", X_base, persistence),
        ("nowcast: + first 3 months of 2024", "gradient-boosted trees, change from the reference", X3, r3),
        ("nowcast: + first 6 months of 2024", "known months + rest of 2023 (reference)", None, r6),
        ("nowcast: + first 6 months of 2024", "gradient-boosted trees, change from the reference", X6, r6),
        ("nowcast: + first 9 months of 2024", "known months + rest of 2023 (reference)", None, r9),
        ("nowcast: + first 9 months of 2024", "gradient-boosted trees, change from the reference", X9, r9),
    ]
    scores = {i: [] for i in range(len(models))}
    for train, test in KFold(5, shuffle=True, random_state=SEED).split(df):
        pos = y[test] > np.log1p(1000)
        for i, (_, name, feats, base) in enumerate(models):
            if feats is None:
                p = base[test]
            else:
                p = base[test] + gbt().fit(feats.iloc[train], y[train] - base[train]).predict(feats.iloc[test])
            ape = np.abs(np.expm1(p[pos]) - np.expm1(y[test][pos])) / np.expm1(y[test][pos])
            scores[i].append((mean_absolute_error(y[test], p), r2_score(y[test], p), np.median(ape) * 100,
                              np.mean(ape <= 0.10) * 100))
    out = [f"task A: farms={len(df)}, with_2022_book={int(df['a_income_2022'].notna().sum())}, "
           f"features_next_year={X_base.shape[1]}, folds=5, zero_income_2024={int((y == 0).sum())}"]
    out.append("setting|model|mae_log|mae_log_sd|r2_log|mdape_pct|within_10pct")
    for i, (setting, name, _, _) in enumerate(models):
        v = np.array(scores[i])
        out.append(f"{setting}|{name}|{v[:, 0].mean():.3f}|{v[:, 0].std():.3f}|{v[:, 1].mean():.3f}|"
                   f"{v[:, 2].mean():.1f}|{v[:, 3].mean():.1f}")
        print(out[-1], flush=True)
    return out


# ---------------------------------------------------------------------------------------------
# Task B: item coding of bank-imported payments
# ---------------------------------------------------------------------------------------------
METHOD = {"DD", "D", "VDC", "VDA", "VDP", "POS", "SO", "S", "O", "BP", "TO", "FROM", "REF", "PAYMENT", "PAY", "IE",
          "IRL", "LTD", "THE", "CT", "TRF", "TFR", "TRANSFER", "ONLINE", "BANK", "BOI", "AIB", "365", "NEPOS", "NECLS"}


def normalise(s):
    s = s.upper()
    s = re.sub(r"\d+", " # ", s)
    s = re.sub(r"[^A-Z# ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def desc_key(norm):
    """The payee part of a statement text: its first two words that are not a payment-method word."""
    words = [w for w in norm.split() if len(w) > 1 and w != "#" and w not in METHOD]
    return " ".join(words[:2])


def online_history(df):
    """For every payment, from earlier payments only: the farm's last code for the same text and for the same payee,
    the farm's most frequent code for the payee and its share, and the most frequent code of the payee at any farm
    on earlier days (with its share)."""
    from collections import Counter, defaultdict
    farm_key = defaultdict(Counter)
    mode, share = [], []
    for farm, key, item in zip(df["b_farm"].to_numpy(), df["key"].to_numpy(), df["item"].to_numpy()):
        c = farm_key[(farm, key)] if key else None
        if c:
            code, n = c.most_common(1)[0]
            mode.append(code)
            share.append(n / sum(c.values()))
        else:
            mode.append(None)
            share.append(0.0)
        if key:
            c[item] += 1
    df["mode_key"], df["mode_share"] = mode, share
    order = np.argsort(df["date"].to_numpy(), kind="mergesort")
    keys, items, dates = df["key"].to_numpy()[order], df["item"].to_numpy()[order], df["date"].to_numpy()[order]
    glob = defaultdict(Counter)
    g_mode, g_share = np.empty(len(df), dtype=object), np.zeros(len(df))
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and dates[j] == dates[i]:
            j += 1
        for k in range(i, j):                               # features from earlier days only
            c = glob.get(keys[k]) if keys[k] else None
            if c:
                code, n = c.most_common(1)[0]
                g_mode[order[k]], g_share[order[k]] = code, n / sum(c.values())
        for k in range(i, j):
            if keys[k]:
                glob[keys[k]][items[k]] += 1
        i = j
    df["glob_mode"], df["glob_share"] = g_mode, g_share
    return df


def task_b(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["b_date"])
    df["amount"] = pd.to_numeric(df["b_amount"])
    df["item"] = df["b_item"].astype(str)
    df["record"] = pd.to_numeric(df["b_record"])
    df = df.sort_values(["b_farm", "date", "record"], kind="mergesort").reset_index(drop=True)
    df["norm"] = df["b_desc"].fillna("").map(normalise)
    df["exact"] = df["norm"].str.replace("#", "", regex=False).str.replace(r"\s+", " ", regex=True).str.strip()
    df["key"] = df["norm"].map(desc_key)

    # the farm's own coding history, online: only payments of the same farm that came earlier
    for name, col in (("exact", "exact"), ("key", "key")):
        df[f"prev_{name}"] = df.groupby(["b_farm", col], sort=False)["item"].shift(1)
        df.loc[df[col] == "", f"prev_{name}"] = np.nan
    df["amt_r"] = df["amount"].round(0)
    df["prev_amt"] = df.groupby(["b_farm", "key", "amt_r"], sort=False)["item"].shift(1)   # same payee, same amount
    df.loc[df["key"] == "", "prev_amt"] = np.nan
    df = online_history(df)
    val_start, cut = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-07-01")
    dates = df["date"]
    train = (dates < cut).to_numpy()
    test = ~train
    fit1 = (dates < val_start).to_numpy()                   # tuning: fit before 2024, tune on January-June 2024
    val = ((dates >= val_start) & (dates < cut)).to_numpy()
    sample = df["b_random_farm"].eq("1").to_numpy()
    pred = df["b_pred_code"].ne("").to_numpy()
    y = df["item"].to_numpy()

    def classes_of(mask):                                   # item codes with at least 20 payments in the fitting data
        c = pd.Series(y[mask]).value_counts()
        return c, set(c[c >= 20].index)

    amount_bin = np.floor(np.log10(np.abs(df["amount"].to_numpy()) + 1) * 4).astype(int).astype(str)
    cats = pd.DataFrame({
        "amt": amount_bin,
        "round": np.where(df["amount"] % 100 == 0, "100", np.where(df["amount"] % 10 == 0, "10", "no")),
        "month": df["date"].dt.month.astype(str),
        "day": (df["date"].dt.day // 7).astype(str),
    })

    def text_scores(fit_mask, score_mask, use_cats=True):
        """Linear SVM on statement-text n-grams, amount and date, fitted on fit_mask; scores for score_mask."""
        counts, frequent = classes_of(fit_mask)
        y_cls = np.where(pd.Series(y).isin(frequent), y, "rare")
        word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True,
                               token_pattern=r"[A-Z#]{2,}|#", lowercase=False, dtype=np.float32)
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5, max_features=300_000,
                               sublinear_tf=True, lowercase=False, dtype=np.float32)
        enc = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(cats[fit_mask])
        Xf = hstack([word.fit_transform(df.loc[fit_mask, "norm"]), char.fit_transform(df.loc[fit_mask, "norm"])]
                    + ([enc.transform(cats[fit_mask])] if use_cats else [])).tocsr()
        Xs = hstack([word.transform(df.loc[score_mask, "norm"]), char.transform(df.loc[score_mask, "norm"])]
                    + ([enc.transform(cats[score_mask])] if use_cats else [])).tocsr()
        clf = SGDClassifier(loss="hinge", alpha=2e-6, max_iter=30, tol=1e-4, n_jobs=-1, random_state=SEED)
        clf.fit(Xf, y_cls[fit_mask])
        return clf.decision_function(Xs).astype(np.float32), clf.classes_, counts, frequent

    HIST = ("prev_exact", "prev_key", "prev_amt", "mode_key", "glob_mode")
    K = 15                                                  # candidates: the text model's top 10, the history codes
                                                            # and the farm's three most frequent codes so far
    farm_ids = df["b_farm"].to_numpy()
    n_key = df.groupby(["b_farm", "key"], sort=False).cumcount().to_numpy()
    log_amount = np.log1p(np.abs(df["amount"].to_numpy()))

    def candidate_features(mask, scores, classes, counts):
        """One row per (payment, candidate code) for the payments in mask, with the features of the re-ranker.
        Every feature comes from the text model's scores or from earlier payments only."""
        from collections import Counter, defaultdict
        index = {c: i for i, c in enumerate(classes)}
        rows = np.flatnonzero(mask)
        pos = {r: k for k, r in enumerate(rows)}
        order_scores = np.argsort(-scores, axis=1)[:, :K]
        cols = {c: df[c].to_numpy() for c in HIST}
        freq = np.log1p(np.array([counts.get(c, 0) for c in classes], dtype=np.float32))
        out = defaultdict(list)
        farm_counts, farm_total = defaultdict(Counter), defaultdict(int)
        for r in range(len(df)):                            # all payments in time order per farm
            f = farm_ids[r]
            if r in pos:
                k = pos[r]
                sc = scores[k]
                top_val = sc[order_scores[k, 0]]
                cands = list(order_scores[k])
                for col in HIST:
                    v = cols[col][r]
                    if isinstance(v, str) and v in index and index[v] not in cands:
                        cands.append(index[v])
                for code, _ in farm_counts[f].most_common(3):
                    if code in index and index[code] not in cands:
                        cands.append(index[code])
                rank = {c: i for i, c in enumerate(order_scores[k])}
                tot = farm_total[f]
                for c in cands:
                    code = classes[c]
                    out["row"].append(k)
                    out["cand"].append(c)
                    out["score"].append(sc[c])
                    out["gap"].append(top_val - sc[c])
                    out["rank"].append(rank.get(c, K))
                    out["is_exact"].append(float(cols["prev_exact"][r] == code))
                    out["is_key"].append(float(cols["prev_key"][r] == code))
                    out["is_amt"].append(float(cols["prev_amt"][r] == code))
                    out["code"].append(float(c))
                    is_mode = cols["mode_key"][r] == code
                    out["is_mode"].append(float(is_mode))
                    out["mode_share"].append(df_mode_share[r] if is_mode else 0.0)
                    is_glob = cols["glob_mode"][r] == code
                    out["is_glob"].append(float(is_glob))
                    out["glob_share"].append(df_glob_share[r] if is_glob else 0.0)
                    n = farm_counts[f].get(code, 0)
                    out["farm_share"].append(n / tot if tot else 0.0)
                    out["farm_count"].append(np.log1p(n))
                    out["has_exact"].append(float(isinstance(cols["prev_exact"][r], str)))
                    out["has_key"].append(float(isinstance(cols["prev_key"][r], str)))
                    out["n_key"].append(np.log1p(n_key[r]))
                    out["amount"].append(log_amount[r])
                    out["freq"].append(freq[c])
            farm_counts[f][y[r]] += 1
            farm_total[f] += 1
        X = pd.DataFrame({c: v for c, v in out.items() if c not in ("row", "cand")}, dtype=np.float32)
        return X, np.array(out["row"]), np.array(out["cand"])

    df_mode_share, df_glob_share = df["mode_share"].to_numpy(), df["glob_share"].to_numpy()

    def rerank(model, X, row, cand, n, classes, k=5):
        """Top-k codes per payment by the re-ranker's probability."""
        p = model.predict_proba(X)[:, 1]
        o = np.lexsort((-p, row))                           # by payment, then by decreasing probability
        row, cand = row[o], cand[o]
        first = np.r_[0, np.flatnonzero(np.diff(row)) + 1]
        res = np.full((n, k), "", dtype=object)
        for j in range(k):
            idx = first + j
            ok = idx < np.r_[first[1:], len(row)]
            res[row[idx[ok]], j] = classes[cand[idx[ok]]]
        return res

    def top(scores, classes, k=5):
        return classes[np.argsort(-scores, axis=1)[:, :k]]

    # 1. train the re-ranker on January-June 2024, with a text model fitted on the payments before 2024
    s_val, cls_val, cnt_val, _ = text_scores(fit1, val)
    Xv, rv, cv = candidate_features(val, s_val, cls_val, cnt_val)
    yv = (cls_val[cv] == y[val][rv]).astype(int)
    cat = [list(Xv.columns).index("code")] if len(cls_val) <= 250 else None
    if cat is None:
        Xv = Xv.drop(columns=["code"])
    ranker = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=50,
                                            categorical_features=cat, early_stopping=True, validation_fraction=0.1,
                                            random_state=SEED).fit(Xv, yv)
    recall_val = pd.Series(yv).groupby(rv).max().mean() * 100
    print(f"re-ranker trained on {len(Xv)} candidates of {int(val.sum())} payments; candidate recall {recall_val:.1f}%",
          flush=True)

    # 2. refit the text model on everything before July 2024 and score the test period
    test = test & (sample | pred)
    s_test, classes, counts, frequent = text_scores(train, test)
    te = df.loc[test]
    p_text = top(s_test, classes)
    Xt, rt, ct = candidate_features(test, s_test, classes, counts)
    if cat is None:
        Xt = Xt.drop(columns=["code"])
    else:   # the code index must mean the same code as in the re-ranker's training data
        idx_val = {c: i for i, c in enumerate(cls_val)}
        Xt["code"] = [float(idx_val[classes[c]]) if classes[c] in idx_val else np.nan for c in ct]
    p_full = rerank(ranker, Xt, rt, ct, int(test.sum()), classes)
    print("full re-ranker done", flush=True)

    # ablation: the same candidates, the re-ranker retrained without one feature group
    TEXT_F = ["score", "gap", "rank"]
    FARM_F = ["is_exact", "is_key", "is_amt", "is_mode", "mode_share", "farm_share", "farm_count", "has_exact",
              "has_key", "n_key"]
    CROSS_F = ["is_glob", "glob_share"]

    def subset_ranker(drop):
        cols = [c for c in Xv.columns if c not in drop]
        cat_s = [cols.index("code")] if (cat is not None and "code" in cols) else None
        m = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=50,
                                           categorical_features=cat_s, early_stopping=True, validation_fraction=0.1,
                                           random_state=SEED).fit(Xv[cols], yv)
        print("ablation ranker done:", drop[:2], flush=True)
        return rerank(m, Xt[cols], rt, ct, int(test.sum()), classes)

    p_hist = subset_ranker(TEXT_F)
    p_text_farm = subset_ranker(CROSS_F)
    p_text_cross = subset_ranker(FARM_F)
    s_txt, cls_txt, _, _ = text_scores(train, test, use_cats=False)
    p_text_only = top(s_txt, cls_txt)
    print("text-only model done", flush=True)

    # rule: the farm's last code for the same text, else for the same payee, else the most common code of the payee
    # among all training payments, else the most common code overall
    majority = counts.index[0]
    key_map = pd.Series(y[train]).groupby(df.loc[train, "key"].to_numpy()).agg(lambda s: s.value_counts().index[0])
    rule = te["prev_exact"].fillna(te["prev_key"]).fillna(te["key"].map(key_map)).fillna(majority).to_numpy()

    yt = y[test]
    s_mask, p_mask = sample[test], pred[test]
    seen = te["prev_key"].notna().to_numpy()

    def acc(p, mask, k=1):
        p = p if p.ndim == 2 else p[:, None]
        return np.mean((p[mask, :k] == yt[mask, None]).any(axis=1)) * 100

    n_s, n_p = int(s_mask.sum()), int(p_mask.sum())
    lines = [f"task B: payments={len(df)}, train={int(train.sum())}, test_sample={n_s}, test_with_prediction={n_p}, "
             f"classes={len(frequent)}, farms_sample={df.loc[sample, 'b_farm'].nunique()}, "
             f"farms_with_prediction={df.loc[pred, 'b_farm'].nunique()}, "
             f"test_sample_seen_payee={int((s_mask & seen).sum())}, test_sample_new_payee={int((s_mask & ~seen).sum())}, "
             f"candidates_per_payment={len(Xt) / max(1, int(test.sum())):.1f}, "
             f"candidate_recall_validation={recall_val:.1f}"]
    lines.append("model|evaluation|payments|top1|top5")

    def add(model, evaluation, p, mask, k5=True):
        lines.append(f"{model}|{evaluation}|{int(mask.sum())}|{acc(p, mask):.1f}|{acc(p, mask, 5) if k5 else float('nan'):.1f}")
        print(lines[-1], flush=True)

    sample_eval = "sample clients, July 2024 to December 2025"
    add("most frequent item code", sample_eval, np.full(len(yt), majority), s_mask, k5=False)
    add("the farm's previous code for the same payee", sample_eval, rule, s_mask, k5=False)
    add("linear model: statement text, amount, date", sample_eval, p_text, s_mask)
    add("text model with the coding history (re-ranker)", sample_eval, p_full, s_mask)
    add("text model with the coding history (re-ranker)", "of which payees the farm has paid before", p_full, s_mask & seen)
    add("text model with the coding history (re-ranker)", "of which new payees", p_full, s_mask & ~seen)
    # the bookkeeping software's own prediction on the payments where it stored one
    plist = te["b_pred_list"].fillna("").to_numpy()
    in_list = np.array([any(lst[i:i + 3].strip() == t for i in range(0, 15, 3)) for lst, t in zip(plist, yt)])
    pc = te["b_pred_code"].to_numpy()
    lines.append(f"software's own suggestion|payments with a stored prediction|{n_p}|"
                 f"{np.mean(pc[p_mask] == yt[p_mask]) * 100:.1f}|{np.mean(in_list[p_mask]) * 100:.1f}")
    print(lines[-1], flush=True)
    add("text model with the coding history (re-ranker)", "payments with a stored prediction", p_full, p_mask)
    lines.append("ablation|evaluation|payments|top1|top5")
    variants = [("1 text model: statement text only", p_text_only),
                ("2 text model: statement text, amount and date", p_text),
                ("3 re-ranker without text scores (farm and cross-farm history)", p_hist),
                ("4 re-ranker: text model + this farm's history", p_text_farm),
                ("5 re-ranker: text model + cross-farm payee history", p_text_cross),
                ("6 full re-ranker", p_full)]
    for name, p in variants:
        for ev, m in (("sample clients", s_mask), ("payees the farm has paid before", s_mask & seen),
                      ("new payees", s_mask & ~seen)):
            lines.append(f"{name}|{ev}|{int(m.sum())}|{acc(p, m):.1f}|{acc(p, m, 5):.1f}")
            print(lines[-1], flush=True)
    return lines


if __name__ == "__main__":
    tasks = sys.argv[1:] or ["a", "b"]
    sets = parse(HERE / "data" / "benchmark_extract.txt")
    (HERE / "results").mkdir(exist_ok=True)
    if "a" in tasks:
        a = frame(next(s for s in sets if "a_target_income_2024" in s["columns"]))
        lines = task_a(a)
        (HERE / "results" / "task_a.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if "b" in tasks:
        b = frame(next(s for s in sets if "b_item" in s["columns"]))
        lines = task_b(b)
        (HERE / "results" / "task_b.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
