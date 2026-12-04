import csv
import glob
import itertools
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from scipy import stats

WINDOW = (151, 200)
WAVE1 = (2000929, 2001028)
TUNING = (1997801, 1997810)
DEFAULTS = dict(eval_players=[], shared=False, tokens="absolute", player_tokens=False,
                decision_features=False, order_free=False, hand_features=False, chip_actions=False,
                no_eval=[], init_from=None, no_seat=False, policy_ensemble=1,
                policy_lr_decay=False, warm_start=False, adv_lr_decay=False, card_buckets=False,
                mlp_arch="default", relations=[], max_distance=3, action_queries=False,
                action_queries_policy=False, adv_holdout=0.0, traversal_budget=None,
                sgd_budget=None, results_dir="results", mixing="attention", wager_relative=False, d_model=32, layers=2,
                traversals=300, train_steps=1000, batch_size=512, eval_every=5)
IGNORED_IN_DIFF = {"seed", "results_dir", "num_params", "policy_params", "traversals_per_pair",
                   "train_steps_per_training", "traversals_per_iteration",
                   "sgd_steps_per_iteration", "dry_run", "eval_every", "no_eval",
                   "export_advantages", "export_cap", "export_seed", "export_eval_players",
                   "export_eval_traversals"}


SAVED = defaultdict(set)


def parse_logs():
    index = defaultdict(list)
    for path in sorted(glob.glob("logs/*.out")):
        header, last = None, None
        with open(path, errors="replace") as f:
            for line in f:
                if line.startswith("Saved ") and line.rstrip().endswith(".csv"):
                    SAVED[line.split(None, 1)[1].strip()].add(path)
                if header is None and re.match(r"^(kuhn_poker|leduc_poker|leduc_long\w*), ", line):
                    header = line.strip()
                elif line.startswith("iter"):
                    last = line.strip()
        if header is None or last is None:
            continue
        game = header.split(",")[0]
        model = re.search(r"\b(mlp|transformer|gru|cnn|hybrid|flatmlp|tokenmlp)\b", header)
        params = re.search(r"\(([\d,]+) parameters", header)
        it = int(re.match(r"iter\s+(\d+)", last).group(1))
        pairs = re.findall(r"(\d+)p ([\d.]+)", last.split("NashConv", 1)[1])
        if not pairs:
            value = float(re.search(r"NashConv ([\d.]+)", last).group(1))
            counts = re.search(r"train on \[([\d, ]+)\]|, (\d+) players", header)
            n = int((counts.group(1) or counts.group(2)).split(",")[0])
            pairs = [(str(n), str(value))]
        for n, v in pairs:
            index[(game, int(n), it)].append(
                (float(v), path, model.group(1) if model else None,
                 int(params.group(1).replace(",", "")) if params else None))
    return index


def job_id(log_path):
    m = re.search(r"(\d+)\.out$", log_path or "")
    return int(m.group(1)) if m else None


def batch_of(log_path, results_dir):
    if "tune" in results_dir:
        return "lr tuning"
    ids = [job_id(p) for p in (log_path or "").split(";") if job_id(p) is not None]
    if not ids:
        return "earlier (no log matched)"

    def one(j):
        if TUNING[0] <= j <= TUNING[1]:
            return "lr tuning (Nov 2026)"
        if WAVE1[0] <= j <= WAVE1[1]:
            return "wave 1 (Nov 2026)"
        if j > WAVE1[1]:
            return "phase 3 (new)"
        return "earlier"
    batches = {one(j) for j in ids}
    return batches.pop() if len(batches) == 1 else "ambiguous: " + " / ".join(sorted(batches))


def norm_settings(s):
    s = dict(s)
    if isinstance(s.get("players"), int):
        s["players"] = [s["players"]]
    for k, v in DEFAULTS.items():
        s.setdefault(k, v)
    s["relations"] = sorted(s["relations"] or [])
    return s


def labels(s, name):
    model = s.get("model") or re.match(r".+?_\d+p_(\w+?)_", name + "_").group(1)
    if model == "mlp":
        arch = "MLP (OpenSpiel layout)" if s["mlp_arch"] == "openspiel" else "MLP"
        encoding = "infostate tensor"
    else:
        arch = {"transformer": "Transformer", "gru": "GRU", "cnn": "CNN", "hybrid": "Hybrid",
                "flatmlp": "Flat MLP", "tokenmlp": "Token MLP"}[model]
        encoding = f"{s['tokens']} tokens"
    variant = []
    if s["mixing"] != "attention":
        variant.append(f"{s['mixing']} mixing (no attention)")
    if s["relations"]:
        variant.append("relation biases: " + "+".join(s["relations"]))
    if s["action_queries"]:
        variant.append("action queries (V)")
    if s["action_queries_policy"]:
        variant.append("action queries (Pi)")
    if s["d_model"] != 32:
        variant.append(f"d_model {s['d_model']}")
    if s["layers"] != 2:
        variant.append(f"{s['layers']} layers")
    extras = [k for k, flag in (("player tokens", "player_tokens"),
                                ("decision features", "decision_features"),
                                ("order-free", "order_free"), ("hand features", "hand_features"),
                                ("chip actions", "chip_actions"), ("card buckets", "card_buckets"),
                                ("wager-relative", "wager_relative"),
                                ("no seat", "no_seat")) if s[flag]]
    training = []
    if s["policy_ensemble"] != 1:
        training.append(f"policy ensemble x{s['policy_ensemble']}")
    if s["policy_lr_decay"]:
        training.append("policy lr decay")
    if s["warm_start"]:
        training.append("warm start")
    if s["adv_lr_decay"]:
        training.append("advantage lr decay")
    if s["init_from"]:
        training.append("fine-tuned from a pretrained run")
    if s["traversal_budget"] or s["sgd_budget"]:
        training.append(f"matched budget (tb {s['traversal_budget']}, sb {s['sgd_budget']})")
    if s["train_steps"] != 1000:
        training.append(f"{s['train_steps']} SGD steps")
    return model, arch, "; ".join(variant), encoding, "; ".join(extras), "; ".join(training)


def budgets(s):
    from run import budget
    if "traversals_per_pair" in s:
        return (s["traversals_per_pair"], s["train_steps_per_training"],
                s["traversals_per_iteration"], s["sgd_steps_per_iteration"])
    tr, st = budget(s["players"], s["traversals"], s["train_steps"],
                    s["traversal_budget"], s["sgd_budget"])
    return tr, st, tr * sum(s["players"]), st * max(s["players"])


_param_cache = {}


def recompute_params(s):
    key = json.dumps({k: s.get(k) for k in ("game", "model", "tokens", "player_tokens",
                                             "decision_features", "order_free", "hand_features",
                                             "chip_actions", "no_seat", "card_buckets",
                                             "relations", "max_distance", "action_queries",
                                             "mlp_arch", "mixing", "wager_relative",
                                             "d_model", "layers",
                                             "players")}, sort_keys=True)
    if key not in _param_cache:
        try:
            import tensorflow
            import games
            from deep_cfr import DeepCFR
            gs = [games.load(s["game"], n) for n in s["players"]]
            solver = DeepCFR(gs, s["model"], d_model=s["d_model"], num_layers=s["layers"],
                             shared=True, relative_tokens=s["tokens"] == "relative",
                             player_tokens=s["player_tokens"],
                             decision_features=s["decision_features"],
                             order_free=s["order_free"], hand_features=s["hand_features"],
                             chip_actions=s["chip_actions"], no_seat=s["no_seat"],
                             card_buckets=s["card_buckets"], relations=s["relations"],
                             max_distance=s["max_distance"], action_queries=s["action_queries"],
                             mlp_arch=s["mlp_arch"], mixing=s["mixing"],
                             wager_relative=s["wager_relative"])
            _param_cache[key] = solver.new_net().count_params()
        except Exception as e:
            _param_cache[key] = f"error: {type(e).__name__}"
    return _param_cache[key]


def read_curve(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    it = np.array([int(r["iteration"]) for r in rows])
    nc = np.array([float(r["nash_conv"]) for r in rows])
    return it, nc


def is_diagnostic(path):
    return any(part.startswith("diag_") for part in path.split(os.sep))


def old_style_path(path):
    return path.replace("results/runs/", "results/")


def inventory():
    logs = parse_logs()
    rows = []
    for path in sorted(glob.glob("results/**/*.csv", recursive=True), key=old_style_path):
        if "/analysis/" in path or "/ablation_betting/" in path or is_diagnostic(path):
            continue
        stem = os.path.basename(path)[:-4]
        m = re.match(r"(.+)_seed(\d+)$", stem)
        if not m:
            continue
        group, seed = m.group(1), int(m.group(2))
        game, n_eval = re.match(r"(.+?)_(\d+)p_", group).groups()
        n_eval = int(n_eval)
        it, nc = read_curve(path)
        if not len(it):
            continue
        problems = []
        json_path = path[:-4] + ".json"
        if os.path.exists(json_path):
            with open(json_path) as f:
                s = norm_settings(json.load(f))
            source = "json"
        else:
            tm = re.search(r"_train([\d-]+)p", group)
            s = norm_settings(dict(game=game, players=[int(x) for x in tm.group(1).split("-")]
                                   if tm else [n_eval],
                                   tokens="relative" if "tokensrelative" in group else "absolute"))
            problems.append("no .json: settings inferred from the file name")
            source = "file name"
        if s.get("game", game) != game:
            problems.append(f"json game {s['game']} != name {game}")
        if s.get("seed", seed) != seed:
            problems.append(f"json seed {s['seed']} != name seed {seed}")
        if n_eval not in s["players"] and n_eval not in s["eval_players"]:
            problems.append(f"{n_eval}p is neither trained nor in eval_players per the json")
        name_model = re.match(r".+?_\d+p_([a-z]+)", group).group(1)
        if s.get("model", name_model) != name_model:
            problems.append(f"json model {s['model']} != name {name_model}")
        lr_name = re.search(r"_lr([\d.e-]+)", group)
        if lr_name and s.get("lr") is not None and not math.isclose(float(lr_name.group(1)), s["lr"]):
            problems.append(f"json lr {s['lr']} != name lr {lr_name.group(1)}")
        s.setdefault("model", name_model)
        model, arch, variant, encoding, extras, training = labels(s, group)

        cands = [c for c in logs.get((game, n_eval, int(it[-1])), []) if abs(c[0] - nc[-1]) < 6e-5]
        if len(cands) > 1:
            saved_here = [c for c in cands if c[1] in SAVED.get(old_style_path(path), ())]
            same_model = [c for c in cands if c[2] == model]
            cands = saved_here or same_model or cands
        log_path = ";".join(sorted({c[1] for c in cands})) if cands else ""
        if len(cands) > 1:
            problems.append("several logs match the final value")
        log_params = cands[0][3] if len(cands) == 1 else None

        if s.get("num_params") is not None:
            params, params_source = s["num_params"], "json"
        elif log_params is not None:
            params, params_source = log_params, "log header"
        else:
            params, params_source = recompute_params(s), "recomputed from settings"
        if s.get("num_params") is not None and log_params is not None and log_params != s["num_params"]:
            problems.append(f"log params {log_params} != json {s['num_params']}")

        tr_pair, steps, tr_it, sgd_it = budgets(s)
        inside = (it >= WINDOW[0]) & (it <= WINDOW[1])
        trained = s["players"]
        if n_eval in trained:
            kind = "seen" if len(trained) > 1 or s["shared"] else "direct"
        else:
            kind = "zero-shot"
        if it[-1] < WINDOW[1]:
            problems.append(f"stops at iteration {it[-1]}")
        rows.append(dict(
            run_id=stem, experiment_name=group, seed=seed, game=game, architecture=arch,
            architecture_variant=variant, model_type=model, encoding=encoding,
            encoding_extras=extras, training_changes=training,
            training_player_counts="+".join(map(str, trained)), evaluation_player_count=n_eval,
            eval_kind=kind, lr=s.get("lr"), parameter_count=params, parameter_source=params_source,
            training_iterations=s.get("iterations"), last_iteration=int(it[-1]),
            checkpoints_in_window=int(inside.sum()), eval_every=s["eval_every"],
            traversals_per_game_seat=tr_pair, sgd_steps_per_training=steps,
            traversals_per_iteration=tr_it, sgd_steps_per_iteration=sgd_it,
            mean_nashconv_iterations_151_200=float(nc[inside].mean()) if inside.any() else "",
            within_run_sd_151_200=float(nc[inside].std(ddof=1)) if inside.sum() > 1 else "",
            final_nashconv=float(nc[-1]), metadata_source=source,
            configuration_path=json_path if source == "json" else "", log_path=log_path,
            job_batch=batch_of(log_path, s["results_dir"]),
            metadata_problems="; ".join(problems)))
    return rows


def t_ci(x):
    if len(x) < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x)))


def consolidate(inv):
    by = defaultdict(list)
    for r in inv:
        by[r["experiment_name"]].append(r)
    out = []
    for g, runs in sorted(by.items()):
        runs.sort(key=lambda r: r["seed"])
        vals = np.array([r["mean_nashconv_iterations_151_200"] for r in runs
                         if r["mean_nashconv_iterations_151_200"] != ""], dtype=float)
        finals = np.array([r["final_nashconv"] for r in runs])
        r0 = runs[0]
        complete = len(vals) == len(runs) and all(r["last_iteration"] >= WINDOW[1] for r in runs)
        if r0["job_batch"].startswith("lr tuning") or (r0["training_iterations"] or 0) < 151:
            coverage = "tuning run (not in the 151-200 window)"
        elif len(vals) >= 5 and complete:
            coverage = "complete (5 seeds)"
        else:
            coverage = f"incomplete seed coverage ({len(vals)} seeds)"
        batches = sorted({r["job_batch"] for r in runs})
        params = sorted({r["parameter_count"] for r in runs}, key=str)
        out.append(dict(
            experiment_name=g, game=r0["game"], architecture=r0["architecture"],
            architecture_variant=r0["architecture_variant"], encoding=r0["encoding"],
            encoding_extras=r0["encoding_extras"], training_changes=r0["training_changes"],
            train_to_test=f"{r0['training_player_counts']} -> {r0['evaluation_player_count']}",
            training_player_counts=r0["training_player_counts"],
            evaluation_player_count=r0["evaluation_player_count"], eval_kind=r0["eval_kind"],
            lr=r0["lr"], n_seeds=len(vals), seeds=" ".join(str(r["seed"]) for r in runs),
            mean=float(vals.mean()) if len(vals) else "",
            sd=float(vals.std(ddof=1)) if len(vals) > 1 else "",
            ci95_halfwidth=t_ci(vals) if len(vals) > 1 else "",
            min_seed=float(vals.min()) if len(vals) else "",
            max_seed=float(vals.max()) if len(vals) else "",
            final_mean=float(finals.mean()), final_sd=float(finals.std(ddof=1)) if len(finals) > 1 else "",
            within_run_sd=float(np.mean([r["within_run_sd_151_200"] for r in runs
                                         if r["within_run_sd_151_200"] != ""] or [np.nan])),
            parameter_count=";".join(map(str, params)),
            parameter_source=runs[0]["parameter_source"],
            traversals_per_iteration=r0["traversals_per_iteration"],
            sgd_steps_per_iteration=r0["sgd_steps_per_iteration"],
            coverage=coverage, job_batch=";".join(batches),
            metadata_problems="; ".join(sorted({p for r in runs for p in
                                                r["metadata_problems"].split("; ") if p}))))
    return out


def settings_of(group):
    paths = sorted((p for p in glob.glob(f"results/**/{group}_seed*.json", recursive=True)
                    if not is_diagnostic(p)), key=old_style_path)
    if not paths:
        return None
    with open(paths[0]) as f:
        return norm_settings(json.load(f))


def config_diff(a, b):
    sa, sb = settings_of(a), settings_of(b)
    if sa is None or sb is None:
        return "unknown (a .json is missing)"
    diffs = []
    for k in sorted(set(sa) | set(sb)):
        if k in IGNORED_IN_DIFF:
            continue
        va, vb = sa.get(k), sb.get(k)
        if va != vb:
            diffs.append(f"{k}: {va} -> {vb}")
    return "; ".join(diffs) or "none"


def exact_permutation_p(x, y):
    pooled = np.concatenate([x, y])
    obs = abs(y.mean() - x.mean())
    diffs = []
    for idx in itertools.combinations(range(len(pooled)), len(y)):
        mask = np.zeros(len(pooled), bool)
        mask[list(idx)] = True
        diffs.append(abs(pooled[mask].mean() - pooled[~mask].mean()))
    diffs = np.array(diffs)
    min_p = np.mean(diffs >= diffs.max() - 1e-12)
    return np.mean(diffs >= obs - 1e-12), len(diffs), min_p


def compare(groups, family, label, ref, alt, note=""):
    row = dict(family=family, comparison=label, reference=ref, alternative=alt, note=note)
    a, b = groups.get(ref), groups.get(alt)
    if a is None or b is None:
        row.update(status="pending: " + ("reference" if a is None else "alternative") +
                   " group has no results yet")
        return row
    x, y = a["values"], b["values"]
    row.update(status="ok", n_ref=len(x), n_alt=len(y), mean_ref=x.mean(), mean_alt=y.mean(),
               diff_alt_minus_ref=y.mean() - x.mean(),
               ratio_alt_over_ref=y.mean() / x.mean(), config_differences=config_diff(ref, alt))
    if len(x) >= 2 and len(y) >= 2:
        vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
        se = math.sqrt(vx + vy)
        df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1)) if se > 0 else np.nan
        t = (y.mean() - x.mean()) / se if se > 0 else np.nan
        p = 2 * stats.t.sf(abs(t), df) if se > 0 else np.nan
        half = stats.t.ppf(0.975, df) * se if se > 0 else np.nan
        sp = math.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1))
                       / (len(x) + len(y) - 2))
        j = 1 - 3 / (4 * (len(x) + len(y)) - 9)
        perm_p, n_perm, min_p = exact_permutation_p(x, y)
        better = np.mean([[yy < xx for xx in x] for yy in y])
        row.update(welch_t=t, welch_df=df, p_welch=p, diff_ci95_low=y.mean() - x.mean() - half,
                   diff_ci95_high=y.mean() - x.mean() + half,
                   hedges_g=(y.mean() - x.mean()) / sp * j if sp > 0 else np.nan,
                   p_exact_permutation=perm_p, permutations=n_perm,
                   min_possible_permutation_p=min_p,
                   prob_alt_seed_below_ref_seed=better,
                   seeds_separate=("all alternative seeds lower" if y.max() < x.min() else
                                   "all alternative seeds higher" if y.min() > x.max() else
                                   "overlapping"))
    return row


def holm(rows):
    fams = defaultdict(list)
    for r in rows:
        if r.get("status") == "ok" and r.get("p_welch") is not None and not np.isnan(r["p_welch"]):
            fams[r["family"]].append(r)
    for fam in fams.values():
        fam.sort(key=lambda r: r["p_welch"])
        m, running = len(fam), 0.0
        for i, r in enumerate(fam):
            running = max(running, min(1.0, (m - i) * r["p_welch"]))
            r["p_holm_within_family"] = running
            r["family_size"] = m


K4 = "kuhn_poker_4p_"
K3 = "kuhn_poker_3p_"
K2 = "kuhn_poker_2p_"
REL = "transformer_tokensrelative_train_steps1000_lr0.003"
ABS = "transformer_train_steps1000_lr0.003"


def families():
    f = []
    E = "A. encoding (absolute -> relative tokens, transformer)"
    for n, tr in ((4, "2-3"), (3, "2-4")):
        f.append((E, f"Kuhn {tr.replace('-', '+')} -> {n} zero-shot",
                  f"kuhn_poker_{n}p_{ABS}_train{tr}p", f"kuhn_poker_{n}p_{REL}_train{tr}p", ""))
    for n in (2, 3):
        f.append((E, f"Kuhn 2+3 -> {n} (seen)", f"kuhn_poker_{n}p_{ABS}_train2-3p",
                  f"kuhn_poker_{n}p_{REL}_train2-3p", "in-distribution"))
    for n in (2, 4):
        f.append((E, f"Kuhn 2+4 -> {n} (seen)", f"kuhn_poker_{n}p_{ABS}_train2-4p",
                  f"kuhn_poker_{n}p_{REL}_train2-4p", "in-distribution"))
    f.append((E, "Kuhn 4 -> 4 (direct, shared net)", f"{K4}{ABS}_shared", f"{K4}{REL}_shared",
              "in-distribution"))
    f.append((E, "Leduc 2 -> 2 (shared net)", f"leduc_poker_2p_{ABS}_shared",
              f"leduc_poker_2p_{REL}_shared", "in-distribution"))
    f.append((E, "Leduc 3 -> 3 (shared net)", f"leduc_poker_3p_{ABS}_shared",
              f"leduc_poker_3p_{REL}_shared", "in-distribution"))

    B = "B1. architecture on identical relative tokens (reference: relative transformer)"
    alts = [("Token MLP", "tokenmlp_tokensrelative_train_steps1000_lr0.001"),
            ("Flat MLP", "flatmlp_tokensrelative_train_steps1000_lr0.003"),
            ("Transformer, uniform mixing", "transformer_tokensrelative_train_steps1000_lr0.003_mix-uniform"),
            ("GRU", "gru_tokensrelative_train_steps1000_lr0.003"),
            ("CNN", "cnn_tokensrelative_train_steps1000_lr0.003"),
            ("Hybrid", "hybrid_tokensrelative_train_steps1000_lr0.003")]
    for n, tr, kind in ((4, "2-3", "zero-shot"), (3, "2-4", "zero-shot"),
                        (2, "2-3", "seen"), (3, "2-3", "seen")):
        for name, a in alts:
            f.append((B, f"{name}: Kuhn {tr.replace('-', '+')} -> {n} ({kind})",
                      f"kuhn_poker_{n}p_{REL}_train{tr}p", f"kuhn_poker_{n}p_{a}_train{tr}p", ""))
    B1b = "B1b. seen counts of the 2+4 runs (added after E1/E2 arrived; not prespecified)"
    for n in (2, 4):
        for name, a in alts[:3]:
            f.append((B1b, f"{name}: Kuhn 2+4 -> {n} (seen)", f"kuhn_poker_{n}p_{REL}_train2-4p",
                      f"kuhn_poker_{n}p_{a}_train2-4p", "post hoc family"))
    for name, a in alts[3:]:
        f.append((B, f"{name}: Kuhn 4 -> 4 (direct, shared net)", f"{K4}{REL}_shared",
                  f"{K4}{a}_shared", "in-distribution"))
    B2 = "B2. native-input MLP vs transformer, trained on the evaluated count"
    for g, n in (("kuhn_poker", 2), ("kuhn_poker", 3), ("leduc_poker", 2), ("leduc_poker", 3)):
        f.append((B2, f"MLP vs absolute transformer: {g} {n}p", f"{g}_{n}p_{ABS}",
                  f"{g}_{n}p_mlp_train_steps1000",
                  "different inputs (infostate tensor vs tokens) and lr"))
    f.append((B2, "MLP vs absolute transformer: kuhn_poker 4p", f"{K4}{ABS}_shared",
              f"{K4}mlp_train_steps1000", "transformer is a shared net; MLP per seat"))

    C = "C. representation ablations, Kuhn 2+3 -> 4 zero-shot (reference: relative transformer)"
    for tag, note in (("playertokens", "adds player tokens"), ("features", "adds decision features"),
                      ("playertokens_features", "adds both"),
                      ("orderfree", "removes 1/N, seat fractions and positions"),
                      ("orderfree_playertokens", "order-free plus player tokens"),
                      ("chips", "chip-valued actions"), ("buckets", "card strength as buckets"),
                      ("warm_advdecay_buckets", "buckets plus training changes")):
        f.append((C, tag, f"{K4}{REL}_train2-3p", f"{K4}{REL}_{tag}_train2-3p", note))
    C2 = "C2. representation ablations under policy ensemble + decay (reference: ens5_decay)"
    for tag in ("playertokens", "features", "orderfree_playertokens"):
        f.append((C2, tag, f"{K4}{REL}_ens5_decay_train2-3p",
                  f"{K4}{REL}_{tag}_ens5_decay_train2-3p", ""))

    D = "D. attention modifications, Kuhn 2+3 -> 4 zero-shot (reference: relative transformer)"
    for tag in ("rel-actor", "rel-distance", "rel-actor-distance", "aq", "mix-uniform"):
        f.append((D, tag, f"{K4}{REL}_train2-3p", f"{K4}{REL}_{tag}_train2-3p", ""))
    D3 = "D2. attention modifications, Kuhn 2+4 -> 3 zero-shot"
    f.append((D3, "mix-uniform", f"{K3}{REL}_train2-4p", f"{K3}{REL}_mix-uniform_train2-4p", ""))
    REL_UNI = "transformer_tokensrelative_train_steps1000_lr0.0003_mix-uniform"
    f.append((D, "mix-uniform, lr 3e-4 (tuned)", f"{K4}{REL}_train2-3p", f"{K4}{REL_UNI}_train2-3p",
              "uniform mixing at its own tuned lr; reference at 3e-3"))
    f.append((D3, "mix-uniform, lr 3e-4 (tuned)", f"{K3}{REL}_train2-4p", f"{K3}{REL_UNI}_train2-4p",
              "uniform mixing at its own tuned lr; reference at 3e-3"))

    G = "E. zero-shot vs trained on the target count (relative tokens)"
    f.append((G, "transformer: 4p direct (shared) vs 2+3 -> 4", f"{K4}{REL}_shared",
              f"{K4}{REL}_train2-3p", "generalization gap"))
    f.append((G, "transformer: 2+4 (4 seen) vs 2+3 -> 4", f"{K4}{REL}_train2-4p",
              f"{K4}{REL}_train2-3p", "generalization gap"))
    f.append((G, "transformer: 2+3 (3 seen) vs 2+4 -> 3", f"{K3}{REL}_train2-3p",
              f"{K3}{REL}_train2-4p", "generalization gap"))
    for name, a in (("GRU", "gru"), ("CNN", "cnn"), ("Hybrid", "hybrid")):
        f.append((G, f"{name}: 4p direct (shared) vs 2+3 -> 4",
                  f"{K4}{a}_tokensrelative_train_steps1000_lr0.003_shared",
                  f"{K4}{a}_tokensrelative_train_steps1000_lr0.003_train2-3p", "generalization gap"))

    for fam, base, n in (("W1. wager-relative, Leduc 2+4 -> 3 zero-shot (planned 2026-11-23)",
                          "leduc_poker_{n}p_{m}_tokensrelative_train_steps1000_lr{lr}{tag}_train2-4p", 3),
                         ("W2. wager-relative, Kuhn 2+3 -> 4 zero-shot (planned 2026-11-23)",
                          "kuhn_poker_{n}p_{m}_tokensrelative_train_steps1000_lr{lr}{tag}_train2-3p", 4)):
        for m, lr in (("transformer", "0.003"), ("tokenmlp", "0.001")):
            f.append((fam, f"{m}: wager-relative vs ordinary relative",
                      base.format(n=n, m=m, lr=lr, tag=""), base.format(n=n, m=m, lr=lr, tag="_wager"),
                      "adds only --wager-relative"))
    KB = "K. card buckets x architecture, Kuhn 2+3 -> 4 zero-shot (planned 2026-11-23)"
    for m, lr in (("transformer", "0.003"), ("tokenmlp", "0.001")):
        b = f"{K4}{m}_tokensrelative_train_steps1000_lr{lr}"
        f.append((KB, f"{m}: card buckets vs ordinary relative", f"{b}_train2-3p",
                  f"{b}_buckets_train2-3p", "adds only --card-buckets"))

    I = "F. training distribution at matched budget (Kuhn -> 4)"
    tb = f"{K4}{REL}_tb1500_sb3000"
    f.append((I, "2+5 (matched) vs 2+3", f"{K4}{REL}_train2-3p", f"{tb}_train2-5p", ""))
    f.append((I, "2+3+5 (matched) vs 2+5 (matched)", f"{tb}_train2-5p", f"{tb}_train2-3-5p", ""))
    f.append((I, "2+3+5 unmatched (2x budget) vs 2+3+5 matched", f"{tb}_train2-3-5p",
              f"{K4}{REL}_train2-3-5p", "budget only"))
    return f


def random_policy_reference():
    path = os.path.join(HERE, "tables", "random_policy_nashconv.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    import tensorflow
    import pyspiel
    from open_spiel.python import policy as policy_lib
    from open_spiel.python.algorithms import exploitability
    out = {}
    for g, n in (("kuhn_poker", 2), ("kuhn_poker", 3), ("kuhn_poker", 4), ("kuhn_poker", 5),
                 ("leduc_poker", 2), ("leduc_poker", 3)):
        game = pyspiel.load_game(f"{g}(players={n})")
        out[f"{g}_{n}p"] = exploitability.nash_conv(game, policy_lib.UniformRandomPolicy(game))
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return out


TWO_BY_TWO = [
    ("wager-relative, Leduc 2+4 -> 3", "primary", "leduc_poker_3p_{m}_tokensrelative_train_steps1000_lr{lr}{tag}_train2-4p", "_wager"),
    ("wager-relative, Leduc 2+4 -> 2 (seen)", "secondary", "leduc_poker_2p_{m}_tokensrelative_train_steps1000_lr{lr}{tag}_train2-4p", "_wager"),
    ("wager-relative, Kuhn 2+3 -> 4", "primary", "kuhn_poker_4p_{m}_tokensrelative_train_steps1000_lr{lr}{tag}_train2-3p", "_wager"),
    ("wager-relative, Kuhn 2+3 -> 3 (seen)", "secondary", "kuhn_poker_3p_{m}_tokensrelative_train_steps1000_lr{lr}{tag}_train2-3p", "_wager"),
    ("wager-relative, Kuhn 2+3 -> 2 (seen)", "secondary", "kuhn_poker_2p_{m}_tokensrelative_train_steps1000_lr{lr}{tag}_train2-3p", "_wager"),
    ("card buckets, Kuhn 2+3 -> 4", "primary", "kuhn_poker_4p_{m}_tokensrelative_train_steps1000_lr{lr}{tag}_train2-3p", "_buckets"),
]
ARCHS = (("transformer", "0.003"), ("tokenmlp", "0.001"))


def welch_combo(cells, signs):
    est = sum(sg * c.mean() for c, sg in zip(cells, signs))
    v = [c.var(ddof=1) / len(c) for c in cells]
    se = math.sqrt(sum(v))
    df = sum(v) ** 2 / sum(vi ** 2 / (len(c) - 1) for vi, c in zip(v, cells)) if se > 0 else np.nan
    half = stats.t.ppf(0.975, df) * se if se > 0 else np.nan
    return est, est - half, est + half, df


def verdict(lo, hi):
    if np.isnan(lo):
        return ""
    if hi < 0:
        return "CI below 0"
    if lo > 0:
        return "CI above 0"
    return "inconclusive: CI includes 0 (not evidence of equivalence)"


def two_by_two(runs):
    out = []
    for name, role, pattern, tag in TWO_BY_TWO:
        cells, rows = {}, []
        for m, lr in ARCHS:
            for kind, t in (("ordinary", ""), ("new", tag)):
                g = pattern.format(m=m, lr=lr, tag=t)
                data = sorted(runs.get(g, []))
                cells[(m, kind)] = np.array([d[1] for d in data])
                rows.append(dict(table=name, role=role, line=f"cell: {m}, {kind}", group=g,
                                 n=len(data), mean=float(np.mean([d[1] for d in data])) if data else "",
                                 sd=float(np.std([d[1] for d in data], ddof=1)) if len(data) > 1 else "",
                                 final_checkpoint_mean=float(np.mean([d[2] for d in data])) if data else "",
                                 wall_hours_mean=float(np.mean([d[3] for d in data])) if data else "",
                                 seed_values="; ".join(f"s{d[0]}={d[1]:.4f} ({d[4]} ckpts)"
                                                       for d in data),
                                 status="ok" if data else "pending"))
        for m, _ in ARCHS:
            keys = [(m, "new"), (m, "ordinary")]
            if all(len(cells[k]) >= 2 for k in keys):
                est, lo, hi, df = welch_combo([cells[k] for k in keys], [1, -1])
                rows.append(dict(table=name, role=role, line=f"change: {m} (new - ordinary)",
                                 estimate=est, ci95_low=lo, ci95_high=hi, df=df,
                                 verdict=verdict(lo, hi), status="ok"))
            else:
                rows.append(dict(table=name, role=role, line=f"change: {m} (new - ordinary)",
                                 status="pending"))
        keys = [("transformer", "new"), ("transformer", "ordinary"),
                ("tokenmlp", "new"), ("tokenmlp", "ordinary")]
        line = "interaction: change(transformer) - change(tokenmlp); negative favors the transformer"
        if all(len(cells[k]) >= 2 for k in keys):
            est, lo, hi, df = welch_combo([cells[k] for k in keys], [1, -1, -1, 1])
            n_min = min(len(cells[k]) for k in keys)
            rows.append(dict(table=name, role=role, line=line, estimate=est, ci95_low=lo,
                             ci95_high=hi, df=df, verdict=verdict(lo, hi), status="ok",
                             note="exploratory (fewer than 5 seeds in a cell)" if n_min < 5 else ""))
        else:
            rows.append(dict(table=name, role=role, line=line, status="pending"))
        out.extend(rows)
    return out


def write(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(HERE, "tables", path), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def dedupe_and_flag(inv):
    best = {}
    for r in inv:
        done = r["training_iterations"] and r["last_iteration"] >= r["training_iterations"]
        if not done:
            r["metadata_problems"] = "; ".join(p for p in [r["metadata_problems"],
                                                            "incomplete run (excluded)"] if p)
        key = (r["experiment_name"], r["seed"])
        if key not in best or (done and best[key]["last_iteration"] < r["last_iteration"]):
            best[key] = r
    kept = set(map(id, best.values()))
    for r in inv:
        if id(r) not in kept:
            r["metadata_problems"] = "; ".join(p for p in [r["metadata_problems"],
                                                            "superseded by a retry"] if p)
    return [r for r in inv if id(r) in kept]


def complete(r):
    return bool(r["training_iterations"]) and r["last_iteration"] >= r["training_iterations"] \
        and r["mean_nashconv_iterations_151_200"] != ""


def main():
    inv = inventory()
    write("experiment_inventory.csv", inv)
    inv = dedupe_and_flag(inv)
    groups_rows = consolidate(inv)
    rand = random_policy_reference()
    for g in groups_rows:
        g["random_policy_nashconv"] = rand.get(f"{g['game']}_{g['evaluation_player_count']}p", "")
    write("consolidated_results.csv", groups_rows)

    values, runs = defaultdict(list), defaultdict(list)
    for r in inv:
        if complete(r) or (r["mean_nashconv_iterations_151_200"] != "" and not r["training_iterations"]):
            values[r["experiment_name"]].append(r["mean_nashconv_iterations_151_200"])
        if complete(r):
            with open(r["configuration_path"][:-5] + ".csv") as f:
                wall = float(list(csv.DictReader(f))[-1]["wall_seconds"]) / 3600
            runs[r["experiment_name"]].append((r["seed"], r["mean_nashconv_iterations_151_200"],
                                               r["final_nashconv"], wall,
                                               r["checkpoints_in_window"]))
    groups = {g: dict(values=np.array(v)) for g, v in values.items()}
    write("interaction_2x2.csv", two_by_two(runs),
          ["table", "role", "line", "group", "n", "mean", "sd", "final_checkpoint_mean",
           "wall_hours_mean", "seed_values", "estimate", "ci95_low", "ci95_high", "df", "verdict",
           "status", "note"])
    comps = [compare(groups, *spec) for spec in families()]
    holm(comps)
    fields = ["family", "comparison", "status", "reference", "alternative", "n_ref", "n_alt",
              "mean_ref", "mean_alt", "diff_alt_minus_ref", "diff_ci95_low", "diff_ci95_high",
              "ratio_alt_over_ref", "hedges_g", "welch_t", "welch_df", "p_welch",
              "p_holm_within_family", "family_size", "p_exact_permutation", "permutations",
              "min_possible_permutation_p", "prob_alt_seed_below_ref_seed", "seeds_separate",
              "config_differences", "note"]
    write("statistical_comparisons.csv", comps, fields)
    write("encoding_comparison.csv", [c for c in comps if c["family"].startswith("A.")], fields)
    write("architecture_comparison.csv", [c for c in comps if c["family"].startswith("B")], fields)
    write("ablation_results.csv", [c for c in comps if c["family"][0] in "CD"], fields)

    problems = [r for r in inv if r["metadata_problems"]]
    print(f"{len(inv)} run files, {len(groups_rows)} groups, {len(comps)} comparisons "
          f"({sum(c['status'] != 'ok' for c in comps)} pending); "
          f"{sum(1 for r in inv if r['log_path'])} matched to a log; "
          f"{len(problems)} with metadata problems")


if __name__ == "__main__":
    main()
