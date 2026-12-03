"""
ЛР №6. Нейронна мережа Хопфілда.

Завдання:
  3.1. Навчити дискретну мережу Хопфілда розпізнаванню трьох різних букв імені
       («Олександр»), обґрунтувати число нейронів, спосіб кодування та алгоритм
       навчання.
  3.2. Дослідити можливості мережі щодо розпізнавання спотворених зображень.

Запуск:  .venv/bin/python experiments.py
Результати: таблиці в консолі, графіки в figures/, числа в results.json.
"""
import itertools
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hopfield import HopfieldNetwork
from letters import COLS, NAME, NAME_LETTERS, ROWS, letter_vector

SEED = 2026
RNG = np.random.default_rng(SEED)
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

N = ROWS * COLS  # число нейронів = число пікселів

# Категоріальна палітра (фіксований порядок слотів)
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW, C_MAGENTA = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "figure.dpi": 120,
    "savefig.bbox": "tight",
})

results = {}


def hamming(a, b):
    return int(np.sum(a != b))


def add_noise(x, k, rng):
    """Інвертує рівно k випадково вибраних пікселів."""
    y = x.copy()
    idx = rng.choice(len(x), size=k, replace=False)
    y[idx] *= -1
    return y


def show(ax, vec, title=None, rows=ROWS, cols=COLS, color=TEXT):
    """Малює біполярний вектор як чорно-біле зображення."""
    ax.imshow(vec.reshape(rows, cols), cmap="gray_r", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="#cccccc", linewidth=0.4)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#999999")
    if title:
        ax.set_title(title, fontsize=9, color=color)


def section(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


# =============================================================================
# 0. Перевірка реалізації на прикладі 1 з методичних вказівок (літери Н і Т, 3×3)
# =============================================================================
section("0. Перевірка реалізації на прикладі 1 методички (Н і Т, 9 нейронів)")

S1 = np.array([1, -1, 1, 1, 1, 1, 1, -1, 1])      # літера Н
S2 = np.array([1, 1, 1, -1, 1, -1, -1, 1, -1])    # літера Т
S3I = np.ones(9, dtype=int)                       # інверсне зображення S3
S4 = np.array([1, -1, -1, -1, 1, -1, -1, -1, -1])  # сильно спотворена Н

ex = HopfieldNetwork(9)
W_ex = ex.train_hebb([S1, S2])
print("Матриця ваг (табл. 4.1):")
print(W_ex.astype(int))
theta_ex = ex.thresholds_formula_4_12()
print("Поріг за (4.12): θ = ½ Σ w_ij = %g" % theta_ex)

ex.set_thresholds(-4)
for name, x in [("S1 (Н)", S1), ("S2 (Т)", S2), ("S3I", S3I), ("S4", S4)]:
    final, hist, status = ex.run_sync(x)
    print("\n%s: вхід %s" % (name, x.tolist()))
    for t in range(1, len(hist)):
        print("  t=%d  вхідні сигнали Σw·U = %s  ->  вихід %s"
              % (t, (W_ex @ hist[t - 1]).astype(int).tolist(), hist[t].tolist()))
    kind, k = ex.classify(final)
    print("  результат:", kind, ["Н", "Т"][k] if k >= 0 else "")
results["example1"] = {
    "W": W_ex.astype(int).tolist(),
    "theta_4_12": theta_ex,
}

# =============================================================================
# 1. Вибір трьох літер імені
# =============================================================================
section("1. Літери імені «%s» та вибір трьох з них" % NAME)

V = {l: letter_vector(l) for l in NAME_LETTERS}
D = np.array([[hamming(V[a], V[b]) for b in NAME_LETTERS] for a in NAME_LETTERS])
print("Матриця відстаней Хеммінга між літерами (з %d пікселів):" % N)
print("    " + " ".join("%3s" % l for l in NAME_LETTERS))
for i, a in enumerate(NAME_LETTERS):
    print("%3s " % a + " ".join("%3d" % d for d in D[i]))

# Критерій вибору: максимізувати мінімальну попарну відстань Хеммінга
trios = []
for tr in itertools.combinations(NAME_LETTERS, 3):
    dmin = min(hamming(V[a], V[b]) for a, b in itertools.combinations(tr, 2))
    trios.append((dmin, tr))
trios.sort(key=lambda t: -t[0])
best_d, LETTERS = trios[0]
print("\nТоп-5 трійок за мінімальною попарною відстанню:")
for d, tr in trios[:5]:
    print("  %s  d_min = %d" % ("".join(tr), d))
worst_d, worst = min(trios, key=lambda t: t[0])
print("Найгірша трійка: %s  d_min = %d" % ("".join(worst), worst_d))
print("Обрано: %s" % ", ".join(LETTERS))

# Для контрасту — трійка зі схожими літерами
BAD = ("Е", "Р", "С")

overlap = (np.array([[V[a] @ V[b] for b in NAME_LETTERS] for a in NAME_LETTERS]) / N)
results["letters"] = {
    "name_letters": NAME_LETTERS,
    "black_pixels": {l: int((V[l] == 1).sum()) for l in NAME_LETTERS},
    "hamming": D.tolist(),
    "chosen": list(LETTERS),
    "chosen_dmin": int(best_d),
    "top5": [["".join(tr), int(d)] for d, tr in trios[:5]],
    "bad_trio": list(BAD),
    "bad_dmin": int(min(hamming(V[a], V[b]) for a, b in itertools.combinations(BAD, 2))),
}

fig, axes = plt.subplots(1, len(NAME_LETTERS), figsize=(13, 1.9))
for ax, l in zip(axes, NAME_LETTERS):
    chosen = l in LETTERS
    show(ax, V[l], ("%s  (обрано)" % l) if chosen else l, color=C_BLUE if chosen else TEXT)
    if chosen:
        for sp in ax.spines.values():
            sp.set_color(C_BLUE)
            sp.set_linewidth(2.5)
fig.suptitle("Літери імені «%s», сітка %d×%d (n = %d нейронів)" % (NAME, ROWS, COLS, N),
             y=1.08, fontsize=11)
fig.savefig(os.path.join(FIG_DIR, "fig1_letters.png"))
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 4.4))
im = ax.imshow(D, cmap="Blues")
ax.set_xticks(range(len(NAME_LETTERS)))
ax.set_xticklabels(NAME_LETTERS)
ax.set_yticks(range(len(NAME_LETTERS)))
ax.set_yticklabels(NAME_LETTERS)
ax.grid(False)
for i in range(len(NAME_LETTERS)):
    for j in range(len(NAME_LETTERS)):
        ax.text(j, i, str(D[i, j]), ha="center", va="center", fontsize=8,
                color="white" if D[i, j] > 28 else TEXT)
ax.set_title("Відстань Хеммінга між зображеннями літер", fontsize=10)
fig.colorbar(im, ax=ax, shrink=0.8)
fig.savefig(os.path.join(FIG_DIR, "fig2_hamming.png"))
plt.close(fig)

# =============================================================================
# 2. Навчання мережі (правило Хебба)
# =============================================================================
section("2. Навчання мережі Хопфілда на літерах %s" % ", ".join(LETTERS))

P = np.array([V[l] for l in LETTERS])
net = HopfieldNetwork(N)
W = net.train_hebb(P)
print("n = %d нейронів, p = %d еталони, p/n = %.3f (межа ≈ 0.15)" % (N, len(P), len(P) / N))
print("W: розмір %s, симетрична: %s, діагональ нульова: %s"
      % (W.shape, np.allclose(W, W.T), np.all(np.diag(W) == 0)))
vals, cnts = np.unique(W[~np.eye(N, dtype=bool)], return_counts=True)
print("Можливі значення ваг:", dict(zip(vals.astype(int).tolist(), cnts.tolist())))
theta_4_12 = net.thresholds_formula_4_12()
print("Поріг за (4.12): θ = ½ Σ w_ij = %g" % theta_4_12)

net.set_thresholds(0)
stab = {}
for l, p in zip(LETTERS, P):
    h = net.net_input(p)
    margin = np.min(h * p)  # мінімальний «запас стійкості» серед нейронів
    s_sync = net.classify(net.run_sync(p)[0])
    s_async = net.classify(net.run_async(p, RNG)[0])
    inv = net.classify(net.run_sync(-p)[0])
    stab[l] = {"min_margin": float(margin), "energy": float(net.energy(p)),
               "sync": s_sync[0], "async": s_async[0], "inverse_input": inv[0]}
    print("  %s: min_i(h_i·s_i) = %4d, E = %7.1f, синхр.: %s, асинхр.: %s, вхід −S -> %s"
          % (l, margin, net.energy(p), s_sync[0], s_async[0], inv[0]))
results["training"] = {"theta_4_12": theta_4_12, "stability": stab,
                       "weight_values": dict(zip(vals.astype(int).tolist(), cnts.tolist()))}

fig, ax = plt.subplots(figsize=(5.6, 4.8))
lim = np.abs(W).max()
im = ax.imshow(W, cmap="RdBu_r", vmin=-lim, vmax=lim)
ax.grid(False)
ax.set_title("Матриця ваг W (%d×%d), правило Хебба" % (N, N), fontsize=10)
ax.set_xlabel("номер нейрона j")
ax.set_ylabel("номер нейрона i")
cb = fig.colorbar(im, ax=ax, shrink=0.8, ticks=sorted(set(vals.astype(int)) | {0}))
fig.savefig(os.path.join(FIG_DIR, "fig3_weights.png"))
plt.close(fig)

# =============================================================================
# 3. Розпізнавання зашумлених зображень (основний експеримент)
# =============================================================================
section("3. Залежність якості розпізнавання від рівня шуму")

NOISE = list(range(0, 55, 5))  # відсоток інвертованих пікселів
TRIALS = 200


def noise_experiment(network, patterns, mode, trials=TRIALS, levels=NOISE, rng=RNG,
                     targets=None):
    """Повертає словник: рівень шуму -> частки результатів.

    targets — номери еталонів мережі, що відповідають patterns
    (за замовчуванням 0, 1, 2, …)."""
    targets = list(range(len(patterns))) if targets is None else targets
    out = {}
    for lvl in levels:
        k = round(lvl / 100 * network.n)
        cnt = {"correct": 0, "wrong": 0, "inverse": 0, "spurious": 0, "cycle": 0,
               "mixture": 0}  # mixture — частина spurious: стан ±sign(ΣS^k)
        mix = np.where(network.patterns.sum(axis=0) >= 0, 1, -1)
        iters = []
        for idx, p in zip(targets, patterns):
            for _ in range(trials):
                x = add_noise(p, k, rng)
                if mode == "sync":
                    s, hist, status = network.run_sync(x)
                    iters.append(len(hist) - 1)
                    if status != "stable":
                        cnt["cycle"] += 1
                        continue
                else:
                    s, sweeps, _ = network.run_async(x, rng)
                    iters.append(sweeps)
                kind, j = network.classify(s)
                if kind == "correct":
                    cnt["correct" if j == idx else "wrong"] += 1
                else:
                    cnt[kind] += 1
                    if kind == "spurious" and (np.array_equal(s, mix) or np.array_equal(s, -mix)):
                        cnt["mixture"] += 1
        total = trials * len(patterns)
        out[lvl] = {key: v / total for key, v in cnt.items()}
        out[lvl]["mean_iters"] = float(np.mean(iters))
    return out


res_sync = noise_experiment(net, P, "sync")
res_async = noise_experiment(net, P, "async")


def print_noise_table(title, r):
    print("\n" + title)
    print("шум,%  правильно  інша літера  інверсія  хибний атр. (з них змішаний)  цикл  сер.ітерацій")
    for lvl in NOISE:
        d = r[lvl]
        print("%4d   %8.1f%%  %9.1f%%  %7.1f%%  %9.1f%% (%5.1f%%)  %4.1f%%  %8.2f"
              % (lvl, 100 * d["correct"], 100 * d["wrong"], 100 * d["inverse"],
                 100 * d["spurious"], 100 * d["mixture"], 100 * d["cycle"], d["mean_iters"]))


print_noise_table("Синхронний режим (θ = 0), %d спроб на кожну літеру:" % TRIALS, res_sync)
print_noise_table("Асинхронний режим (θ = 0), %d спроб на кожну літеру:" % TRIALS, res_async)
results["noise_sync"] = res_sync
results["noise_async"] = res_async

# Окремо по кожній літері (асинхронний режим)
per_letter = {}
for idx, l in enumerate(LETTERS):
    r = noise_experiment(net, P[idx:idx + 1], "async", targets=[idx])
    per_letter[l] = {lvl: r[lvl]["correct"] for lvl in NOISE}
print("\nЧастка правильного розпізнавання по літерах (асинхронний режим):")
print("шум,% " + "".join("%8s" % l for l in LETTERS))
for lvl in NOISE:
    print("%4d  " % lvl + "".join("%7.1f%%" % (100 * per_letter[l][lvl]) for l in LETTERS))
results["noise_per_letter"] = per_letter

# --- Графік: якість розпізнавання від шуму
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(NOISE, [100 * res_sync[l]["correct"] for l in NOISE], "-o", color=C_BLUE,
        lw=2, ms=6, label="синхронний режим")
ax.plot(NOISE, [100 * res_async[l]["correct"] for l in NOISE], "-s", color=C_ORANGE,
        lw=2, ms=6, label="асинхронний режим")
ax.set_xlabel("рівень шуму, % інвертованих пікселів")
ax.set_ylabel("правильно розпізнано, %")
ax.set_ylim(-3, 103)
ax.set_xticks(NOISE)
ax.set_title("Розпізнавання зашумлених літер %s (n = %d, p = 3)" % (", ".join(LETTERS), N),
             fontsize=10)
ax.legend(loc="lower left")
fig.savefig(os.path.join(FIG_DIR, "fig4_noise_curve.png"))
plt.close(fig)

# --- Графік: структура результатів (асинхронний режим)
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
cats = [("correct", "правильна літера", C_BLUE), ("wrong", "інша літера", C_ORANGE),
        ("inverse", "інверсія еталона", C_AQUA), ("spurious", "хибний атрактор", C_YELLOW),
        ("cycle", "двочленний цикл", C_MAGENTA)]
for ax, (r, title) in zip(axes, [(res_sync, "синхронний режим"), (res_async, "асинхронний режим")]):
    bottom = np.zeros(len(NOISE))
    for key, lab, col in cats:
        vals_ = np.array([100 * r[l][key] for l in NOISE])
        if key == "cycle" and vals_.sum() == 0:
            continue
        ax.bar(NOISE, vals_, width=3.6, bottom=bottom, color=col, label=lab,
               edgecolor="white", linewidth=1)
        bottom += vals_
    ax.set_title("Результат відновлення: " + title, fontsize=10)
    ax.set_xlabel("рівень шуму, %")
    ax.set_xticks(NOISE)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("частка спроб, %")
handles, labels = [], []
for ax in axes:
    for h, lab in zip(*ax.get_legend_handles_labels()):
        if lab not in labels:
            handles.append(h)
            labels.append(lab)
fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.05))
fig.savefig(os.path.join(FIG_DIR, "fig5_outcomes.png"))
plt.close(fig)

# =============================================================================
# 4. Наочні приклади відновлення
# =============================================================================
section("4. Приклади відновлення зашумлених зображень")

EX_LEVELS = [10, 20, 30, 40]
rng_ex = np.random.default_rng(7)
fig, axes = plt.subplots(len(LETTERS), 1 + 2 * len(EX_LEVELS), figsize=(14, 4.6))
for r_, (l, p) in enumerate(zip(LETTERS, P)):
    show(axes[r_, 0], p, "еталон «%s»" % l)
    for c, lvl in enumerate(EX_LEVELS):
        x = add_noise(p, round(lvl / 100 * N), rng_ex)
        s, sweeps, _ = net.run_async(x, rng_ex)
        kind, j = net.classify(s)
        ok = kind == "correct" and j == r_
        lab = {"correct": "«%s»" % (LETTERS[j] if j >= 0 else ""),
               "inverse": "інверсія", "spurious": "хибний"}[kind]
        show(axes[r_, 1 + 2 * c], x, "вхід, шум %d%%" % lvl)
        show(axes[r_, 2 + 2 * c], s, "вихід: %s" % lab, color=C_BLUE if ok else C_ORANGE)
        print("  %s, шум %d%%: %s (проходів %d)" % (l, lvl, kind, sweeps))
fig.suptitle("Асинхронне відновлення: пари «вхід → вихід»", y=1.02, fontsize=11)
fig.savefig(os.path.join(FIG_DIR, "fig6_examples.png"))
plt.close(fig)

# --- Покрокова еволюція в синхронному режимі (шукаємо приклад з ≥3 кроками)
rng_ev = np.random.default_rng(11)
evo = None
for attempt in range(2000):
    idx = attempt % len(P)
    x = add_noise(P[idx], round(0.35 * N), rng_ev)
    s, hist, status = net.run_sync(x)
    kind, j = net.classify(s)
    if status == "stable" and kind == "correct" and j == idx and len(hist) - 1 >= 3:
        evo = (LETTERS[idx], hist)
        break
if evo:
    l, hist = evo
    fig, axes = plt.subplots(1, len(hist), figsize=(2 * len(hist), 2.3))
    for t, (ax, st) in enumerate(zip(axes, hist)):
        e = net.energy(st)
        show(ax, st, "t = %d\nE = %.0f, d = %d" % (t, e, hamming(st, V[l])))
    fig.suptitle("Синхронна еволюція стану мережі (еталон «%s», шум 35%%; d — відстань до еталона)"
                 % l, y=1.1, fontsize=10)
    fig.savefig(os.path.join(FIG_DIR, "fig7_sync_evolution.png"))
    plt.close(fig)
    print("Еволюція (синхр.): літера %s, тактів %d, енергії: %s"
          % (l, len(hist) - 1, [round(net.energy(h)) for h in hist]))
    results["sync_evolution"] = {"letter": l, "steps": len(hist) - 1,
                                 "energy": [float(net.energy(h)) for h in hist],
                                 "dist": [hamming(h, V[l]) for h in hist]}

# =============================================================================
# 5. Енергія мережі в асинхронному режимі
# =============================================================================
section("5. Монотонне зменшення енергії (функція Ляпунова) в асинхронному режимі")

rng_en = np.random.default_rng(3)
fig, ax = plt.subplots(figsize=(8, 4))
energy_runs = []
for (l, p), col in zip(zip(LETTERS, P), [C_BLUE, C_ORANGE, C_AQUA]):
    x = add_noise(p, round(0.3 * N), rng_en)
    s, sweeps, en = net.run_async(x, rng_en, track_energy=True)
    kind, j = net.classify(s)
    monotone = bool(np.all(np.diff(en) <= 1e-9))
    print("  %s (шум 30%%): E %.0f -> %.0f, монотонно незростає: %s, результат: %s %s"
          % (l, en[0], en[-1], monotone, kind, LETTERS[j] if j >= 0 else ""))
    energy_runs.append({"letter": l, "E0": en[0], "Eend": en[-1], "monotone": monotone,
                        "result": kind})
    ax.plot(np.arange(len(en)), en, color=col, lw=2, label="вхід — «%s» з шумом 30%%" % l)
for l, p in zip(LETTERS, P):
    ax.axhline(net.energy(p), color=TEXT2, lw=0.8, ls="--")
ax.text(len(en) * 0.98, max(net.energy(p) for p in P) + 60,
        "рівні енергії еталонів О, Н, Д", ha="right", va="bottom", color=TEXT2, fontsize=9)
ax.set_xlabel("кількість спрацювань окремих нейронів")
ax.set_ylabel("енергія E")
ax.set_title("Енергія мережі під час асинхронного відновлення", fontsize=10)
ax.legend(loc="upper right")
fig.savefig(os.path.join(FIG_DIR, "fig8_energy.png"))
plt.close(fig)
results["energy"] = energy_runs

# =============================================================================
# 6. Інші види спотворень: затулення, зсув, інверсія
# =============================================================================
section("6. Інші види спотворень")


def occlude_bottom(x, rows):
    y = x.reshape(ROWS, COLS).copy()
    y[ROWS - rows:, :] = -1  # нижні рядки стерто (білий фон)
    return y.ravel()


def occlude_right(x, cols):
    y = x.reshape(ROWS, COLS).copy()
    y[:, COLS - cols:] = -1
    return y.ravel()


def shift(x, dr, dc):
    y = x.reshape(ROWS, COLS)
    out = -np.ones_like(y)
    r0, r1 = max(0, dr), min(ROWS, ROWS + dr)
    c0, c1 = max(0, dc), min(COLS, COLS + dc)
    out[r0:r1, c0:c1] = y[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
    return out.ravel()


distortions = [
    ("стерто нижні 3 рядки", lambda x: occlude_bottom(x, 3)),
    ("стерто нижні 5 рядків", lambda x: occlude_bottom(x, 5)),
    ("стерто праву половину", lambda x: occlude_right(x, 5)),
    ("зсув на 1 вправо", lambda x: shift(x, 0, 1)),
    ("зсув на 1 вниз", lambda x: shift(x, 1, 0)),
    ("зсув на 1 вправо і вниз", lambda x: shift(x, 1, 1)),
    ("інверсія (негатив)", lambda x: -x),
]
dist_res = []
MIX = np.where(P.sum(axis=0) >= 0, 1, -1)  # змішаний стан sign(S1 + S2 + S3)
net.set_thresholds(0)
mix_final = net.run_async(MIX, RNG)[0]
print("Змішаний стан sign(S1+S2+S3) є стаціонарною точкою: %s; відстані до еталонів: %s"
      % (np.array_equal(mix_final, MIX), [hamming(MIX, p) for p in P]))
results["mixture"] = {"stable": bool(np.array_equal(mix_final, MIX)),
                      "dist_to_etalons": [hamming(MIX, p) for p in P]}

fig, axes = plt.subplots(len(distortions), 2 * len(LETTERS), figsize=(9.5, 2.0 * len(distortions)))
for r_, (dname, fn) in enumerate(distortions):
    for c, (l, p) in enumerate(zip(LETTERS, P)):
        x = fn(p)
        s, _, status = net.run_sync(x)
        kind, j = net.classify(s)
        is_mix = kind == "spurious" and np.array_equal(s, MIX)
        lab = {"correct": "вихід «%s»" % (LETTERS[j] if j >= 0 else ""),
               "inverse": "інверсія «%s»" % (LETTERS[j] if j >= 0 else ""),
               "spurious": "змішаний стан" if is_mix else "хибний"}[kind]
        ok = kind == "correct" and j == c
        dist_res.append({"distortion": dname, "letter": l, "input_dist": hamming(x, p),
                         "result": kind, "recalled": LETTERS[j] if j >= 0 else None,
                         "mixture": bool(is_mix), "ok": ok, "status": status})
        show(axes[r_, 2 * c], x, "вхід")
        show(axes[r_, 2 * c + 1], s, lab, color=C_BLUE if ok else C_ORANGE)
    axes[r_, 0].set_ylabel(dname.replace(" і ", "\nі ").replace("стерто ", "стерто\n")
                           .replace("зсув ", "зсув\n"), fontsize=9, rotation=0,
                           ha="right", va="center", labelpad=8)
fig.suptitle("Відновлення при затуленні, зсуві та інверсії (синхронний режим)", y=1.0, fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig9_distortions.png"))
plt.close(fig)
print("спотворення                 літера  d(вхід,еталон)  результат")
for d in dist_res:
    print("%-28s %s  %6d          %s %s" % (d["distortion"], d["letter"], d["input_dist"],
                                          d["result"], d["recalled"] or
                                          ("(змішаний стан)" if d["mixture"] else "")))
results["distortions"] = dist_res

# =============================================================================
# 7. Вплив порогів нейронів
# =============================================================================
section("7. Вплив порогу θ на розпізнавання (асинхронний режим, шум 20%)")

theta_values = [0, 2, 5, 10, -2, -5, -10, theta_4_12, -theta_4_12]
theta_res = {}
for th in theta_values:
    net.set_thresholds(th)
    stable = sum(net.classify(net.run_async(p, RNG)[0]) == ("correct", i) for i, p in enumerate(P))
    r = noise_experiment(net, P, "async", trials=100, levels=[20])[20]
    theta_res["%g" % th] = {"stable_etalons": int(stable), "correct": r["correct"],
                            "spurious": r["spurious"]}
    print("θ = %8.1f: еталонів стійких %d/3, правильно %5.1f%%, хибних %5.1f%%"
          % (th, stable, 100 * r["correct"], 100 * r["spurious"]))
net.set_thresholds(0)
results["thresholds"] = theta_res

# =============================================================================
# 8. Схожі літери: трійка Е, Р, С
# =============================================================================
section("8. Порівняння зі схожими літерами %s (перехресні асоціації)" % ", ".join(BAD))

P_bad = np.array([V[l] for l in BAD])
net_bad = HopfieldNetwork(N)
net_bad.train_hebb(P_bad)
for i, (l, p) in enumerate(zip(BAD, P_bad)):
    s = net_bad.run_async(p, RNG)[0]
    kind, j = net_bad.classify(s)
    print("  еталон %s -> %s %s (d до результату = %d)"
          % (l, kind, BAD[j] if j >= 0 else "", hamming(s, p)))
res_bad = noise_experiment(net_bad, P_bad, "async")
print_noise_table("Асинхронний режим, літери %s:" % ", ".join(BAD), res_bad)
results["bad_trio_async"] = res_bad

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(NOISE, [100 * res_async[l]["correct"] for l in NOISE], "-o", color=C_BLUE, lw=2,
        ms=6, label="%s  (d_min = %d)" % (", ".join(LETTERS), best_d))
ax.plot(NOISE, [100 * res_bad[l]["correct"] for l in NOISE], "-s", color=C_ORANGE, lw=2,
        ms=6, label="%s  (d_min = %d)" % (", ".join(BAD), results["letters"]["bad_dmin"]))
ax.set_xlabel("рівень шуму, %")
ax.set_ylabel("правильно розпізнано, %")
ax.set_xticks(NOISE)
ax.set_ylim(-3, 103)
ax.set_title("Вплив схожості еталонів на розпізнавання (асинхронний режим)", fontsize=10)
ax.legend(loc="lower left")
fig.savefig(os.path.join(FIG_DIR, "fig10_similar_letters.png"))
plt.close(fig)

# =============================================================================
# 9. Ємність пам'яті: зберігаємо 2…9 літер імені
# =============================================================================
section("9. Ємність мережі: кількість збережених літер імені")

cap = {}
for m in range(2, len(NAME_LETTERS) + 1):
    letters_m = NAME_LETTERS[:m]
    Pm = np.array([V[l] for l in letters_m])
    nm = HopfieldNetwork(N)
    nm.train_hebb(Pm)
    stable = [l for i, (l, p) in enumerate(zip(letters_m, Pm))
              if nm.classify(nm.run_async(p, RNG)[0]) == ("correct", i)]
    r10 = noise_experiment(nm, Pm, "async", trials=60, levels=[10])[10]
    cap[m] = {"letters": "".join(letters_m), "stable": "".join(stable),
              "n_stable": len(stable), "correct_10": r10["correct"]}
    print("p = %d (%s): стійких еталонів %d/%d (%s), правильно при шумі 10%%: %5.1f%%"
          % (m, "".join(letters_m), len(stable), m, "".join(stable) or "—", 100 * r10["correct"]))
results["capacity"] = cap

fig, ax = plt.subplots(figsize=(7, 4))
ms_ = list(cap.keys())
ax.bar(ms_, [100 * cap[m]["n_stable"] / m for m in ms_], width=0.6, color=C_BLUE,
       label="стійкі еталони (без шуму)")
ax.plot(ms_, [100 * cap[m]["correct_10"] for m in ms_], "-o", color=C_ORANGE, lw=2, ms=6,
        label="правильно розпізнано при шумі 10%")
ax.set_xticks(ms_)
ax.set_xticklabels(["p=%d\n%s" % (m, cap[m]["letters"]) for m in ms_], fontsize=8,
                   rotation=35, ha="right")
ax.set_xlabel("кількість збережених еталонів p (перші p різних літер імені)")
ax.set_ylabel("%")
ax.set_ylim(0, 105)
ax.grid(axis="x", visible=False)
ax.set_title("Ємність мережі для літер імені (n = 100; межа 0,15n = 15 для випадкових образів)",
             fontsize=10)
ax.legend(loc="upper right")
fig.savefig(os.path.join(FIG_DIR, "fig11_capacity.png"))
plt.close(fig)


# =============================================================================
def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


with open("results.json", "w", encoding="utf-8") as f:
    json.dump(to_jsonable(results), f, ensure_ascii=False, indent=1)
print("\nГотово. Графіки — у теці %s/, числові результати — у results.json" % FIG_DIR)
