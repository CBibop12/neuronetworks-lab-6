"""
Дискретна мережа Хопфілда з біполярними нейронами.

Реалізовано згідно з методичними вказівками до ЛР №6:
  * навчання за правилом Хебба (4.10): w_ij = Σ_k s_i^k s_j^k, w_ii = 0;
  * функція активації Sign двох змінних (4.2): якщо зважена сума дорівнює
    порогу, нейрон зберігає попередній стан;
  * синхронний режим (усі нейрони спрацьовують одночасно, «режим маршування»);
  * асинхронний режим (нейрони спрацьовують строго по одному у випадковому
    або циклічному порядку);
  * енергетична функція Ляпунова (4.7).
"""
import numpy as np


class HopfieldNetwork:
    def __init__(self, n_neurons):
        self.n = n_neurons
        self.W = np.zeros((n_neurons, n_neurons), dtype=float)
        self.theta = np.zeros(n_neurons, dtype=float)  # пороги нейронів

    # ------------------------------------------------------------------ навчання
    def train_hebb(self, patterns):
        """Правило Хебба (4.10) для біполярних еталонів (значення ±1).

        patterns: масив форми (p, n).
        Матриця W симетрична, діагональ нульова (умова (4.6) стійкості мережі).
        """
        P = np.asarray(patterns, dtype=float)
        assert P.shape[1] == self.n
        self.W = P.T @ P
        np.fill_diagonal(self.W, 0.0)
        self.patterns = P.astype(int)
        return self.W

    def set_thresholds(self, theta):
        """Задати пороги: число (однакове для всіх) або вектор."""
        self.theta = np.broadcast_to(np.asarray(theta, dtype=float), (self.n,)).copy()

    def thresholds_formula_4_12(self):
        """Поріг за співвідношенням (4.12): θ = ½ Σ_{i,j} w_ij (однаковий для всіх)."""
        return 0.5 * self.W.sum()

    # -------------------------------------------------------------- динаміка
    @staticmethod
    def _sign2(h, prev):
        """Функція Sign двох змінних (4.2)."""
        out = np.where(h > 0, 1, -1)
        return np.where(h == 0, prev, out)

    def net_input(self, state):
        """Вхідні сигнали нейронів U_вх.i = Σ_j w_ji U_вих.j − θ_i."""
        return self.W @ state - self.theta

    def energy(self, state):
        """Енергія (4.7) після зняття зовнішнього сигналу (U_вх = 0):
        E = −½ Σ_ij w_ij U_i U_j + Σ_j θ_j U_j."""
        s = np.asarray(state, dtype=float)
        return -0.5 * s @ self.W @ s + self.theta @ s

    def run_sync(self, x0, max_iter=100):
        """Синхронний режим. Повертає (кінцевий стан, історія станів, статус).

        статус: 'stable' — досягнуто стаціонарної точки,
                'cycle2' — виник двочленний цикл (можливий лише в синхронному режимі),
                'maxiter' — вичерпано ліміт ітерацій.
        """
        s = np.array(x0, dtype=int)
        history = [s.copy()]
        for _ in range(max_iter):
            new = self._sign2(self.net_input(s), s)
            history.append(new.copy())
            if np.array_equal(new, s):
                return new, history, "stable"
            if len(history) >= 3 and np.array_equal(new, history[-3]):
                return new, history, "cycle2"
            s = new
        return s, history, "maxiter"

    def run_async(self, x0, rng=None, order="random", max_sweeps=100, track_energy=False):
        """Асинхронний режим: нейрони спрацьовують по одному.

        order='random' — випадкова перестановка нейронів на кожному проході,
        order='cyclic' — циклічний порядок 1, 2, …, n.
        Зупинка: повний прохід без жодної зміни стану (стаціонарна точка).
        Повертає (кінцевий стан, кількість проходів, траєкторія енергії
        після кожного окремого спрацьовування; порожня, якщо track_energy=False).
        """
        rng = rng if rng is not None else np.random.default_rng()
        s = np.array(x0, dtype=int)
        energies = [self.energy(s)] if track_energy else []
        for sweep in range(1, max_sweeps + 1):
            idx = rng.permutation(self.n) if order == "random" else np.arange(self.n)
            changed = False
            for i in idx:
                h = self.W[i] @ s - self.theta[i]
                new_si = s[i] if h == 0 else (1 if h > 0 else -1)
                if new_si != s[i]:
                    s[i] = new_si
                    changed = True
                if track_energy:
                    energies.append(self.energy(s))
            if not changed:
                return s, sweep, energies
        return s, max_sweeps, energies

    # ----------------------------------------------------------- класифікація
    def classify(self, state):
        """Інтерпретація кінцевого стану.

        Повертає (тип, індекс еталона):
          'correct'  — стан точно збігається з еталоном k,
          'inverse'  — стан збігається з інверсією еталона −S^k
                       (паразитний атрактор, властивий правилу Хебба),
          'spurious' — хибний атрактор (не збігається з жодним еталоном).
        """
        for k, p in enumerate(self.patterns):
            if np.array_equal(state, p):
                return "correct", k
        for k, p in enumerate(self.patterns):
            if np.array_equal(state, -p):
                return "inverse", k
        return "spurious", -1
