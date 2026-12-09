import numpy as np
from scipy.linalg.blas import ssyrk, strsv
from scipy.linalg.lapack import spotrf
from scipy.special import logsumexp

SOLVER = "@BeatSeat"
HARNESS = "codex"
MODEL = "gpt-6.2-astra"
REASONING_EFFORT = "ultra"
METHOD = "Two-temperature single-precision relaxation followed by safeguarded reduced Schur Newton with float64 residuals."


def log_solve(cost, a, b, ta, tb, gap_budget):
    """Log-domain continuation for inputs outside the scaling kernel's range."""
    log_a, log_b = np.log(a), np.log(b)
    temperature = max(1.0, np.ptp(cost) / 24)
    y = np.zeros_like(b)
    while True:
        p = 1 / (1 + temperature * ta)
        beta = 1 + temperature * tb
        kernel = -cost / temperature

        def evaluate(y):
            row = logsumexp(kernel + y, axis=1)
            x = p * (log_a - row)
            col = logsumexp(kernel + x[:, None], axis=0)
            return beta * y + col - log_b, x, row, col

        residual, x, row, col = evaluate(y)
        tolerance = 1e-8 if temperature == 1 else 0.015
        for iteration in range(2000):
            error = abs(residual).max()
            if error < tolerance:
                if (
                    temperature != 1
                    or 0.51 * (np.exp(log_b - tb * y) @ (residual * residual))
                    <= gap_budget
                ):
                    break
            row_cond = np.exp(kernel + y - row[:, None])
            col_cond = np.exp(kernel + x[:, None] - col)
            jacobian = -p * (col_cond.T @ row_cond)
            jacobian.flat[:: b.size + 1] += beta
            try:
                delta = np.linalg.solve(jacobian, residual)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(jacobian, residual, rcond=None)[0]
            factor = 1.0
            for trial in range(32):
                candidate = y - factor * delta
                state = evaluate(candidate)
                if abs(state[0]).max() < error:
                    break
                factor *= 0.5
            else:
                candidate = y - residual / beta
                state = evaluate(candidate)
            y = candidate
            residual, x, row, col = state
        if temperature == 1:
            return x, y
        finer = max(1.0, temperature * 0.25)
        y *= temperature / finer
        temperature = finer


def log_product(kernel, y, limit):
    return np.log2(kernel @ np.exp2(y))


def relax(kernel, log_a, log_b, p, q, omega, sweeps, limit):
    """Single-precision SOR in base-two log scaling coordinates."""
    p, q, omega = map(np.float32, (p, q, omega))
    la, lb = log_a.astype(np.float32), log_b.astype(np.float32)
    x = p * (la - np.log2(kernel @ np.ones_like(lb)))
    y = q * (lb - log_product(kernel.T, x, limit))
    wx, wy = omega * p, omega * q
    row, col = wx * la, wy * lb
    keep = 1 - omega
    kt = kernel.T
    for _ in range(sweeps):
        x = row + keep*x - wx * np.log2(kernel @ np.exp2(y))
        y = col + keep*y - wy * np.log2(kt @ np.exp2(x))
    return x, y


def fast(cost, a, b, eps, ra, rb):
    ta, tb = eps / ra, eps / rb
    la, lb = np.log2(a), np.log2(b)
    # Select the log-domain solver before creating out-of-range float32 weights.
    if cost.min() < -40 * eps or max(abs(la).max(), abs(lb).max()) > 80:
        return None

    temperature = 10.0
    inv_unit = -1.4426950408889634 / eps
    hot = np.multiply(cost, inv_unit / temperature, dtype=np.float32, order="C")
    np.maximum(hot, -90, out=hot)
    np.exp2(hot, out=hot)
    headroom = 125 - np.log2(max(hot.shape))
    x, y = relax(
        hot,
        la,
        lb,
        1 / (1 + temperature * ta),
        1 / (1 + temperature * tb),
        1.65,
        10,
        min(120, headroom - 6),
    )
    # Split the entropy correction in proportion to the marginal penalties.
    x0 = temperature * x.astype(np.float64) - (temperature - 1) * (ra / (ra + rb)) * la
    y0 = temperature * y.astype(np.float64) - (temperature - 1) * (rb / (ra + rb)) * lb
    kernel = np.multiply(cost, inv_unit, order="C")
    kernel += x0[:, None]
    kernel += y0
    peak = kernel.max()
    if not peak < 95:
        return None
    np.maximum(kernel, -700, out=kernel)
    np.exp2(kernel, out=kernel)
    row_target, col_target = la - ta * x0, lb - tb * y0
    p, q = 1 / (1 + ta), 1 / (1 + tb)
    warm = np.maximum(kernel, 1e-28).astype(np.float32)
    _, y = relax(
        warm,
        row_target,
        col_target,
        p,
        q,
        1.82,
        14,
        min(120, headroom - max(peak, -92)),
    )
    y = y.astype(np.float64) if abs(y).max() < 300 else np.zeros_like(b)

    target = 1e-12 + 1e-11 * (ra + rb) * a.sum()
    trials = 0
    previous_y, previous_error = y, np.inf
    displacement = 0.0
    for iteration in range(85):
        if iteration % 6 == 0 and abs(y).max() > 460:
            return None
        v = np.exp2(y)
        kv = kernel @ v
        x = p * (row_target - np.log2(kv))
        if iteration >= 4 and not abs(x).max() < 800:
            return None
        u = np.exp2(x)
        ku = kernel.T @ u
        log_ku = np.log2(np.maximum(ku, 1e-300))
        residual = (1 + tb) * y + log_ku - col_target
        error = abs(residual).max()
        if iteration and error > max(1.3 * previous_error, 1e-3) and trials < 6:
            displacement *= 0.5
            y = previous_y - displacement
            trials += 1
            continue
        if error < 0.01:
            # For |z| < .01, KL(q*2**z || q) <= .25*q*z**2.
            # The row KL vanishes because x was obtained by exact elimination.
            mass = b * np.exp2(-tb * (y0 + y))
            if 0.25 * rb * (mass @ (residual * residual)) < 0.85 * target:
                # Bound any marginal contribution introduced by the kernel floor.
                min_mass_log = min(
                    (la - ta * (x0 + x)).min(), (lb - tb * (y0 + y)).min()
                )
                if log_ku.min() < -995:
                    return None
                if x.max() + y.max() - 700 > min_mass_log - 60 - np.log2(cost.size):
                    return None
                unit = eps * 0.6931471805599453
                return unit * (x0 + x), unit * (y0 + y)
        if not error < 32:
            return None
        if iteration == 0 or trials or error > 0.55 * previous_error:
            # Column-mass similarity transforms the reduced Jacobian to
            # (1+tb)I - p*B.T@B, with B the normalized coupling.
            log_mass = y + log_ku
            if not abs(log_mass).max() < 180:
                return None
            left = np.sqrt(u / kv)
            right = np.sqrt(v / ku)
            normalized = kernel * left[:, None]
            normalized *= right
            np.maximum(normalized, 1e-16, out=normalized)
            normalized = normalized.astype(np.float32)
            schur = ssyrk(-p, normalized.T, lower=1)
            schur.flat[:: b.size + 1] += 1 + tb
            chol, info = spotrf(schur, lower=1, clean=0, overwrite_a=True)
            if info:
                return None
            diagonal = np.sqrt(v * ku)
        rhs = (diagonal * residual).astype(np.float32)
        step = strsv(chol, rhs, lower=1, overwrite_x=True)
        step = strsv(chol, step, lower=1, trans=1, overwrite_x=True) / diagonal
        previous_y, previous_error = y, error
        trials = 0
        displacement = step * min(1, 65 / max(1, abs(step).max()))
        y = previous_y - displacement
    return None


def solve(inp):
    cost = np.asarray(inp["C"], dtype=float)
    a = np.asarray(inp["a"], dtype=float)
    b = np.asarray(inp["b"], dtype=float)
    eps, ra, rb = inp["eps"], inp["rho_a"], inp["rho_b"]
    transpose = a.size < b.size
    if transpose:
        cost, a, b, ra, rb = cost.T, b, a, rb, ra
    # An exact translation of the dual makes both reference totals equal.
    log_ratio = np.log(a.sum()) - np.log(b.sum())
    shift = (ra / (ra + rb)) * rb * log_ratio
    a = a * np.exp(-shift / ra)
    b = b * np.exp(shift / rb)
    result = fast(cost, a, b, eps, ra, rb)
    if result is None:
        gap_budget = (1e-12 + 1e-11 * (ra * a.sum() + rb * b.sum())) / rb
        x, y = log_solve(cost / eps, a, b, eps / ra, eps / rb, gap_budget)
        result = eps * x, eps * y
    f, g = result[0] + shift, result[1] - shift
    if transpose:
        f, g = g, f
    return {"f": f, "g": g}
