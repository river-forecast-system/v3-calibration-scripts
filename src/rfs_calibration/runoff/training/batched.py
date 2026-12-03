"""
Batched fitting of a basin's areas, many areas at a time.

An area depends only on the areas upstream of it, so the areas fall into levels: an area's level is one more than the
deepest level upstream of it, and every area of a level trains at once, its parameters one slice of stacked tensors.
Each area's gauges are routed through a list of (gauge, cell) pairs of the area's own cells, so areas of a few cells
and of thousands share one batch without padding, and the discharge every area's gauges take from cells outside the
area is held fixed at the start of the level. Within the level the areas are packed into groups that fit a memory
budget.

Each area trains until its loss has not improved by tol for patience steps, or for at most steps steps, and keeps its
best parameters; a group stops when every area in it has stopped.

River losses (scale.river_losses), when given, are fixed before training: a gauge on a losing river compares its flow
less the river's loss, and the gauges below a losing river take their flow from river-route's hourly kernel over the
whole basin with every loss taken at each step.
"""

import numpy as np
import scipy.fft
import torch
from scipy.ndimage import minimum_filter1d
import torch.nn.functional as F

from rfs_calibration.runoff.training.bias import gauge_losses
from rfs_calibration.runoff.features import LAGS, MEANS, doy_harmonics, first_year_history, lagged, trailing_mean
from rfs_calibration.runoff.config import DAYS, period_masks
from rfs_calibration.runoff.training.basin import plan_areas, routed_cells

N_RUNOFF = len(LAGS) + len(MEANS)  # the inputs that differ by cell; the rest, the time of year, are shared
N_TIME = 2 + 12  # the time of year: one harmonic and the one-hot month
N_FEATURES = N_RUNOFF + N_TIME
# --features long adds, for the slow parts of the runoff (storage, baseflow), 180- and 365-day trailing means and
# 30- and 90-day trailing minimums; their days before DAYS begins are the whole of its first year
LONG_MEANS = (180, 365)
LONG_MINS = (30, 90)
UNTRAINED = (0.0, -6.0)  # the outputs of an untrained area: no multiplier, the least base
# units whose runoff inputs are one tensor: a group holds at most max_cells (1,500) cells, so one chunk per group, and
# 1,500 x 27,394 days x 16 hidden units stays under MPS's 2**31 elements per tensor
CELL_CHUNK = 1_500


def n_runoff(features: str = 'base') -> int:
    return N_RUNOFF + (len(LONG_MEANS) + len(LONG_MINS) if features == 'long' else 0)


def trailing_min(depth: np.ndarray, window: int) -> np.ndarray:
    return minimum_filter1d(depth, window, axis=1, mode='nearest', origin=(window - 1) // 2)


def mlp_features(depth: np.ndarray, mu: np.ndarray, features: str = 'base') -> np.ndarray:
    """(cells, days, 25) the MLP's inputs: lagged and trailing-mean runoff over the cell's mean, the day of year, and
    the one-hot month. The days before DAYS begins are the end of its first year (first_year_history). With features
    'long', the long trailing means and minimums follow the runoff inputs (cells, days, 29)."""
    long = features == 'long'
    history = first_year_history(depth, DAYS, max(LONG_MEANS) if long else 90)
    scaled = np.concatenate([history, depth], axis=1) / mu[:, None]
    extra = ([trailing_mean(scaled, w) for w in LONG_MEANS] + [trailing_min(scaled, w) for w in LONG_MINS]
             if long else [])
    runoff = np.log1p(np.maximum(np.stack([lagged(scaled, k) for k in LAGS] +
                                          [trailing_mean(scaled, w) for w in MEANS] + extra, axis=2), -0.99))
    runoff = runoff[:, history.shape[1]:]
    toy = np.concatenate([doy_harmonics(DAYS, 1), np.eye(12)[DAYS.month.to_numpy() - 1]], axis=1)
    return np.concatenate([runoff, np.broadcast_to(toy, (depth.shape[0], *toy.shape))], axis=2).astype(np.float32)


def area_levels(plan: dict, upstream: np.ndarray) -> list[list[int]]:
    """The fitted areas in levels: an area's level is 0 with no fitted area upstream, else one more than the deepest
    level upstream of it."""
    rows = plan['area_rows']
    areas = list(plan['order'])
    level = {}
    # one pass in river (DFS) order: an area's upstream areas are the ones on the stack whose rows lie in its range of
    # rows, which nest, so they are popped as it is met (linear in the areas)
    stack = []  # (row, level), rows increasing
    for a in sorted(areas, key=lambda a: rows[a]):
        lo = rows[a] - upstream[rows[a]]
        deepest = -1
        while stack and stack[-1][0] >= lo:
            deepest = max(deepest, stack.pop()[1])
        level[a] = deepest + 1
        stack.append((rows[a], level[a]))
    by_level = [[] for _ in range(max(level.values(), default=-1) + 1)]
    for a in sorted(areas):
        by_level[level[a]].append(a)
    return by_level


def apply_outputs(depth, mu, out, bound: float = 0.0, base_cap: float = 0.0, floor: float = 0.0):
    """Corrected depths from the model's two outputs: depth times the multiplier, exp(out0) or, with bound B > 1,
    exp(log B tanh(out0 / log B)) between 1/F and B, where F is floor (B when 0) and log F takes log B's place below
    1; plus mu times softplus(out1) or, with base_cap c > 0, c sigmoid(out1), at most c times the cell's mean depth.
    Never below zero."""
    m0, m1 = out[..., 0], out[..., 1]
    if bound and bound > 1:
        log_b, log_f = float(np.log(bound)), float(np.log(floor if floor and floor > 1 else bound))
        m0 = torch.where(m0 >= 0, log_b * torch.tanh(m0 / log_b), log_f * torch.tanh(m0 / log_f))
    base = base_cap * torch.sigmoid(m1) if base_cap else F.softplus(m1)
    return depth * torch.exp(m0) + mu[:, None] * base


def initial_parameters(k: int, hidden: int, n_features: int = N_FEATURES) -> dict:
    """The starting parameters of k areas: no correction (the outputs UNTRAINED), the same random first layer."""
    generator = torch.Generator().manual_seed(0)
    w1 = torch.randn(n_features, hidden, generator=generator) / np.sqrt(n_features)
    return {'w1': w1.expand(k, -1, -1).clone(), 'b1': torch.zeros(k, hidden), 'w2': torch.zeros(k, hidden, 2),
            'b2': torch.tensor(UNTRAINED).expand(k, -1).clone()}


def fit_basin_batched(inputs, responses, options: dict, log) -> dict:
    cells_of, h_of, _ = responses
    # --no-merge: every fitted gauge keeps its own area, however small (with split cells each has its own pieces)
    plan = plan_areas(inputs, 0.0 if options.get('no_merge') else 0.5, options.get('blend', 0.0))
    blend = plan.get('blend')
    if blend is not None:  # every cell's mixed model outputs, (cells, days, 2), all UNTRAINED to begin with
        options['_total_out'] = np.tile(np.float32(UNTRAINED), (inputs.cells.shape[0], len(DAYS), 1))
    else:
        options.pop('_total_out', None)
    n_days = len(DAYS)
    n_lags = next((x.shape[1] for x in h_of if x.size), 1)
    n_fft = scipy.fft.next_fast_len(n_days + n_lags)
    # the production model trains on every year; the trials on the training years only
    train = (DAYS.year.to_numpy() >= 1951) if options.get('train_all') else period_masks()['train']
    train_index = np.flatnonzero(train)
    depth = np.asarray(inputs.depth, dtype=np.float32)  # no copy when it is float32 already
    mu = np.maximum(depth[:, train].mean(axis=1, dtype=np.float64), 1e-7).astype(np.float32)
    current = depth.copy()
    fitted = np.flatnonzero(inputs.gauges['fitted'].to_numpy())
    lrow = inputs.gauges['lrow'].to_numpy()
    observed = inputs.observed[:, train].astype(np.float32)
    gauges_of_cell = [[] for _ in range(inputs.cells.shape[0])]
    for g in fitted:
        for c in cells_of[g]:
            gauges_of_cell[c].append(g)
    # 'auto' trains each group of up to small_cells cells on the CPU and every larger group on the GPU: a few cells are
    # milliseconds of work, which the CPU's idle cores do at once while the GPU would only queue them
    choice = options.get('device', 'auto')
    gpu_device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    small_cells = options.get('small_cells', 100)

    def device_for(group) -> torch.device:
        if choice != 'auto':
            return torch.device(choice)
        return torch.device('cpu') if sum(j['own'].size for j in group) <= small_cells else gpu_device

    # each fitted gauge's routed discharge of the current depths, updated as areas change
    depth_spectra = scipy.fft.rfft(current, n=n_fft, axis=1)
    total = {g: routed_cells(h_of[g], depth_spectra, cells_of[g], n_fft, n_days) for g in fitted}
    del depth_spectra
    # --skip-days: the days whose runoff reaches a training day within the routing's n_lags days; the others cannot
    # change the loss, so in training the MLP runs on these days only and the rest keep ERA5's depth
    if options.get('skip_days'):
        reach = np.concatenate([[0], np.cumsum(train.astype(np.int64))])
        ahead = np.minimum(np.arange(n_days) + n_lags, n_days)
        options['_need_index'] = np.flatnonzero(reach[ahead] - reach[np.arange(n_days)] > 0)
    else:
        options.pop('_need_index', None)
    levels = area_levels(plan, inputs.upstream)
    # river losses (scale.river_losses.losses_of), spread along each losing gauge's reach: {river row: (p, cap, w)}
    # for the routing, {gauge row: (p, cap)} and each gauge's reach. In training a losing gauge takes its reach's whole
    # loss from the flow reaching it (train_group); the gauges below any losing river take their flow routed exactly,
    # once, just before their level trains, with every loss but their own reach's
    river_losses = options.get('_river_losses') or {}
    reaches = options.get('_reaches') or {}
    gauge_losses = options.get('_gauge_losses') or {}
    losing_rows = np.array(sorted(river_losses), dtype=np.int64)
    below_losses = [int(g) for g in fitted  # a losing river within the gauge's rows, its own and those upstream
                    if np.searchsorted(losing_rows, lrow[g], side='right')
                    > np.searchsorted(losing_rows, lrow[g] - inputs.upstream[lrow[g]])]
    options['_loss_of_gauge'] = {int(g): gauge_losses[int(lrow[g])] for g in fitted if int(lrow[g]) in gauge_losses}
    max_pairs = options.get('max_pairs', 20_000)  # (gauge, cell) pairs routed at once
    max_gauges = options.get('max_gauges', 2_000)  # routed gauge instances at once, each a series of training days
    max_cells = options.get('max_cells', 1_500)  # cells whose features are held at once
    params, n_groups, steps_taken = {}, 0, []

    for level in levels:
        # the gauges below a losing river trained in this level: their flow routed exactly, as it reaches them from
        # everything upstream (already trained), over the rivers upstream of them only
        now = [g for g in below_losses if plan['gauge_area'][g] in set(level)]
        if now:
            from rfs_calibration.runoff.training.river_losses import route_exact

            own = {r for g in now for r in reaches.get(int(lrow[g]), ())}  # taken in training at the gauge instead
            exact = route_exact(inputs, current, {r: v for r, v in river_losses.items() if r not in own}, gauges=now)
            for g in now:
                total[g] = exact[g]
        # each area's own cells, its gauges, and their (gauge, own cell) pairs
        jobs = []
        for a in level:
            if blend is not None:  # the cells whose mix holds this area's model, and its share of each
                rows = np.flatnonzero(blend[1] == a)
                rows = rows[np.argsort(blend[0][rows])]
                own, share = blend[0][rows], blend[2][rows]
            else:
                own, share = np.flatnonzero(plan['cell_owner'] == a), None
            loss_gauges = np.flatnonzero(plan['gauge_area'] == a)
            if loss_gauges.size == 0 or own.size == 0:
                continue
            pairs = []
            for g in loss_gauges:
                local = np.searchsorted(own, cells_of[g])
                is_own = (local < own.shape[0]) & (own[np.minimum(local, own.shape[0] - 1)] == cells_of[g])
                pairs.append((local[is_own], np.flatnonzero(is_own)))
            jobs.append({'area': a, 'own': own, 'share': share, 'gauges': loss_gauges, 'pairs': pairs,
                         'n_pairs': sum(p[0].size for p in pairs)})
        # pack the level's areas into groups within the budgets, largest first
        jobs.sort(key=lambda j: -j['own'].size)
        groups, group, pairs_in, cells_in, gauges_in = [], [], 0, 0, 0
        for job in jobs:
            if group and (pairs_in + job['n_pairs'] > max_pairs or cells_in + job['own'].size > max_cells
                          or gauges_in + job['gauges'].size > max_gauges):
                groups.append(group)
                group, pairs_in, cells_in, gauges_in = [], 0, 0, 0
            group.append(job)
            pairs_in += job['n_pairs']
            cells_in += job['own'].size
            gauges_in += job['gauges'].size
        if group:
            groups.append(group)

        changes = []
        for group in groups:
            n_groups += 1
            changes += train_group(group, current, depth, mu, h_of, total, observed, train_index, params, steps_taken,
                                   options, device_for(group), n_fft, n_days)
        if blend is not None and changes:
            # each area's outputs join its cells' mixes, in place of the untrained (0, -6) they held; a cell shared by
            # areas of one level takes all their changes; then the mixed cells' new depths
            total_out = options['_total_out']
            for job, contribution in changes:
                total_out[job['own']] += contribution - job['share'][:, None, None] * np.array(UNTRAINED, np.float32)
            cells = np.unique(np.concatenate([job['own'] for job, _ in changes]))
            with torch.no_grad():
                new = apply_outputs(torch.from_numpy(depth[cells]), torch.from_numpy(mu[cells]),
                                    torch.from_numpy(total_out[cells]), options.get('bound', 0.0),
                                    options.get('base_cap', 0.0), options.get('floor', 0.0)).numpy()
            changes = [({'own': cells}, new.astype(np.float32))]
        # every fitted gauge the level's cells reach takes the change of their depths
        for job, new in changes:
            own = job['own']
            reached = np.unique(np.concatenate([np.array(gauges_of_cell[c], dtype=np.int64) for c in own]))
            change = scipy.fft.rfft(new - current[own], n=n_fft, axis=1)
            for g in reached:
                local = np.searchsorted(own, cells_of[g])
                is_own = (local < own.shape[0]) & (own[np.minimum(local, own.shape[0] - 1)] == cells_of[g])
                total[g] = total[g] + routed_cells(h_of[g][is_own], change, local[is_own], n_fft, n_days)
            current[own] = new
    log(f'{len(plan["order"])} areas in {len(levels)} levels, {n_groups} groups')
    if steps_taken:
        log(f'steps per area: median {int(np.median(steps_taken))}, max {int(np.max(steps_taken))}')
    return {'plan': plan, 'params': params, 'corrected': current, 'mu': mu, 'n_fft': n_fft}


def train_group(group, current, depth, mu, h_of, total, observed, train_index, params, steps_taken, options, device,
                n_fft, n_days):
    """Train one group of areas together; record each area's parameters and return (job, new depths) for each."""
    k = len(group)
    offsets = np.cumsum([0] + [j['own'].size for j in group])
    cell_area = np.repeat(np.arange(k), [j['own'].size for j in group])
    own_all = np.concatenate([j['own'] for j in group])
    # the routed gauges of the group: one instance of a gauge per area whose loss it is in
    pair_cell, pair_inst, pair_h, frozen, target, inst_area, inst_loss = [], [], [], [], [], [], []
    loss_of = options.get('_loss_of_gauge') or {}  # river losses: the (p, cap) of each fitted gauge on a losing river
    inst = 0
    for i, job in enumerate(group):
        own = job['own']
        own_spectra = scipy.fft.rfft(current[own], n=n_fft, axis=1)
        for g, (local, which) in zip(job['gauges'], job['pairs']):
            block = h_of[g][which]
            # the discharge of the area's gauge from outside it: the gauge's total less its own cells' share now
            own_now = routed_cells(block, own_spectra, local, n_fft, n_days)
            frozen.append(torch.as_tensor((total[g] - own_now)[train_index][None], device=device))
            target.append(observed[g])
            inst_area.append(i)
            inst_loss.append(loss_of.get(int(g)))
            pair_cell.append(local + offsets[i])
            pair_inst.append(np.full(local.size, inst))
            pair_h.append(block)
            inst += 1
    pair_cell, pair_inst = np.concatenate(pair_cell), np.concatenate(pair_inst)
    spectra = scipy.fft.rfft(np.concatenate(pair_h).astype(np.float32), n=n_fft, axis=1)
    hr = torch.tensor(spectra.real.astype(np.float32), device=device)
    hi = torch.tensor(spectra.imag.astype(np.float32), device=device)
    pc = torch.tensor(pair_cell, device=device)
    pi = torch.tensor(pair_inst, device=device)
    frozen = torch.cat(frozen)
    target = torch.tensor(np.array(target), device=device)
    threshold = None
    if options.get('event_weight'):  # each instance's event threshold: a quantile of
        # its observed training days
        with np.errstate(all='ignore'):
            thr = np.nanquantile(target.cpu().numpy(), options.get('event_quantile', 0.95), axis=1)
        threshold = torch.tensor(np.nan_to_num(thr, nan=np.inf).astype(np.float32), device=device)
    inst_area_t = torch.tensor(np.array(inst_area), device=device)
    n_inst = inst
    inst_frac_t = inst_cap_t = None
    if any(x is not None for x in inst_loss):  # each instance's share lost on the training days, and its cap
        frac = np.zeros((n_inst, train_index.size), dtype=np.float32)
        cap = np.full(n_inst, np.inf, dtype=np.float32)
        for i, x in enumerate(inst_loss):
            if x is not None:
                frac[i], cap[i] = x[0][train_index], x[1]
        inst_frac_t, inst_cap_t = torch.tensor(frac, device=device), torch.tensor(cap, device=device)
    # the inputs that differ by cell (runoff lags and means) in chunks, so that no tensor passes MPS's 2**31 elements;
    # the time of year is one (days, inputs) table for every cell, its first-layer term computed per area
    need = options.get('_need_index')  # --skip-days: the days the MLP runs on in training (None: every day)
    features = options.get('features', 'base')
    n_cell = n_runoff(features)  # the inputs that differ by cell
    toy_all = torch.tensor(mlp_features(depth[own_all[:1]], mu[own_all[:1]], features)[0, :, n_cell:],
                           device=device)
    toy = toy_all[torch.as_tensor(need, device=device)] if need is not None else toy_all
    # --mlp-bf16: on the GPU the MLP runs in bfloat16 (float32's range, 2.4x faster here); its outputs return to float32
    # before the bounds, the routing and the loss
    low = torch.bfloat16 if options.get('mlp_bf16') and device.type == 'mps' else None

    def runoff_inputs(days=None):
        """The cells' runoff inputs on the device, in chunks, on these days (None: every day)."""
        return [torch.tensor(mlp_features(depth[own_all[i:i + CELL_CHUNK]], mu[own_all[i:i + CELL_CHUNK]], features)
                             [:, :, :n_cell][:, days if days is not None else slice(None)],
                             device=device, dtype=low or torch.float32)
                for i in range(0, own_all.size, CELL_CHUNK)]

    x = runoff_inputs(need)
    mixed = options.get('_total_out') is not None
    if mixed:  # each row's share of its cell, and the rest of the cell's mix (its other areas), held while training
        share_t = torch.tensor(np.concatenate([j['share'] for j in group]), device=device)[:, None, None]
        rest = options['_total_out'][own_all] - np.concatenate([j['share'] for j in group])[:, None, None] * \
            np.array(UNTRAINED, np.float32)
        rest_t = torch.tensor(rest[:, need] if need is not None else rest, device=device)
        del rest
    d = torch.tensor(depth[own_all], device=device)
    m = torch.tensor(mu[own_all], device=device)
    ca = torch.tensor(cell_area, device=device)
    tidx = torch.tensor(train_index, device=device)
    n_freq = n_fft // 2 + 1
    bound, base_cap, floor = options.get('bound', 0.0), options.get('base_cap', 0.0), options.get('floor', 0.0)
    theta = {name: value.to(device).clone().requires_grad_()
             for name, value in initial_parameters(k, options['hidden'], n_cell + N_TIME).items()}
    optimizer = torch.optim.Adam([{'params': list(theta.values())}], lr=options['lr'])
    need_t = torch.as_tensor(need, device=device) if need is not None else None

    def outputs(every_day: bool = False):
        """(cells, days, 2) the model's outputs on the training days, or every day."""
        days_x, days_toy = (runoff_inputs(), toy_all) if every_day and need is not None else (x, toy)
        shared = torch.einsum('tf,kfh->kth', days_toy, theta['w1'][:, n_cell:]) + theta['b1'][:, None, :]
        parts = []
        for i, xs in enumerate(days_x):
            area = ca[i * CELL_CHUNK:(i + 1) * CELL_CHUNK]
            if low is not None:
                h = torch.tanh(torch.einsum('ctf,cfh->cth', xs, theta['w1'][area][:, :n_cell].to(low))
                               + shared[area].to(low))
                out = torch.einsum('cth,cho->cto', h, theta['w2'][area].to(low)).float()
                parts.append(out + theta['b2'][area][:, None, :])
                continue
            h = torch.tanh(torch.einsum('ctf,cfh->cth', xs, theta['w1'][area][:, :n_cell]) + shared[area])
            parts.append(torch.einsum('cth,cho->cto', h, theta['w2'][area]) + theta['b2'][area][:, None, :])
        return torch.cat(parts)

    def corrected(every_day: bool = False):
        """(cells, days) each cell's corrected depth. With --skip-days the MLP runs on the needed days only and the
        other days keep ERA5's depth, unless every_day (the final depths). With --blend, the outputs are the row's
        share of its cell's mix plus the rest of the mix."""
        out = outputs(every_day)
        if mixed:
            out = rest_t + share_t * out
        if need is None or every_day:
            return apply_outputs(d, m, out, bound, base_cap, floor)
        return d.index_copy(1, need_t, apply_outputs(d[:, need_t], m, out, bound, base_cap, floor))

    def area_losses(dep):
        """(areas,) the mean loss of each area's gauges."""
        spectrum = torch.fft.rfft(dep, n=n_fft)
        dr, di = spectrum.real[pc], spectrum.imag[pc]
        qr = torch.zeros(n_inst, n_freq, device=device).index_add_(0, pi, hr * dr - hi * di)
        qi = torch.zeros(n_inst, n_freq, device=device).index_add_(0, pi, hr * di + hi * dr)
        q = torch.fft.irfft(torch.complex(qr, qi), n=n_fft)[:, :n_days][:, tidx] + frozen
        if inst_frac_t is not None:  # a gauge on a losing river sees the flow less the river's loss
            q = q - torch.minimum(inst_frac_t * q.clamp(min=0), inst_cap_t[:, None])
        per_gauge = gauge_losses(q, target, options['kge_weight'], 0.0, False, options.get('event_weight', 0.0),
                                 threshold)
        total_ = torch.zeros(k, device=device).index_add_(0, inst_area_t, per_gauge)
        count = torch.zeros(k, device=device).index_add_(0, inst_area_t, torch.ones_like(per_gauge))
        return total_ / count.clamp(min=1)

    out_penalty = options.get('out_penalty', 0.0)
    cell_count = torch.bincount(ca, minlength=k).clamp(min=1).float()

    def penalty(dep):
        p = (theta['w2'] ** 2).mean(dim=(1, 2)) + 1e-2 * (theta['w1'] ** 2).mean(dim=(1, 2))
        if out_penalty:  # how far the corrected depths move from ERA5's, in log ratio, each area's cells and days
            ratio = torch.log(torch.clamp(dep + 0.01 * m[:, None], min=1e-3 * m[:, None]) / (d + 0.01 * m[:, None]))
            square = ratio ** 2 if need_t is None else (ratio ** 2)[:, need_t]  # over the days the MLP ran on
            p = p + out_penalty / options['penalty'] * (
                torch.zeros(k, device=device).index_add_(0, ca, square.mean(dim=1)) / cell_count)
        return p

    max_steps, patience, tol = options['steps'], options.get('patience', 20), options.get('tol', 1e-4)
    best = torch.full((k,), float('inf'), device=device)
    best_theta = {name: value.detach().clone() for name, value in theta.items()}
    stale = torch.zeros(k, dtype=torch.int64, device=device)
    stopped_at = np.full(k, max_steps)
    # each area's best loss so far after step 1 and every 25 steps to the last: how fast training is still improving
    curve_steps = (1,) + tuple(range(25, max_steps + 1, 25))
    curve = {}
    for step in range(max_steps):
        optimizer.zero_grad()
        dep = corrected()
        area_loss = area_losses(dep)
        (area_loss + options['penalty'] * penalty(dep)).sum().backward()
        with torch.no_grad():  # the parameters that gave this loss, before the step moves them
            current_loss = area_loss.detach()
            improved = current_loss < best * (1 - tol)
            best = torch.where(improved, current_loss, best)
            if step + 1 in curve_steps:
                curve[step + 1] = best.clone()
            stale = torch.where(improved, torch.zeros_like(stale), stale + 1)
            for name in theta:
                shape = (k,) + (1,) * (theta[name].dim() - 1)
                best_theta[name] = torch.where(improved.view(shape), theta[name].detach(), best_theta[name])
        optimizer.step()
        if (step + 1) % 10 == 0:
            done = (stale >= patience).cpu().numpy()
            stopped_at = np.where(done & (stopped_at == max_steps), step + 1, stopped_at)
            if done.all():
                break
    steps_taken.extend(stopped_at.tolist())
    for s in curve_steps:  # a group that stopped early: its areas keep their best loss at the later checkpoints
        curve.setdefault(s, best.clone())
    with torch.no_grad():
        for name in theta:
            theta[name].copy_(best_theta[name])
        if mixed:  # each row's share of its area's outputs every day, which the caller mixes into its cell
            new_depth = (share_t * outputs(every_day=True)).float().cpu().numpy()
        else:
            new_depth = corrected(every_day=True).cpu().numpy().astype(np.float32)
    out = []
    for i, job in enumerate(group):
        state = {name: theta[name][i].detach().cpu().clone() for name in theta}
        params[job['area']] = {'state': state, 'export': {n: v.numpy().copy() for n, v in state.items()},
                               'loss': float(best[i]), 'cells': job['own'],
                               'curve': {s: float(v[i]) for s, v in curve.items()}}
        out.append((job, new_depth[offsets[i]:offsets[i + 1]]))
    return out
