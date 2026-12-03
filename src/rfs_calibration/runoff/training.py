"""
Training one basin's areas, many areas at a time.

An area depends only on the areas upstream of it, so the areas fall into levels: an area's level is one more than the
deepest level upstream of it, and every area of a level trains at once, its parameters one slice of stacked tensors.
While a level trains, the discharge its gauges receive from cells outside their area is held at the current depths:
corrected upstream (trained already), raw elsewhere. Each area's gauges are routed through a list of (gauge, cell)
pairs of the area's own cells, so areas of a few cells and of thousands share one batch, and within a level the areas
are packed into groups that fit a memory budget.

Each area trains with Adam until its loss has not improved by TOL for patience steps, or for at most steps steps, and
keeps its best parameters. Its loss is the mean over its gauges of loss.gauge_loss, plus penalty times the mean square
of its weights and out_penalty / penalty times the mean squared log ratio of its corrected to raw depths.

In training the network runs only on the days whose runoff reaches a training day within the responses' lags; the
others cannot change the loss. Groups of up to SMALL_CELLS cells train on the CPU, larger ones on the GPU in bfloat16
(the outputs return to float32 before the bounds, the routing and the loss); in a giant basin every group trains on the
GPU. With blend, a cell's model outputs are the mix of its areas' (model.py): while an area trains, its cells' other
areas' outputs are held as they are.

River losses, when the basin has any, are fixed before training: a losing gauge compares its flow less its reach's loss,
and the gauges below a losing river take their flow from river-route's hourly routing of the whole basin with every
loss taken, routed once just before their level trains.
"""

from dataclasses import dataclass

import numpy as np
import scipy.fft
import torch

from rfs_calibration.runoff.basins import BasinInputs, plan_areas
from rfs_calibration.runoff.config import DAYS, Compute, Options, training_days
from rfs_calibration.runoff.features import (
    HISTORY_DAYS,
    N_RUNOFF,
    N_TIME,
    first_year_history,
    runoff_features,
    time_features,
)
from rfs_calibration.runoff.loss import gauge_loss
from rfs_calibration.runoff.model import UNTRAINED, initial_parameters, to_depth
from rfs_calibration.runoff.responses import route_exact, routed_cells

TOL = 1e-4
SMALL_CELLS = 100
# cells whose runoff inputs are one tensor: max_cells (1,500) cells x 27,394 days x 16 hidden units stays under MPS's
# 2**31 elements per tensor
CELL_CHUNK = 1_500


@dataclass
class Fit:
    """What every group of a basin's training reads and updates."""

    options: Options
    depth: np.ndarray  # (cells, days) raw depths
    mu: np.ndarray  # (cells,) mean training depths
    current: np.ndarray  # (cells, days) the depths so far: corrected where trained
    h_of: list  # each gauge's responses
    total: dict  # {fitted gauge: (days,) its routed discharge of the current depths}
    observed: np.ndarray  # (gauges, training days)
    train_index: np.ndarray  # the training days
    need: np.ndarray  # the days the network runs on in training
    n_fft: int
    loss_of_gauge: dict  # {gauge: (p (days,), cap)} of the losing gauges
    total_out: np.ndarray | None  # with blend, (cells, days, 2) every cell's mixed outputs


def area_levels(plan: dict, upstream: np.ndarray) -> list[list[int]]:
    """The areas in levels: 0 with no area upstream, else one more than the deepest level upstream."""
    rows = plan['area_rows']
    level = {}
    stack = []  # (row, level), rows increasing: an area's upstream areas are the ones whose rows lie in its range
    for a in sorted(plan['order'], key=lambda a: rows[a]):
        lo = rows[a] - upstream[rows[a]]
        deepest = -1
        while stack and stack[-1][0] >= lo:
            deepest = max(deepest, stack.pop()[1])
        level[a] = deepest + 1
        stack.append((rows[a], level[a]))
    by_level = [[] for _ in range(max(level.values(), default=-1) + 1)]
    for a in sorted(plan['order']):
        by_level[level[a]].append(a)
    return by_level


def model_inputs(depth: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """(cells, days, 11) the runoff inputs of every day of DAYS, the first year's end standing in for 1949."""
    return runoff_features(np.concatenate([first_year_history(depth, DAYS), depth], axis=1), mu)[:, HISTORY_DAYS:]


def fit_basin(inputs: BasinInputs, responses, options: Options, compute: Compute, losses: tuple | None,
              giant: bool, log) -> dict:
    """Train a basin's areas. Returns the plan, each area's parameters, the corrected depths and mu."""
    cells_of, h_of, _ = responses
    plan = plan_areas(inputs, options.blend)
    blend = plan.get('blend')
    n_days = len(DAYS)
    n_lags = next((x.shape[1] for x in h_of if x.size), 1)
    n_fft = scipy.fft.next_fast_len(n_days + n_lags)
    train = training_days(options.train_all)
    depth = np.asarray(inputs.depth, dtype=np.float32)
    mu = np.maximum(depth[:, train].mean(axis=1, dtype=np.float64), 1e-7).astype(np.float32)
    fitted = np.flatnonzero(inputs.gauges['fitted'].to_numpy())
    lrow = inputs.gauges['lrow'].to_numpy()
    gauges_of_cell = [[] for _ in range(inputs.cells.shape[0])]
    for g in fitted:
        for c in cells_of[g]:
            gauges_of_cell[c].append(g)
    depth_spectra = scipy.fft.rfft(depth, n=n_fft, axis=1)
    total = {g: routed_cells(h_of[g], depth_spectra, cells_of[g], n_fft, n_days) for g in fitted}
    del depth_spectra
    reach = np.concatenate([[0], np.cumsum(train.astype(np.int64))])
    ahead = np.minimum(np.arange(n_days) + n_lags, n_days)
    river_losses, gauge_losses, reaches = losses or ({}, {}, {})
    fit = Fit(options, depth, mu, depth.copy(), h_of, total, inputs.observed[:, train].astype(np.float32),
              np.flatnonzero(train), np.flatnonzero(reach[ahead] - reach[np.arange(n_days)] > 0), n_fft,
              {int(g): gauge_losses[int(lrow[g])] for g in fitted if int(lrow[g]) in gauge_losses},
              np.tile(np.float32(UNTRAINED), (inputs.cells.shape[0], n_days, 1)) if blend is not None else None)
    gpu = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    small_cells = 0 if giant else SMALL_CELLS
    # the gauges below a losing river, other than on its own reach: their flow routed exactly just before their level
    losing_rows = np.array(sorted(river_losses), dtype=np.int64)
    below_losses = [int(g) for g in fitted if np.searchsorted(losing_rows, lrow[g], side='right')
                    > np.searchsorted(losing_rows, lrow[g] - inputs.upstream[lrow[g]])]
    params, n_groups, steps_taken = {}, 0, []
    levels = area_levels(plan, inputs.upstream)
    for level in levels:
        now = [g for g in below_losses if plan['gauge_area'][g] in set(level)]
        if now:
            own = {r for g in now for r in reaches.get(int(lrow[g]), ())}  # taken in training at the gauge instead
            exact = route_exact(inputs, fit.current, {r: v for r, v in river_losses.items() if r not in own}, now)
            for g in now:
                total[g] = exact[g]
        jobs = []
        for a in level:  # each area's cells (and with blend its share of each), its gauges, their (gauge, cell) pairs
            if blend is not None:
                rows = np.flatnonzero(blend[1] == a)
                rows = rows[np.argsort(blend[0][rows])]
                own, share = blend[0][rows], blend[2][rows]
            else:
                own, share = np.flatnonzero(plan['cell_owner'] == a), None
            area_gauges = np.flatnonzero(plan['gauge_area'] == a)
            if area_gauges.size == 0 or own.size == 0:
                continue
            pairs = []
            for g in area_gauges:
                local = np.searchsorted(own, cells_of[g])
                is_own = (local < own.shape[0]) & (own[np.minimum(local, own.shape[0] - 1)] == cells_of[g])
                pairs.append((local[is_own], np.flatnonzero(is_own)))
            jobs.append({'area': a, 'own': own, 'share': share, 'gauges': area_gauges, 'pairs': pairs,
                         'n_pairs': sum(p[0].size for p in pairs)})
        jobs.sort(key=lambda j: -j['own'].size)  # into groups within the budgets, largest first
        groups, group, pairs_in, cells_in, gauges_in = [], [], 0, 0, 0
        for job in jobs:
            if group and (pairs_in + job['n_pairs'] > compute.max_pairs
                          or cells_in + job['own'].size > compute.max_cells
                          or gauges_in + job['gauges'].size > compute.max_gauges):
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
            device = torch.device('cpu') if sum(j['own'].size for j in group) <= small_cells else gpu
            changes += train_group(group, fit, params, steps_taken, device)
        if blend is not None and changes:
            # each area's outputs join its cells' mixes in place of the UNTRAINED they held; then the new depths
            for job, contribution in changes:
                untrained = job['share'][:, None, None] * np.array(UNTRAINED, np.float32)
                fit.total_out[job['own']] += contribution - untrained
            cells = np.unique(np.concatenate([job['own'] for job, _ in changes]))
            with torch.no_grad():
                new = to_depth(torch.from_numpy(depth[cells]), torch.from_numpy(mu[cells]),
                               torch.from_numpy(fit.total_out[cells]), options.bound, options.floor,
                               options.base_cap).numpy()
            changes = [({'own': cells}, new.astype(np.float32))]
        for job, new in changes:  # every fitted gauge the level's cells reach takes the change of their depths
            own = job['own']
            reached = np.unique(np.concatenate([np.array(gauges_of_cell[c], dtype=np.int64) for c in own]))
            change = scipy.fft.rfft(new - fit.current[own], n=n_fft, axis=1)
            for g in reached:
                local = np.searchsorted(own, cells_of[g])
                is_own = (local < own.shape[0]) & (own[np.minimum(local, own.shape[0] - 1)] == cells_of[g])
                total[g] = total[g] + routed_cells(h_of[g][is_own], change, local[is_own], n_fft, n_days)
            fit.current[own] = new
    log(f'{len(plan["order"])} areas in {len(levels)} levels, {n_groups} groups')
    if steps_taken:
        log(f'steps per area: median {int(np.median(steps_taken))}, max {int(np.max(steps_taken))}')
    return {'plan': plan, 'params': params, 'corrected': fit.current, 'mu': mu, 'n_fft': n_fft}


def train_group(group: list[dict], fit: Fit, params: dict, steps_taken: list, device: torch.device) -> list:
    """Train one group of areas together; record each area's parameters in params and return (job, new depths) for
    each, or with blend (job, its share of its outputs)."""
    options, n_fft, n_days = fit.options, fit.n_fft, len(DAYS)
    k = len(group)
    offsets = np.cumsum([0] + [j['own'].size for j in group])
    cell_area = np.repeat(np.arange(k), [j['own'].size for j in group])
    own_all = np.concatenate([j['own'] for j in group])
    # the routed gauges of the group: one instance of a gauge per area whose loss it is in
    pair_cell, pair_inst, pair_h, frozen, target, inst_area, inst_loss = [], [], [], [], [], [], []
    inst = 0
    for i, job in enumerate(group):
        own_spectra = scipy.fft.rfft(fit.current[job['own']], n=n_fft, axis=1)
        for g, (local, which) in zip(job['gauges'], job['pairs'], strict=True):
            block = fit.h_of[g][which]
            # the discharge of the area's gauge from outside it: the gauge's total less its own cells' share now
            own_now = routed_cells(block, own_spectra, local, n_fft, n_days)
            frozen.append(torch.as_tensor((fit.total[g] - own_now)[fit.train_index][None], device=device))
            target.append(fit.observed[g])
            inst_area.append(i)
            inst_loss.append(fit.loss_of_gauge.get(int(g)))
            pair_cell.append(local + offsets[i])
            pair_inst.append(np.full(local.size, inst))
            pair_h.append(block)
            inst += 1
    spectra = scipy.fft.rfft(np.concatenate(pair_h).astype(np.float32), n=n_fft, axis=1)
    hr = torch.tensor(spectra.real.astype(np.float32), device=device)
    hi = torch.tensor(spectra.imag.astype(np.float32), device=device)
    pc = torch.tensor(np.concatenate(pair_cell), device=device)
    pi = torch.tensor(np.concatenate(pair_inst), device=device)
    frozen = torch.cat(frozen)
    target = torch.tensor(np.array(target), device=device)
    with np.errstate(all='ignore'):  # each instance's event threshold: a quantile of its observed training days
        thr = np.nanquantile(target.cpu().numpy(), options.event_quantile, axis=1)
    threshold = torch.tensor(np.nan_to_num(thr, nan=np.inf).astype(np.float32), device=device)
    inst_area_t = torch.tensor(np.array(inst_area), device=device)
    n_inst = inst
    inst_frac_t = inst_cap_t = None
    if any(x is not None for x in inst_loss):  # each losing instance's share lost on the training days, and its cap
        frac = np.zeros((n_inst, fit.train_index.size), dtype=np.float32)
        cap = np.full(n_inst, np.inf, dtype=np.float32)
        for i, x in enumerate(inst_loss):
            if x is not None:
                frac[i], cap[i] = x[0][fit.train_index], x[1]
        inst_frac_t, inst_cap_t = torch.tensor(frac, device=device), torch.tensor(cap, device=device)
    # the runoff inputs in chunks, so no tensor passes MPS's 2**31 elements; the time of year is one (days, 14) table
    # for every cell, its first-layer term computed per area
    need = fit.need
    toy_all = torch.tensor(time_features(DAYS), device=device)
    toy = toy_all[torch.as_tensor(need, device=device)]
    low = torch.bfloat16 if device.type == 'mps' else None

    def runoff_inputs(days=None):
        return [torch.tensor(model_inputs(fit.depth[own_all[i:i + CELL_CHUNK]], fit.mu[own_all[i:i + CELL_CHUNK]])
                             [:, days if days is not None else slice(None)], device=device, dtype=low or torch.float32)
                for i in range(0, own_all.size, CELL_CHUNK)]

    x = runoff_inputs(need)
    mixed = fit.total_out is not None
    if mixed:  # each row's share of its cell, and the rest of the cell's mix (its other areas), held while training
        shares = np.concatenate([j['share'] for j in group])
        share_t = torch.tensor(shares, device=device)[:, None, None]
        rest = fit.total_out[own_all] - shares[:, None, None] * np.array(UNTRAINED, np.float32)
        rest_t = torch.tensor(rest[:, need], device=device)
        del rest
    d = torch.tensor(fit.depth[own_all], device=device)
    m = torch.tensor(fit.mu[own_all], device=device)
    ca = torch.tensor(cell_area, device=device)
    tidx = torch.tensor(fit.train_index, device=device)
    n_freq = n_fft // 2 + 1
    theta = {name: value.to(device).clone().requires_grad_()
             for name, value in initial_parameters(k, options.hidden, N_RUNOFF + N_TIME).items()}
    optimizer = torch.optim.Adam([{'params': list(theta.values())}], lr=options.lr)
    need_t = torch.as_tensor(need, device=device)

    def outputs(every_day: bool = False):
        """(cells, days, 2) the outputs on the needed days, or every day."""
        days_x, days_toy = (runoff_inputs(), toy_all) if every_day else (x, toy)
        shared = torch.einsum('tf,kfh->kth', days_toy, theta['w1'][:, N_RUNOFF:]) + theta['b1'][:, None, :]
        parts = []
        for i, xs in enumerate(days_x):
            area = ca[i * CELL_CHUNK:(i + 1) * CELL_CHUNK]
            if low is not None:
                h = torch.tanh(torch.einsum('ctf,cfh->cth', xs, theta['w1'][area][:, :N_RUNOFF].to(low))
                               + shared[area].to(low))
                out = torch.einsum('cth,cho->cto', h, theta['w2'][area].to(low)).float()
                parts.append(out + theta['b2'][area][:, None, :])
                continue
            h = torch.tanh(torch.einsum('ctf,cfh->cth', xs, theta['w1'][area][:, :N_RUNOFF]) + shared[area])
            parts.append(torch.einsum('cth,cho->cto', h, theta['w2'][area]) + theta['b2'][area][:, None, :])
        return torch.cat(parts)

    def corrected():
        """(cells, days) the corrected depths on the needed days, the raw depths on the others."""
        out = outputs()
        if mixed:
            out = rest_t + share_t * out
        return d.index_copy(1, need_t, to_depth(d[:, need_t], m, out, options.bound, options.floor, options.base_cap))

    def area_losses(dep):
        """(areas,) the mean loss of each area's gauges."""
        spectrum = torch.fft.rfft(dep, n=n_fft)
        dr, di = spectrum.real[pc], spectrum.imag[pc]
        qr = torch.zeros(n_inst, n_freq, device=device).index_add_(0, pi, hr * dr - hi * di)
        qi = torch.zeros(n_inst, n_freq, device=device).index_add_(0, pi, hr * di + hi * dr)
        q = torch.fft.irfft(torch.complex(qr, qi), n=n_fft)[:, :n_days][:, tidx] + frozen
        if inst_frac_t is not None:  # a losing gauge sees the flow less its reach's loss
            q = q - torch.minimum(inst_frac_t * q.clamp(min=0), inst_cap_t[:, None])
        per_gauge = gauge_loss(target, q, options.event_weight, threshold)
        total = torch.zeros(k, device=device).index_add_(0, inst_area_t, per_gauge)
        count = torch.zeros(k, device=device).index_add_(0, inst_area_t, torch.ones_like(per_gauge))
        return total / count.clamp(min=1)

    cell_count = torch.bincount(ca, minlength=k).clamp(min=1).float()

    def penalty(dep):
        p = (theta['w2'] ** 2).mean(dim=(1, 2)) + 1e-2 * (theta['w1'] ** 2).mean(dim=(1, 2))
        # how far the corrected depths move from the raw ones, in log ratio, over each area's cells and needed days
        ratio = torch.log(torch.clamp(dep + 0.01 * m[:, None], min=1e-3 * m[:, None]) / (d + 0.01 * m[:, None]))
        return p + options.out_penalty / options.penalty * (
            torch.zeros(k, device=device).index_add_(0, ca, (ratio ** 2)[:, need_t].mean(dim=1)) / cell_count)

    best = torch.full((k,), float('inf'), device=device)
    best_theta = {name: value.detach().clone() for name, value in theta.items()}
    stale = torch.zeros(k, dtype=torch.int64, device=device)
    stopped_at = np.full(k, options.steps)
    for step in range(options.steps):
        optimizer.zero_grad()
        dep = corrected()
        area_loss = area_losses(dep)
        (area_loss + options.penalty * penalty(dep)).sum().backward()
        with torch.no_grad():  # the parameters that gave this loss, before the step moves them
            improved = area_loss.detach() < best * (1 - TOL)
            best = torch.where(improved, area_loss.detach(), best)
            stale = torch.where(improved, torch.zeros_like(stale), stale + 1)
            for name in theta:
                shape = (k,) + (1,) * (theta[name].dim() - 1)
                best_theta[name] = torch.where(improved.view(shape), theta[name].detach(), best_theta[name])
        optimizer.step()
        if (step + 1) % 10 == 0:
            done = (stale >= options.patience).cpu().numpy()
            stopped_at = np.where(done & (stopped_at == options.steps), step + 1, stopped_at)
            if done.all():
                break
    steps_taken.extend(stopped_at.tolist())
    with torch.no_grad():
        for name in theta:
            theta[name].copy_(best_theta[name])
        out = outputs(every_day=True)
        if mixed:
            new = (share_t * out).float().cpu().numpy()
        else:
            new = to_depth(d, m, out, options.bound, options.floor, options.base_cap).cpu().numpy().astype(np.float32)
    result = []
    for i, job in enumerate(group):
        params[job['area']] = {name: theta[name][i].detach().cpu().numpy().copy() for name in theta}
        result.append((job, new[offsets[i]:offsets[i + 1]]))
    return result
