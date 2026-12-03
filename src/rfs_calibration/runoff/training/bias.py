"""
Runoff bias correction of ERA5, trained against gauges through river-route's routing.

The model maps each cell's daily ERA5 runoff depth to a corrected depth, using only runoff and the time of year. The
loss routes the corrected depths to every gauge with the impulse responses of responses.py, river-route's own
routing as a convolution, and scores the daily discharge with the normalized mean error and RMSE. The basin is cut
into incremental areas, the cells draining to each gauge and to no gauge upstream of it, each with its own parameters,
fitted one area at a time from upstream to downstream with every upstream area held fixed, then optionally fine-tuned
all together.

Models, each the same per area:
    seasonal   d' = d exp(s(doy)), s a sum of two harmonics of the day of year: volume and seasonality only
    filter     d' = exp(s(doy)) sum_tau w_tau d(t - tau), w >= 0 summing to one over 0..n_taps-1 days: a learned storage
    mlp        d' = d exp(m(x)) + mu softplus(b(x)), m and b from a small MLP of x: lagged depths and trailing means of
               the cell's runoff over its mean mu, sin and cos of the day of year, and one-hot month
With --sharing global there is one set of parameters for every cell instead, fitted to every gauge at once: the form
that transfers to ungauged cells.

    .venv/bin/python bias.py --name danube-hofkirchen --model filter --run runs/filter
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rfs_calibration.runoff import losses
import torch.nn.functional as F

LAGS = (0, 1, 2, 3, 4, 5, 6, 7)
MEANS = (14, 30, 90)
TRAIN = ('2000-01-01', '2006-01-01')
TEST = ('2006-01-01', '2010-01-01')


# --------------------------------------------------------------------------------------------------------- the basin
class Basin:
    """The daily runoff, gauges, impulse responses, and incremental areas of one prepared basin."""

    def __init__(self, folder: Path, min_area_cells: float, max_area_error: float) -> None:
        npz = np.load(folder / 'basin.npz')
        self.days = pd.DatetimeIndex(npz['days'])
        self.depth = npz['depth'].astype(np.float64)  # (cells, days) m/day
        observed = npz['observed'].T.astype(np.float64)  # (gauges, days)
        gauges = pd.read_parquet(folder / 'gauges.parquet')
        responses = np.load(folder / 'responses.npy')  # (gauges, cells, lags)
        # a gauge whose provider area is far from the area of the river it is paired with is misplaced: left out
        gauges['model_km2'] = responses.sum(axis=(1, 2), dtype=np.float64) * 86400 / 1e6
        error = (gauges['model_km2'] / gauges['provider_area_km2'] - 1).abs()
        keep = (error <= max_area_error).to_numpy() | gauges['provider_area_km2'].isna().to_numpy()
        self.excluded = gauges[~keep]
        self.gauges = gauges[keep].reset_index(drop=True)
        self.observed, self.responses = observed[keep], responses[keep]
        self.cell_xy = npz['cell_xy']
        n_cells, n_gauges = self.depth.shape[0], self.observed.shape[0]
        train = self.mask(*TRAIN)
        self.mu = np.maximum(self.depth[:, train].mean(axis=1), 1e-6)  # each cell's mean training depth

        # each river's area is the innermost gauge watershed holding it: the gauge rows' runs nested in DFS order
        network = pd.read_parquet(folder / 'network.parquet', columns=['riverIndex', 'upstreamCount'])
        upstream = network['upstreamCount'].to_numpy()
        rows = self.gauges['row'].to_numpy()
        area_rows = np.unique(rows)  # gauges on one river share an area
        river_area = np.full(network.shape[0], -1)
        for a in np.argsort(upstream[area_rows])[::-1]:  # largest first, so nested ones overwrite
            river_area[area_rows[a] - upstream[area_rows[a]] : area_rows[a] + 1] = a
        if np.any(river_area < 0):
            raise ValueError('a river drains to no gauge: the outlet must be gauged')
        # each cell belongs to the area taking most of its volume
        indptr, cell, weight = npz['weight_indptr'], npz['weight_cell'], npz['weight']
        volume = np.zeros((n_cells, area_rows.shape[0]))
        np.add.at(volume, (cell, np.repeat(river_area, np.diff(indptr))), weight)
        owner = np.argmax(volume, axis=1)
        cell_km2 = volume.sum(axis=1) / 1e6  # km² of each cell inside the basin
        owned_km2 = np.bincount(owner, weights=cell_km2, minlength=area_rows.shape[0])
        # an area owning less than min_area_cells of a median cell is merged into the area downstream of it, upstream
        # areas first so merged areas add up
        parent = np.array([self._parent(a, area_rows, upstream) for a in range(area_rows.shape[0])])
        merged_into = np.arange(area_rows.shape[0])
        for a in np.argsort(upstream[area_rows]):
            if parent[a] >= 0 and owned_km2[a] < min_area_cells * np.median(cell_km2):
                merged_into[merged_into == a] = parent[a]
                owned_km2[parent[a]] += owned_km2[a]
        for a in np.argsort(upstream[area_rows])[::-1]:  # resolve chains, downstream first
            merged_into[a] = merged_into[merged_into[a]]
        self.cell_owner = merged_into[owner]
        self.fitted = np.isin(np.arange(area_rows.shape[0]), self.cell_owner)
        self.area_rows = area_rows
        self.gauge_area = np.searchsorted(area_rows, rows)
        self.loss_area = merged_into[self.gauge_area]  # the area whose fit each gauge scores
        self.order = [a for a in np.argsort(area_rows) if self.fitted[a]]  # upstream to downstream in DFS order
        self.n_areas = area_rows.shape[0]

    @staticmethod
    def _parent(a: int, area_rows: np.ndarray, upstream: np.ndarray) -> int:
        """The innermost other area whose watershed holds area a's gauge river, or -1 for the outlet's."""
        row = area_rows[a]
        holds = (area_rows - upstream[area_rows] <= row) & (area_rows > row)
        return int(np.flatnonzero(holds)[np.argmin(upstream[area_rows[holds]])]) if holds.any() else -1

    def mask(self, start: str, end: str) -> np.ndarray:
        return np.asarray((self.days >= pd.Timestamp(start)) & (self.days < pd.Timestamp(end)))


# ------------------------------------------------------------------------------------------------------- the features
def doy_harmonics(days: pd.DatetimeIndex, n: int = 2) -> np.ndarray:
    """(days, 2n) sin and cos of k times the angle of the day in the year, k from 1 to n."""
    angle = 2 * np.pi * (days.dayofyear.to_numpy() - 1) / 365.25
    return np.stack([f(k * angle) for k in range(1, n + 1) for f in (np.sin, np.cos)], axis=1)


def lagged(depth: np.ndarray, lag: int) -> np.ndarray:
    """(cells, days) depth lag days before, the first day repeated before the series begins."""
    if lag == 0:
        return depth
    return np.concatenate([np.repeat(depth[:, :1], lag, axis=1), depth[:, :-lag]], axis=1)


def trailing_mean(depth: np.ndarray, window: int) -> np.ndarray:
    padded = np.concatenate([np.repeat(depth[:, :1], window, axis=1), depth], axis=1)
    cumulative = np.cumsum(padded, axis=1)
    return (cumulative[:, window:] - cumulative[:, :-window]) / window


def mlp_features(depth: np.ndarray, mu: np.ndarray, days: pd.DatetimeIndex) -> np.ndarray:
    """(cells, days, features) the runoff-only features of the mlp: log1p of lagged depths and trailing means over the
    cell's mean, sin and cos of the day of year, and one-hot month."""
    scaled = depth / mu[:, None]
    runoff = [lagged(scaled, lag) for lag in LAGS] + [trailing_mean(scaled, w) for w in MEANS]
    runoff = np.log1p(np.stack(runoff, axis=2))
    time_of_year = np.concatenate([doy_harmonics(days, 1), np.eye(12)[days.month.to_numpy() - 1]], axis=1)
    return np.concatenate([runoff, np.broadcast_to(time_of_year, (depth.shape[0], *time_of_year.shape))], axis=2)


# --------------------------------------------------------------------------------------------------------- the models
class Seasonal(torch.nn.Module):
    """d' = d exp(s(doy)), s = a . [1, sin, cos, sin 2, cos 2] for each area."""

    def __init__(self, n_areas: int, basin: Basin) -> None:
        super().__init__()
        self.a = torch.nn.Parameter(torch.zeros(n_areas, 5, dtype=torch.float64))
        self.basis = torch.tensor(np.concatenate([np.ones((len(basin.days), 1)), doy_harmonics(basin.days)], axis=1))
        self.depth = torch.tensor(basin.depth)

    def log_scale(self, owner: torch.Tensor) -> torch.Tensor:
        return self.a[owner] @ self.basis.T  # (cells, days)

    def forward(self, owner: torch.Tensor) -> torch.Tensor:
        return self.depth * torch.exp(self.log_scale(owner))

    def penalty(self, owner: torch.Tensor) -> torch.Tensor:
        return (self.a[owner] ** 2).mean()


class Filter(Seasonal):
    """d' = exp(s(doy)) sum_tau w_tau d(t - tau), w = softmax(theta) over n_taps days for each area."""

    def __init__(self, n_areas: int, basin: Basin, n_taps: int) -> None:
        super().__init__(n_areas, basin)
        start = np.full(n_taps, 0.0)
        start[0] = np.log(0.98 * (n_taps - 1) / 0.02)  # 98% of the weight on the same day
        self.theta = torch.nn.Parameter(torch.tensor(np.tile(start, (n_areas, 1))))
        self.lags = torch.tensor(np.stack([lagged(basin.depth, lag) for lag in range(n_taps)], axis=1))  # (c, taps, t)

    def weights(self, owner: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.theta[owner], dim=1)

    def forward(self, owner: torch.Tensor) -> torch.Tensor:
        filtered = torch.einsum('ckt,ck->ct', self.lags, self.weights(owner))
        return filtered * torch.exp(self.log_scale(owner))


class MLP(torch.nn.Module):
    """d' = d exp(m(x)) + mu softplus(b(x)), [m, b] = W2 tanh(W1 x + b1) + b2, a small network for each area."""

    def __init__(self, n_areas: int, basin: Basin, hidden: int) -> None:
        super().__init__()
        x = mlp_features(basin.depth, basin.mu, basin.days)
        self.x = torch.tensor(x)
        n = x.shape[2]
        generator = torch.Generator().manual_seed(0)
        self.w1 = torch.nn.Parameter(torch.randn(n_areas, n, hidden, generator=generator, dtype=torch.float64) / np.sqrt(n))
        self.b1 = torch.nn.Parameter(torch.zeros(n_areas, hidden, dtype=torch.float64))
        self.w2 = torch.nn.Parameter(torch.zeros(n_areas, hidden, 2, dtype=torch.float64))  # starts at no correction
        self.b2 = torch.nn.Parameter(torch.tensor([[0.0, -6.0]] * n_areas, dtype=torch.float64))
        self.depth = torch.tensor(basin.depth)
        self.mu = torch.tensor(basin.mu)

    def forward(self, owner: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(torch.einsum('ctf,cfh->cth', self.x, self.w1[owner]) + self.b1[owner][:, None, :])
        out = torch.einsum('cth,cho->cto', h, self.w2[owner]) + self.b2[owner][:, None, :]
        return self.depth * torch.exp(out[..., 0]) + self.mu[:, None] * F.softplus(out[..., 1])

    def penalty(self, owner: torch.Tensor) -> torch.Tensor:
        return (self.w2[owner] ** 2).mean() + (self.w1[owner] ** 2).mean() * 1e-2


# ----------------------------------------------------------------------------------------------------------- routing
class Router:
    """Daily mean discharge at gauges from daily cell depths: the FFT convolution with river-route's responses."""

    def __init__(self, basin: Basin) -> None:
        self.n = basin.depth.shape[1] + basin.responses.shape[2]
        self.spectra = torch.fft.rfft(torch.tensor(basin.responses, dtype=torch.float64), n=self.n)  # (g, c, f)
        self.n_days = basin.depth.shape[1]

    def __call__(self, depth: torch.Tensor, gauges: np.ndarray | slice = slice(None)) -> torch.Tensor:
        spectra = torch.einsum('gcf,cf->gf', self.spectra[gauges], torch.fft.rfft(depth, n=self.n))
        return torch.fft.irfft(spectra, n=self.n)[:, : self.n_days]


def soft_f1(simulated: torch.Tensor, observed: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """(gauges,) a smooth F1 of the days above each gauge's threshold: rfs_calibration.runoff.losses.soft_f1, which works on
    tensors. An observed day is an event or not, a simulated day sigmoid((q - threshold) / (0.1 threshold)), so that a
    flow 10% above the threshold counts 0.73 of an event and the score has a gradient. Gauges with no observed event
    score 1 (no term)."""
    return losses.soft_f1(observed, simulated, threshold)

def gauge_losses(simulated: torch.Tensor, observed: torch.Tensor, kge_weight: float,
                 nse_weight: float = 0.0, compressed: bool = False, event_weight: float = 0.0,
                 threshold: torch.Tensor | None = None) -> torch.Tensor:
    """(gauges,) |ME| + RMSE, each over the gauge's observed mean, plus kge_weight (1 - KGE) and nse_weight (1 - NSE),
    over finite days, plus event_weight (1 - soft F1) of the days above each gauge's threshold: rfs_calibration.runoff.losses.Loss.
    With compressed, each term x is log(1 + x), so that a gauge no correction can fit (1 - KGE in the thousands) does
    not outweigh the rest of its area: a term's pull falls as 1 / (1 + x)."""
    loss = losses.Loss(kge=kge_weight, nse=nse_weight, compressed=compressed,
                       events=event_weight if threshold is not None else 0.0)
    return loss(observed, simulated, threshold)

def marked_losses(simulated: torch.Tensor, observed: torch.Tensor, kge_weight: float, mode: str) -> torch.Tensor:
    """(gauges,) the loss of gauges on a losing river, whose observed flow is less than the natural flow:
    'lower': the observed flow is a lower bound, so only too little water is penalized (|ME| and RMSE on the shortfall,
    and the KGE's volume term only below 1), with timing and variability fitted as usual;
    'shape': timing and variability only (the KGE's r and γ terms), no volume at all. From rfs_calibration.runoff.losses."""
    if mode == 'shape':
        loss = kge_weight * losses.shape_loss(observed, simulated)
    else:
        loss = losses.lower_bound_loss(observed, simulated, kge_weight)
    return torch.where(torch.isfinite(loss), loss, torch.zeros_like(loss))

def gauge_betas(simulated: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """(gauges,) simulated over observed mean flow over finite observed days; 1 where a gauge has no flow observed."""
    valid = torch.isfinite(observed)
    n = valid.sum(dim=1).clamp(min=1)
    mean_o = torch.where(valid, observed, 0.0).sum(1) / n
    mean_s = torch.where(valid, simulated, 0.0).sum(1) / n
    return torch.where(mean_o > 1e-12, mean_s / mean_o.clamp(min=1e-12), torch.ones_like(mean_o))


# ----------------------------------------------------------------------------------------------------------- scoring
def scores(observed: np.ndarray, simulated: np.ndarray) -> pd.DataFrame:
    rows = []
    for o, s in zip(observed, simulated):
        k = np.isfinite(o) & np.isfinite(s)
        o, s = o[k], s[k]
        r = np.corrcoef(o, s)[0, 1]
        beta, gamma = s.mean() / o.mean(), (s.std() / s.mean()) / (o.std() / o.mean())
        rows.append({
            'kge': 1 - np.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2),
            'r': r, 'beta': beta, 'gamma': gamma,
            'nse': 1 - ((s - o) ** 2).mean() / o.var(),
            'me_n': (s.mean() - o.mean()) / o.mean(),
            'rmse_n': np.sqrt(((s - o) ** 2).mean()) / o.mean(),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------- training
def build(args: argparse.Namespace, basin: Basin, n_areas: int) -> torch.nn.Module:
    if args.model == 'seasonal':
        return Seasonal(n_areas, basin)
    if args.model == 'filter':
        return Filter(n_areas, basin, args.taps)
    return MLP(n_areas, basin, args.hidden)


def fit(model, owner, router, observed, gauges, train, steps, lr, penalty, kge_weight, area_mask=None, log=None):
    """Adam on the gauges' mean loss over the training days; with area_mask only those areas' parameters move."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(steps):
        optimizer.zero_grad()
        simulated = router(model(owner), gauges)[:, train]
        loss = gauge_losses(simulated, observed[gauges][:, train], kge_weight).mean()
        total = loss + penalty * model.penalty(owner)
        total.backward()
        if area_mask is not None:
            for p in model.parameters():
                if p.grad is not None and p.shape[0] == area_mask.shape[0]:
                    p.grad[~area_mask] = 0
        optimizer.step()
        if log is not None and (step % max(1, steps // 4) == 0 or step == steps - 1):
            log(f'    step {step:4d} loss {loss.item():.4f}')
    return loss.item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--name', default='danube-hofkirchen')
    parser.add_argument('--model', choices=('seasonal', 'filter', 'mlp'), required=True)
    parser.add_argument('--sharing', choices=('area', 'global'), default='area')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--taps', type=int, default=60)
    parser.add_argument('--hidden', type=int, default=16)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--lr', type=float, default=0.03)
    parser.add_argument('--penalty', type=float, default=1e-3)
    parser.add_argument('--kge-weight', type=float, default=0.0)
    parser.add_argument('--joint-steps', type=int, default=0, help='steps of fine-tuning every area together')
    parser.add_argument('--min-area-cells', type=float, default=0.5)
    parser.add_argument('--max-area-error', type=float, default=0.5, help="of a gauge's river area to its provider area")
    parser.add_argument('--threads', type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.run.mkdir(parents=True, exist_ok=True)
    log_file = (args.run / 'log.txt').open('w')

    def log(message: str) -> None:
        print(message, flush=True)
        log_file.write(message + '\n')

    started = time.perf_counter()
    basin = Basin(Path('data') / args.name, args.min_area_cells, args.max_area_error)
    router = Router(basin)
    observed = torch.tensor(basin.observed)
    train, test = basin.mask(*TRAIN), basin.mask(*TEST)
    all_gauges = np.arange(observed.shape[0])
    log(f'{basin.depth.shape[0]} cells, {observed.shape[0]} gauges, {len(basin.order)} fitted areas of '
        f'{basin.n_areas}; model {args.model}, sharing {args.sharing}')
    for _, g in basin.excluded.iterrows():
        log(f'excluded {g.station_name.title()}: river area {g.model_km2:.0f} km², provider area {g.provider_area_km2:.0f}')

    if args.sharing == 'global':
        model = build(args, basin, 1)
        owner = torch.zeros(basin.depth.shape[0], dtype=torch.long)
        fit(model, owner, router, observed, all_gauges, train, args.steps, args.lr, args.penalty, args.kge_weight,
            log=log)
    else:
        model = build(args, basin, basin.n_areas)
        owner = torch.tensor(basin.cell_owner)
        for a in basin.order:
            gauges = np.flatnonzero(basin.loss_area == a)
            mask = torch.zeros(basin.n_areas, dtype=torch.bool)
            mask[a] = True
            names = ', '.join(basin.gauges['station_name'].iloc[gauges].str.title())
            log(f'area {a}: {int((basin.cell_owner == a).sum())} cells, gauges {names}')
            fit(model, owner, router, observed, gauges, train, args.steps, args.lr, args.penalty, args.kge_weight,
                mask, log)
        if args.joint_steps:
            log('joint fine-tuning of every area')
            fit(model, owner, router, observed, all_gauges, train, args.joint_steps, args.lr / 3, args.penalty,
                args.kge_weight, log=log)

    with torch.no_grad():
        corrected = model(owner).numpy()
        simulated = router(torch.tensor(corrected)).numpy()
        raw = router(torch.tensor(basin.depth)).numpy()
    table = []
    for period, mask in (('train', train), ('test', test)):
        for label, sim in (('era5', raw), ('corrected', simulated)):
            s = scores(basin.observed[:, mask], sim[:, mask])
            s.insert(0, 'gid', basin.gauges['gid'].to_numpy())
            s.insert(1, 'period', period)
            s.insert(2, 'runoff', label)
            table.append(s)
    table = pd.concat(table, ignore_index=True)
    table.to_parquet(args.run / 'scores.parquet')
    summary = table.groupby(['period', 'runoff'], sort=False).median(numeric_only=True)
    log(summary.round(3).to_string())
    volume = corrected[:, train].sum() / basin.depth[:, train].sum()
    log(f'basin runoff volume corrected / ERA5 over training: {volume:.3f}; {time.perf_counter() - started:.0f} s')

    torch.save(model.state_dict(), args.run / 'model.pt')
    np.save(args.run / 'corrected_depth.npy', corrected.astype(np.float32))
    np.save(args.run / 'simulated.npy', simulated.astype(np.float32))
    (args.run / 'args.json').write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
    np.savez(args.run / 'areas.npz', cell_owner=basin.cell_owner, mu=basin.mu, area_rows=basin.area_rows,
             loss_area=basin.loss_area, fitted=basin.fitted)


if __name__ == '__main__':
    main()
