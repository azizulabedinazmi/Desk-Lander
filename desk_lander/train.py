"""python -m desk_lander.train --seed 1 --minutes 15 --out work/ai/1.npz

Teaches the AI pilot by trial and error (PPO). Thousands of rockets fly at once. Commands that turned out better than
expected become more likely, worse ones less likely. It is told how good a landing was, never how to land.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from numba import njit, prange
from torch import nn

from .ai import HOLD, Pilot, commands, observe
from .flight import ARM, DT, INERTIA, SPREAD, START, TIME_LIMIT, Settings, fly, random_starts

STEPS = int(TIME_LIMIT / DT) + 1
FLYING, TOUCHED, TIMED_OUT = 0, 1, 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKS = [{}, {"wind": 1.5}, {"wind": 2}, {"wind": 3}, {"wind": 4}, {"gravity": 1.6}, {"gravity": 3.7}, {"gravity": 18}]


@njit(parallel=True)
def advance(state, thrust, nozzle, knots, step, gravity, own, status):
    """Fly every rocket for HOLD steps, exactly as flight.fly does. Stops a rocket at the ground."""
    for i in prange(len(state)):
        x, y, vx, vy, tilt, spin = state[i]
        own[i], status[i] = 0.0, FLYING
        for _ in range(HOLD):
            if not y - ARM * np.cos(tilt) > 0:
                status[i] = TOUCHED
                break
            if step[i] >= STEPS - 1:
                status[i] = TIMED_OUT
                break
            at = step[i] * DT
            low = int(at)
            wind = knots[i, low] * (1 - (at - low)) + knots[i, low + 1] * (at - low)
            push = tilt + nozzle[i]
            across, up = thrust[i] * np.sin(push), thrust[i] * np.cos(push) - gravity[i]
            turn = -ARM * thrust[i] * np.sin(nozzle[i]) / INERTIA
            own[i] += DT * across
            x, y, tilt = x + DT * vx, y + DT * vy, tilt + DT * spin
            vx, vy, spin = vx + DT * (across + wind), vy + DT * up, spin + DT * turn
            step[i] += 1
        if status[i] == FLYING and not y - ARM * np.cos(tilt) > 0:
            status[i] = TOUCHED
        state[i, 0], state[i, 1], state[i, 2], state[i, 3], state[i, 4], state[i, 5] = x, y, vx, vy, tilt, spin


class Flights:
    """Many rockets, each with its own gravity, wind and start. One that ends is replaced by a new one."""

    def __init__(self, count: int, seed: int):
        self.rng, self.count, self.world = np.random.default_rng(seed), count, Settings()
        self.state, self.knots = np.zeros((count, 6)), np.zeros((count, int(TIME_LIMIT) + 2))
        self.step, self.gravity = np.zeros(count, np.int64), np.zeros(count)
        self.wind, self.before, self.last = np.zeros(count), np.zeros(count), np.zeros((count, 2))
        self.own, self.status = np.zeros(count), np.zeros(count, np.int64)
        self.ease, self.hard = 1.0, 0.0  # share of easy starts, and how much wind and odd gravity
        self.finished, self.fence, self.hurry = 0, True, 0.03
        self.replace(np.arange(count))

    def replace(self, who: np.ndarray) -> None:
        rng, n = self.rng, len(who)
        feet = START + rng.normal(0, 1, (n, 6)) * SPREAD
        easy = rng.random(n) < self.ease  # start part of the way down, and more upright
        part = np.where(easy, rng.uniform(0.02, 1, n), 1.0)
        feet[:, [0, 2, 4, 5]] *= part[:, None]
        feet[:, 1] *= part
        feet[:, 3] *= np.where(easy, np.sqrt(part) * rng.uniform(0.2, 1.2, n), 1.0)
        self.state[who] = feet
        self.state[who, 0] += ARM * np.sin(feet[:, 4])
        self.state[who, 1] += ARM * np.cos(feet[:, 4])
        windy = rng.random(n) < 0.6
        self.gravity[who] = np.where(
            windy, 9.81, 9.81 * (np.exp(rng.uniform(np.log(1.5), np.log(19), n)) / 9.81) ** self.hard
        )
        strength = self.hard * np.where(windy, rng.uniform(0, 4, n), 0.0)
        self.knots[who] = rng.normal(0, 1, (n, self.knots.shape[1])) * strength[:, None]
        self.step[who], self.wind[who], self.before[who], self.last[who] = 0, 0, 0, 0

    def see(self) -> np.ndarray:
        return observe(self.state, self.gravity, self.wind, self.before, self.last)

    def worth(self) -> np.ndarray:
        """Hints on the way down: over the target, slow and upright is a better place to be."""
        speed = np.hypot(self.state[:, 2], self.state[:, 3])
        return -(np.abs(self.state[:, 0]) / 30 + speed / 12 + np.abs(self.state[:, 4]) / 0.4)

    def act(self, action: np.ndarray, discount: float) -> tuple[np.ndarray, np.ndarray]:
        """Fly one decision. Returns the reward and which flights ended."""
        before, action = self.worth(), np.clip(action, -3, 3)
        speed = self.state[:, 2].copy()
        thrust, nozzle = commands(action, self.gravity, self.world)
        advance(self.state, thrust, nozzle, self.knots, self.step, self.gravity, self.own, self.status)
        self.before, self.wind = self.wind, (self.state[:, 2] - speed - self.own) / (HOLD * DT)
        self.last = action
        if self.fence:  # a rocket that leaves the area is lost
            lost = (np.abs(self.state[:, 0]) > 250) | (self.state[:, 1] > 450) | (np.abs(self.state[:, 4]) > 1.5)
            self.status[lost & (self.status == FLYING)] = TIMED_OUT
        done = self.status != FLYING
        reward = np.where(done, 0, discount * self.worth()) - before - self.hurry
        if done.any():
            s, who = self.state[done], np.flatnonzero(done)
            off = np.abs(s[:, 0] - ARM * np.sin(s[:, 4]))
            lean, fast = np.abs(np.degrees(s[:, 4])), np.hypot(s[:, 2], s[:, 3])
            landed = (off < 10) & (lean < 5) & (fast < 3)
            # Every bit closer, straighter and slower scores a bit more, however bad the crash
            score = 12 * landed - np.minimum(off / 10, 10) - np.minimum(lean / 6, 10) - np.minimum(fast / 3, 25)
            reward[done] += np.where(self.status[done] == TOUCHED, score, -45)
            self.finished += len(who)
            self.replace(who)
        return reward, done


class Brain(nn.Module):
    """The pilot, and a judge that guesses how well a flight will go. Only the pilot is kept."""

    def __init__(self, seen: int, size: int = 64):
        super().__init__()
        self.pilot = nn.Sequential(
            nn.Linear(seen, size), nn.Tanh(), nn.Linear(size, size), nn.Tanh(), nn.Linear(size, 2)
        )
        self.judge = nn.Sequential(nn.Linear(seen, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
        self.spread = nn.Parameter(torch.full((2,), -0.7))  # how much it experiments
        with torch.no_grad():
            self.pilot[-1].weight *= 0.01
            self.pilot[-1].bias *= 0

    def weights(self) -> dict:
        layers = [m for m in self.pilot if isinstance(m, nn.Linear)]
        w = {f"w{i}": m.weight.detach().cpu().numpy().T.astype("f4").copy() for i, m in enumerate(layers)}
        return w | {f"b{i}": m.bias.detach().cpu().numpy().astype("f4").copy() for i, m in enumerate(layers)}


def check(weights: dict, count: int = 200, seed: int = 2000) -> list[float]:
    """Landing rates in the real simulator, on validation flights."""
    rates = []
    for kind in CHECKS:
        s = Settings(**kind)
        flights = fly(lambda a, b: Pilot(a, b, weights), random_starts(s, count, seed), s, seed + 1)
        rates.append(100 * float(np.mean([f.landed for f in flights])))
    return rates


def train(
    seed: int,
    minutes: float,
    out: Path,
    rockets: int = 4096,
    length: int = 64,
    discount: float = 0.999,
    hurry: float = 0.03,
) -> None:
    torch.manual_seed(seed)
    flights, trust = Flights(rockets, seed), 0.95
    flights.hurry = hurry  # what each decision in the air costs, so it doesn't dawdle
    put = lambda a: torch.as_tensor(np.asarray(a, "f4"), device=DEVICE)
    seen = put(flights.see())
    brain = Brain(seen.shape[1]).to(DEVICE)
    rate = 1e-3
    optimiser = torch.optim.Adam(brain.parameters(), lr=rate)
    started, last_check, best, decisions, rounds = time.time(), time.time(), -1.0, 0, 0
    out.parent.mkdir(parents=True, exist_ok=True)
    while (used := (time.time() - started) / 60 / minutes) < 1:
        # Easy starts in calm air first, then more and more of the real thing
        flights.ease, flights.hard = max(0.15, 1 - used / 0.35), min(1.0, max(0.0, (used - 0.08) / 0.25))
        O, A, L, R, D, V = [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(length):
                chance = torch.distributions.Normal(brain.pilot(seen), brain.spread.exp())
                action = chance.sample()
                O.append(seen)
                A.append(action)
                L.append(chance.log_prob(action).sum(1))
                V.append(brain.judge(seen)[:, 0])
                reward, done = flights.act(action.cpu().numpy().astype(float), discount)
                R.append(put(reward * 0.1))
                D.append(put(done))
                seen = put(flights.see())
            # How much better each decision did than the judge expected
            ahead, better, surprise = brain.judge(seen)[:, 0], [], torch.zeros(rockets, device=DEVICE)
            for r, d, v in zip(reversed(R), reversed(D), reversed(V)):
                surprise = r + discount * (1 - d) * ahead - v + discount * trust * (1 - d) * surprise
                better.append(surprise)
                ahead = v
            better = torch.stack(better[::-1]).flatten()
        O, A, L, V = torch.cat(O), torch.cat(A), torch.cat(L), torch.cat(V)
        target = better + V
        better = (better - better.mean()) / (better.std() + 1e-8)
        moved = []
        for _ in range(4):
            for part in torch.randperm(len(O), device=DEVICE).split(16384):
                chance = torch.distributions.Normal(brain.pilot(O[part]), brain.spread.exp())
                log = chance.log_prob(A[part]).sum(1) - L[part]
                ratio = log.exp()
                gain = torch.minimum(ratio * better[part], ratio.clamp(0.8, 1.2) * better[part]).mean()
                miss = (brain.judge(O[part])[:, 0] - target[part]).pow(2).mean()
                loss = -gain + 0.5 * miss - 0.003 * brain.spread.sum()
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(brain.parameters(), 0.5)
                optimiser.step()
                moved.append((ratio - 1 - log).mean().detach())
        # Take smaller steps when the pilot is changing too fast, and near the end
        change = float(torch.stack(moved).mean())
        rate = float(np.clip(rate * (0.67 if change > 0.02 else 1.5 if change < 0.007 else 1), 1e-5, 2e-3))
        for g in optimiser.param_groups:
            g["lr"] = rate * min(1.0, 4 * (1 - used) + 0.05)
        decisions, rounds = decisions + len(O), rounds + 1
        if time.time() - last_check > max(20, minutes * 60 / 25) or used > 0.995:
            last_check = time.time()
            weights = brain.weights()
            rates = check(weights)
            if np.mean(rates) > best:
                best = float(np.mean(rates))
                np.savez(out, **weights)
            print(
                f"{used:4.0%} {flights.finished / 1e6:.2f}M flights {decisions / 1e6:.0f}M decisions "
                f"spread {brain.spread.exp().mean().item():.2f} | "
                + " ".join(f"{r:.0f}" for r in rates)
                + f" | mean {np.mean(rates):.1f} best {best:.1f}",
                flush=True,
            )
    print(f"done: {flights.finished} flights, {decisions} decisions, best validation {best:.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--minutes", type=float, default=15)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("work/ai/1.npz"))
    p.add_argument("--discount", type=float, default=0.999)
    p.add_argument("--hurry", type=float, default=0.03)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    import numba

    numba.set_num_threads(a.threads)
    train(a.seed, a.minutes, a.out, discount=a.discount, hurry=a.hurry)
