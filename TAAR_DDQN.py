"""Small CPU example of masked Double DQN with prioritized experience replay."""
import itertools
import math
import random
from copy import deepcopy

import torch
from torch import nn

SIZE = (7, 5, 3)
START, WAYPOINT, GOAL = (0, 2, 0), (3, 2, 0), (6, 2, 2)
BASE = frozenset({(5, 2, 0), (5, 2, 1)})
UPDATED = BASE | {(2, 2, 0)}
MOVES = [v for v in itertools.product((-1, 0, 1), repeat=3) if any(v)]
LIMIT = 24


def add(p, v):
    return tuple(x + dx for x, dx in zip(p, v))


def observe(p, visited, obstacles):
    """20 task features and 26 local occupancy flags, with destination checks."""
    def blocked(q):
        return q in obstacles or any(x < 0 or x >= n for x, n in zip(q, SIZE))

    target = GOAL if visited else WAYPOINT
    delta = [a - b for a, b in zip(target, p)]
    distance = math.dist(target, p)
    ground = p[2] == 0
    cardinal = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    fraction = sum(blocked(add(p, v)) for v in cardinal) / 4 if ground else 0
    scale = [n - 1 for n in SIZE]
    features = [x / n for q in (p, target) for x, n in zip(q, scale)]
    features += [x / (distance + 1e-9) for x in delta]
    features += [distance / math.hypot(*scale), sum(map(abs, delta)) / sum(scale),
                 visited, ground, fraction]
    features += [x == 0 for x in delta]
    axis = max(range(3), key=lambda i: abs(delta[i]))
    features += [i == axis for i in range(3)]
    occupied = [blocked(add(p, v)) for v in MOVES]
    return torch.tensor(features + occupied, dtype=torch.float32)


def feasible_q(net, x):
    return net(x).masked_fill(x[..., 20:].bool(), -torch.inf)


class Replay:
    """Small proportional replay buffer with importance sampling."""
    def __init__(self, capacity=2048):
        self.rows = []
        self.priority = torch.zeros(capacity)
        self.cursor = 0

    def push(self, row):
        if len(self.rows) < len(self.priority):
            self.rows.append(row)
        else:
            self.rows[self.cursor] = row
        self.priority[self.cursor] = self.priority.max().clamp_min(1)
        self.cursor = (self.cursor + 1) % len(self.priority)

    def update(self, online, target, optimizer, beta):
        prob = self.priority[:len(self.rows)].pow(0.6)
        prob /= prob.sum()
        idx = torch.multinomial(prob, 32, replacement=True)
        states, actions, rewards, following, done = zip(*(self.rows[i] for i in idx.tolist()))
        q = online(torch.stack(states))[torch.arange(len(idx)), list(actions)]
        with torch.no_grad():
            x = torch.stack(following)
            # Double DQN selects with the online network and evaluates with the target.
            chosen = feasible_q(online, x).argmax(1, keepdim=True)
            future = target(x).gather(1, chosen).squeeze(1)
            terminal = torch.tensor(done) | x[:, 20:].bool().all(1)
            y = torch.tensor(rewards) + 0.95 * future.masked_fill(terminal, 0)
            weights = (len(prob) * prob[idx]).pow(-beta)
        td = y - q
        loss = ((weights / weights.max()) * td.square()).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        self.priority[idx] = td.detach().abs() + 1e-5
        with torch.no_grad():
            for dst, src in zip(target.parameters(), online.parameters()):
                dst.lerp_(src, 0.03)


def train(episodes=140):
    random.seed(10)
    torch.manual_seed(10)
    torch.set_num_threads(1)
    online = nn.Sequential(nn.Linear(46, 64), nn.ReLU(), nn.Linear(64, 64),
                           nn.ReLU(), nn.Linear(64, len(MOVES)))
    target = deepcopy(online)
    optimizer = torch.optim.Adam(online.parameters(), lr=0.002)
    memory = Replay()
    for ep in range(episodes):
        obstacles = BASE if ep % 2 == 0 else UPDATED
        p, visited = START, False
        state = observe(p, visited, obstacles)
        for _ in range(LIMIT):
            valid = (state[20:] == 0).nonzero().flatten().tolist()
            if not valid:
                break
            if random.random() < max(0.05, 0.85 - ep / episodes):
                action = random.choice(valid)
            else:
                with torch.no_grad():
                    action = feasible_q(online, state).argmax().item()
            q = add(p, MOVES[action])
            goal = GOAL if visited else WAYPOINT
            # Simplified shaping for this toy task only.
            reward = 2 * (math.dist(p, goal) - math.dist(q, goal)) - math.dist(p, q)
            if not visited and q[2] > 0:
                reward -= 3
            if q == goal:
                reward += 5
            visited = visited or q == WAYPOINT
            done = visited and q == GOAL
            following = observe(q, visited, obstacles)
            memory.push((state, action, reward, following, done))
            if len(memory.rows) >= 64:
                memory.update(online, target, optimizer, 0.4 + 0.6 * ep / (episodes - 1))
            p, state = q, following
            if done:
                break
    return online.eval()


@torch.no_grad()
def plan(net, start, visited, obstacles):
    path = [start]
    for _ in range(LIMIT):
        p = path[-1]
        if visited and p == GOAL:
            return path
        state = observe(p, visited, obstacles)
        if state[20:].bool().all():
            break
        q = add(p, MOVES[feasible_q(net, state).argmax().item()])
        path.append(q)
        visited = visited or q == WAYPOINT
    if visited and path[-1] == GOAL:
        return path
    raise RuntimeError("Policy did not finish within the step limit.")


def main():
    net = train()
    nominal = plan(net, START, False, BASE)
    print("Initial path:", nominal)
    if nominal[1] in UPDATED or not UPDATED.intersection(nominal[2:]):
        raise RuntimeError("The policy did not produce the intended obstacle encounter.")
    # Execute one move, receive a new occupancy map, then replan from the actual pose.
    prefix = nominal[:2]
    calls, budget = 0, 1
    if UPDATED != BASE and calls < budget:
        calls += 1
        remaining = plan(net, prefix[-1], WAYPOINT in prefix, UPDATED)
        executed = prefix + remaining[1:]
    else:
        executed = nominal
    print("Executed path:", executed)
    print("Replanning calls:", calls)
    if not (calls == 1 and executed[-1] == GOAL and WAYPOINT in executed and
            all(q not in UPDATED for q in executed) and
            all(any(add(p, v) == q for v in MOVES) for p, q in zip(executed, executed[1:]))):
        raise RuntimeError("Path validation failed.")
    print("Success: waypoint visited and aerial goal reached.")


if __name__ == "__main__":
    main()
