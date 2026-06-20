"""Profile MCTS throughput to find the exact bottlenecks."""
import cProfile
import pstats
import io
import time
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "../sts_env/src")

from sts_env.combat.engine import Combat
from sts_env.combat.encounters import cultist
from sts_env.combat.player_state import PlayerState
from sts_agent.battle.mcts import MCTSPlanner


def make_combat():
    return cultist(0, PlayerState.ironclad_starter())


def bench_baseline():
    """Time a single full act() call."""
    combat = make_combat()
    planner = MCTSPlanner(simulations=500, seed=42)

    # Warm up
    planner.act(combat)

    # Time 3 runs
    times = []
    for i in range(3):
        c2 = make_combat()
        t0 = time.perf_counter()
        planner.act(c2)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    avg = sum(times) / len(times)
    print(f"\nBaseline: 500 sims took {avg:.3f}s avg ({500/avg:.0f} sims/sec)")
    return avg


def profile_act():
    """cProfile a single act() call."""
    combat = make_combat()
    planner = MCTSPlanner(simulations=500, seed=42)

    pr = cProfile.Profile()
    pr.enable()
    planner.act(combat)
    pr.disable()

    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
    ps.print_stats(40)
    print(s.getvalue())

    # Also show by tottime (self time)
    s2 = io.StringIO()
    ps2 = pstats.Stats(pr, stream=s2).sort_stats("tottime")
    ps2.print_stats(40)
    print("\n--- BY SELF TIME ---")
    print(s2.getvalue())


def profile_clone():
    """Profile just clone() and observe()."""
    combat = make_combat()

    # Time clone
    N = 5000
    t0 = time.perf_counter()
    for _ in range(N):
        combat.clone()
    t1 = time.perf_counter()
    print(f"clone(): {(t1-t0)/N*1e6:.1f} us/call, {N/(t1-t0):.0f} calls/sec")

    # Time observe
    t0 = time.perf_counter()
    for _ in range(N):
        combat.observe()
    t1 = time.perf_counter()
    print(f"observe(): {(t1-t0)/N*1e6:.1f} us/call, {N/(t1-t0):.0f} calls/sec")

    # Time _is_done
    t0 = time.perf_counter()
    for _ in range(N):
        combat._is_done()
    t1 = time.perf_counter()
    print(f"_is_done(): {(t1-t0)/N*1e6:.1f} us/call, {N/(t1-t0):.0f} calls/sec")

    # Time valid_actions
    t0 = time.perf_counter()
    for _ in range(N):
        combat.valid_actions()
    t1 = time.perf_counter()
    print(f"valid_actions(): {(t1-t0)/N*1e6:.1f} us/call, {N/(t1-t0):.0f} calls/sec")

    # Time a single step (including clone + step)
    actions = combat.valid_actions()
    t0 = time.perf_counter()
    for _ in range(N):
        c = combat.clone()
        c.step(actions[0])
    t1 = time.perf_counter()
    print(f"clone()+step(): {(t1-t0)/N*1e6:.1f} us/call")


if __name__ == "__main__":
    print("=== Profiling clone/observe/step ===")
    profile_clone()

    print("\n=== Baseline timing ===")
    bench_baseline()

    print("\n=== cProfile act() ===")
    profile_act()
