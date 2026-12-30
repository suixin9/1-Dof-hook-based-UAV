from dataclasses import dataclass

import numpy as np


RETENTION_STATE_FEATURES = (
    "entry_vn",
    "entry_vt",
    "entry_beta",
    "entry_dbeta",
)
RETENTION_STATE_LABELS = (
    r"$v_{n,G}$",
    r"$v_{t,G}$",
    r"$\beta_G$",
    r"$\dot\beta_G$",
)


@dataclass(frozen=True)
class LockEntryState4D:
    vn: float
    vt: float
    beta: float
    dbeta: float

    def as_array(self):
        return np.array([self.vn, self.vt, self.beta, self.dbeta], dtype=float)

    @classmethod
    def from_mapping(cls, values, require_finite=True):
        state = cls(*(float(values[key]) for key in RETENTION_STATE_FEATURES))
        if require_finite and not np.isfinite(state.as_array()).all():
            raise ValueError(f"Non-finite lock-entry state: {state}")
        return state


@dataclass(frozen=True)
class HookTerminalCommand:
    dp_z: float
    vn: float
    vt: float

    def as_array(self):
        return np.array([self.dp_z, self.vn, self.vt], dtype=float)


class PortableRetentionScorer:
    """Pure-NumPy random-forest inference for an uncalibrated retention score."""

    def __init__(self, trees, metadata=None):
        self.trees = tuple(trees)
        self.metadata = {} if metadata is None else dict(metadata)
        if not self.trees:
            raise ValueError("At least one decision tree is required")

    @classmethod
    def from_sklearn(cls, forest, metadata=None):
        classes = np.asarray(forest.classes_)
        positive = np.flatnonzero(classes == 1)
        if positive.size != 1:
            raise ValueError(f"Expected binary classes containing 1, got {classes}")
        positive_index = int(positive[0])
        trees = []
        for estimator in forest.estimators_:
            tree = estimator.tree_
            counts = np.asarray(tree.value[:, 0, :], dtype=float)
            totals = np.sum(counts, axis=1)
            positive_score = np.divide(
                counts[:, positive_index],
                totals,
                out=np.zeros_like(totals),
                where=totals > 0.0,
            )
            trees.append({
                "children_left": np.asarray(tree.children_left, dtype=np.int32),
                "children_right": np.asarray(tree.children_right, dtype=np.int32),
                "feature": np.asarray(tree.feature, dtype=np.int16),
                "threshold": np.asarray(tree.threshold, dtype=float),
                "positive_score": positive_score,
            })
        return cls(trees, metadata=metadata)

    @staticmethod
    def _tree_scores(tree, states):
        scores = np.empty(len(states), dtype=float)
        for row_index, state in enumerate(states):
            node = 0
            while tree["children_left"][node] != tree["children_right"][node]:
                feature = int(tree["feature"][node])
                if state[feature] <= tree["threshold"][node]:
                    node = int(tree["children_left"][node])
                else:
                    node = int(tree["children_right"][node])
            scores[row_index] = tree["positive_score"][node]
        return scores

    def score_states(self, states):
        states = np.asarray(states, dtype=float)
        if states.ndim == 1:
            states = states[None, :]
        if states.ndim != 2 or states.shape[1] != len(RETENTION_STATE_FEATURES):
            raise ValueError(
                f"Expected shape (n, {len(RETENTION_STATE_FEATURES)}), got {states.shape}"
            )
        if not np.isfinite(states).all():
            raise ValueError("Retention states must be finite")
        score = np.zeros(len(states), dtype=float)
        for tree in self.trees:
            score += self._tree_scores(tree, states)
        return score / len(self.trees)

    def score_state(self, state):
        values = state.as_array() if hasattr(state, "as_array") else state
        return float(self.score_states(values)[0])


def generate_terminal_candidates(center, lower, upper, radii, levels=5):
    """Generate a deterministic local grid clipped to the scorer support."""
    if levels < 3 or levels % 2 == 0:
        raise ValueError("levels must be an odd integer of at least 3")
    center_values = center.as_array()
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if center_values.shape != (3,) or lower.shape != (3,) or upper.shape != (3,):
        raise ValueError("Terminal command bounds must be three-dimensional")
    if np.any(lower >= upper) or np.any(radii <= 0.0):
        raise ValueError("Invalid terminal command bounds or radii")

    axes = []
    offsets = np.linspace(-1.0, 1.0, levels)
    for value, low, high, radius in zip(center_values, lower, upper, radii):
        axis = np.clip(value + radius * offsets, low, high)
        axis = np.unique(np.hstack((axis, np.clip(value, low, high))))
        axes.append(axis)
    candidates = [
        HookTerminalCommand(float(dp_z), float(vn), float(vt))
        for dp_z in axes[0]
        for vn in axes[1]
        for vt in axes[2]
    ]
    return sorted(candidates, key=lambda item: tuple(item.as_array()))


def reference_quality(reference, dt, tension_floor=0.05, thrust_limit=20.0,
                      drone_mass=0.605):
    hook_acc = np.asarray(reference["hook_acc_ref"], dtype=float)
    quad_acc = np.asarray(reference["acc_ref"], dtype=float)
    ctrl_type = reference["ctrl_type"]
    debug = reference.get("flatness_debug", {})
    tension = np.asarray(debug.get("tension_ref", []), dtype=float)
    post_contact_index = next(
        (index for index, mode in enumerate(ctrl_type) if "geom_load" in mode),
        len(ctrl_type),
    )
    pre_slice = slice(0, max(post_contact_index, 1))
    lengths_valid = bool(
        len(ctrl_type)
        and len(hook_acc) == len(ctrl_type)
        and len(quad_acc) == len(ctrl_type)
        and len(tension) >= max(post_contact_index, 1)
    )
    finite = bool(
        lengths_valid
        and np.isfinite(hook_acc[pre_slice]).all()
        and np.isfinite(quad_acc[pre_slice]).all()
        and np.isfinite(tension[pre_slice]).all()
    )
    if finite:
        tension_min = float(np.min(tension[pre_slice]))
        masses = np.asarray([
            drone_mass + (float(mode[-5:]) if "geom_load" in mode else 0.0)
            for mode in ctrl_type
        ])
        thrust_demand = masses * np.linalg.norm(
            quad_acc + np.array([0.0, 0.0, 9.81]), axis=1
        )
        thrust_max = float(np.max(thrust_demand[pre_slice]))
        thrust_max_full = (
            float(np.max(thrust_demand))
            if np.isfinite(thrust_demand).all() else np.nan
        )
        pre_hook_acc = hook_acc[pre_slice]
        if len(pre_hook_acc) > 1:
            jerk = np.gradient(pre_hook_acc, float(dt), axis=0)
        else:
            jerk = np.zeros_like(pre_hook_acc)
        jerk_norm = np.linalg.norm(jerk, axis=1)
        jerk_cost = float(np.sum(jerk_norm ** 2) * float(dt))
        jerk_peak = float(np.max(jerk_norm))
    else:
        tension_min = np.nan
        thrust_max = np.nan
        thrust_max_full = np.nan
        jerk_cost = np.inf
        jerk_peak = np.nan
    feasible = bool(
        finite
        and tension_min >= float(tension_floor)
        and thrust_max <= float(thrust_limit)
    )
    return {
        "feasible": feasible,
        "finite": finite,
        "planning_tension_min": tension_min,
        "reference_thrust_max": thrust_max,
        "reference_thrust_max_full": thrust_max_full,
        "feasibility_interval": "pre_contact",
        "hook_jerk_cost": jerk_cost,
        "hook_jerk_peak": jerk_peak,
        "tension_floor": float(tension_floor),
        "thrust_limit": float(thrust_limit),
    }


def select_ranked_candidate(evaluations, score_tolerance=0.01):
    eligible = [
        item for item in evaluations
        if item["feasible"] and item["rollout_status"] == "lock_entry"
    ]
    if not eligible:
        return None
    best_score = max(item["retention_score"] for item in eligible)
    near_best = [
        item for item in eligible
        if item["retention_score"] >= best_score - float(score_tolerance)
    ]
    return min(
        near_best,
        key=lambda item: (
            item["hook_jerk_cost"],
            -item["retention_score"],
            item["candidate_index"],
        ),
    )
