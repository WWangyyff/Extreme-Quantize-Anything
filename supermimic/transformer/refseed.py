import hashlib
from pathlib import Path

import torch as t
from g1quant._vibed import robot
from pinned.kinematics import G1Kinematics
from pinned.mdp import MDP
from pinned.motion import MotionLib
from pinned.robot import G1_JOINT_NAMES, default_joint_pos_list

base = Path(".")
library = base / "library"
res = Path("runs")
dev = "cuda:0"


def keys(names):
    return [hashlib.sha256(n.encode()).hexdigest() for n in names]


def setup(motion, dev="cuda:0"):
    assert (
        list(G1_JOINT_NAMES) == list(robot.G1_JOINT_NAMES)
        and default_joint_pos_list() == robot.default_joint_pos_list()
    )
    kin = G1Kinematics("data/g1_description/g1_29dof.xml", dev)
    m = MotionLib([str(motion)], kin, dev)
    return m, MDP(kin, m, t.tensor(default_joint_pos_list(), device=dev))


def evaluation(dev="cuda:0"):
    m, mdp = setup(library / "bones_seed_eval10.pt", dev)
    ids = keys(m.names)
    assert len(ids) == 12949 and set(ids) == set(
        (base / "split/eval10.txt").read_text().splitlines()
    )
    return m, mdp
